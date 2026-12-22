import ctypes as c
import json
import os
import platform
import weakref
from pathlib import Path
from time import perf_counter

import numpy as np


class OcrToken(c.Structure):
    _fields_ = [("offset", c.c_uint32), ("length", c.c_uint32),
                ("center", c.c_float), ("score", c.c_float)]


class OcrLine(c.Structure):
    _fields_ = [("text", c.c_char_p), ("score", c.c_float),
                ("token_count", c.c_uint32), ("tokens", c.POINTER(OcrToken))]

    def to_dict(self):
        # Slice the original UTF-8 bytes before decoding. All returned values are owned by Python.
        text = self.text
        tokens = []
        for i in range(self.token_count):
            token = self.tokens[i]
            value = text[token.offset : token.offset + token.length]
            tokens.append({"text": value.decode("utf-8"), "center": token.center, "score": token.score})
        return {"text": text.decode("utf-8"), "score": self.score, "tokens": tokens}


class OcrResult(c.Structure):
    _fields_ = [("count", c.c_uint32), ("lines", c.POINTER(OcrLine))]


root = Path(__file__).resolve().parent.parent
if os.name == "nt":
    library = root / "build/windows-x86_64/ppocr_ncnn.dll"
else:
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x86_64"
    library = root / "build" / f"linux-{arch}" / "libocr.so"

_load_started = perf_counter()
lib = c.CDLL(str(library))
DLL_LOAD_SECONDS = perf_counter() - _load_started
lib.create_engine.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_float]
lib.create_engine.restype = c.c_void_p
lib.destroy_engine.argtypes = [c.c_void_p]
lib.destroy_engine.restype = None
_batch_args = [c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
lib.predict.argtypes = [c.c_void_p, c.c_int, *_batch_args]
lib.predict.restype = c.c_char_p
lib.predict_rec.argtypes = [c.c_void_p, *_batch_args]
lib.predict_rec.restype = c.POINTER(OcrResult)


class Engine:
    def __init__(self, path: str, detect=False, side=768, confidence=0.45):
        self.detection = detect
        self.confidence = confidence
        encoded = path.encode("mbcs") if os.name == "nt" else os.fsencode(path)
        self.handle = lib.create_engine(encoded, detect, side, confidence)
        if not self.handle:
            raise RuntimeError(f"无法加载模型或字典，模型目录为 {path}")
        weakref.finalize(self, lib.destroy_engine, self.handle)

    def _run(self, images):
        if not images:
            return []
        arrays = [np.ascontiguousarray(np.asarray(im)[:, :, ::-1]) for im in images]
        n = len(arrays)
        pixels = (c.c_void_p * n)(*(a.ctypes.data for a in arrays))
        sizes = (c.c_int * (2 * n))(*(s for a in arrays for s in a.shape[:2]))
        if self.detection:
            data = lib.predict(self.handle, 1, n, pixels, sizes)
            if data is None:
                raise RuntimeError("ncnn 检测失败")
            return json.loads(data)
        result = lib.predict_rec(self.handle, n, pixels, sizes)
        if not result or result.contents.count != n:
            raise RuntimeError("ncnn 识别失败")
        lines = result.contents.lines
        return [lines[i].to_dict() for i in range(n)]

    def detect(self, image, confidence):
        if not self.detection or confidence != self.confidence:
            raise ValueError("检测配置不匹配")
        return self._run([image])

    def read(self, crops):
        if self.detection:
            raise ValueError("需要识别模型")
        return self._run(crops)
