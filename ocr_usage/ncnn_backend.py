import ctypes as c
import os
import platform
import weakref
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from abc import ABC, abstractmethod


class OcrImage(c.Structure):
    _fields_ = [("data", c.c_void_p), ("width", c.c_int32), ("height", c.c_int32), ("stride", c.c_int32)]


class OcrPoint(c.Structure):
    _fields_ = [("x", c.c_int32), ("y", c.c_int32)]


class OcrBox(c.Structure):
    _fields_ = [("points", OcrPoint * 4), ("score", c.c_float)]

    def to_dict(self):
        return {"points": [[p.x, p.y] for p in self.points], "score": self.score}


class OcrDetection(c.Structure):
    _fields_ = [("box_count", c.c_uint32), ("boxes", c.POINTER(OcrBox))]

    def to_list(self):
        return [self.boxes[i].to_dict() for i in range(self.box_count)]


class OcrToken(c.Structure):
    _fields_ = [("offset", c.c_uint32), ("length", c.c_uint32), ("center", c.c_float), ("score", c.c_float)]


class OcrLine(c.Structure):
    _fields_ = [("text", c.c_char_p), ("score", c.c_float), ("token_count", c.c_uint32), ("tokens", c.POINTER(OcrToken))]

    def to_dict(self):
        text = self.text
        tokens = []
        for i in range(self.token_count):
            token = self.tokens[i]
            value = text[token.offset : token.offset + token.length]
            tokens.append({"text": value.decode("utf-8"), "center": token.center, "score": token.score})
        return {"text": text.decode("utf-8"), "score": self.score, "tokens": tokens}


OCR_DETECTION = 1
OCR_RECOGNITION = 2


class OcrData(c.Union):
    _fields_ = [("detections", c.POINTER(OcrDetection)), ("lines", c.POINTER(OcrLine))]


class OcrResult(c.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("kind", c.c_uint32), ("count", c.c_uint32), ("data", OcrData)]


root = Path(__file__).resolve().parent.parent
system, filename = {
    "Windows": ("windows", "ppocr_ncnn.dll"),
    "Linux": ("linux", "libppocr_ncnn.so"),
    "Darwin": ("macos", "libppocr_ncnn.dylib"),
}[platform.system()]
machine = platform.machine().lower()
arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
library = root / "build" / f"{system}-{arch}" / filename

_load_started = perf_counter()
lib = c.CDLL(str(library))
DLL_LOAD_SECONDS = perf_counter() - _load_started
lib.ocr_create_detector.argtypes = [c.c_char_p, c.c_int32, c.c_float]
lib.ocr_create_detector.restype = c.c_void_p
lib.ocr_create_recognizer.argtypes = [c.c_char_p]
lib.ocr_create_recognizer.restype = c.c_void_p
lib.ocr_predict.argtypes = [c.c_void_p, c.POINTER(OcrImage), c.c_int32]
lib.ocr_predict.restype = c.POINTER(OcrResult)
lib.ocr_destroy.argtypes = [c.c_void_p]
lib.ocr_destroy.restype = None
lib.ocr_last_error.argtypes = []
lib.ocr_last_error.restype = c.c_char_p


def _last_error():
    return lib.ocr_last_error().decode("utf-8", errors="replace")


def _bgr(image):
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("需要非空的 8 位 RGB 图像")
    return np.ascontiguousarray(rgb[:, :, ::-1])


class _Engine(ABC):
    _kind: int

    @abstractmethod
    def _copy(self, result) -> list[dict]: ...
    def __init__(self, path, create, *args):
        directory = os.fspath(path)
        if "\0" in directory:
            raise ValueError("模型路径不能包含空字符")
        self._lock = Lock()
        self._handle = create(directory.encode("utf-8"), *args)
        if not self._handle:
            raise RuntimeError(f"无法加载 {directory}，{_last_error()}")
        self._release = weakref.finalize(self, lib.ocr_destroy, self._handle)

    def close(self):
        with self._lock:
            self._release()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _predict(self, images):
        # Keep every pixel buffer alive until the native call returns.
        arrays = [_bgr(image) for image in images]
        count = len(arrays)
        batch = (OcrImage * count)(*(OcrImage(a.ctypes.data, a.shape[1], a.shape[0], a.strides[0]) for a in arrays))
        with self._lock:
            if not self._handle:
                raise RuntimeError("模型已关闭")
            result = lib.ocr_predict(self._handle, batch, count)
            if not result:
                raise RuntimeError(f"OCR 推理失败，{_last_error()}")
            data = result.contents
            if data.count != count or data.kind != self._kind:
                raise RuntimeError("OCR 返回的批次长度或结果类型不匹配")
            # Copy every nested value while the engine still owns this batch.
            return self._copy(data)


class Detector(_Engine):
    _kind = OCR_DETECTION

    def __init__(self, path: str | os.PathLike[str], side=768, confidence=0.45):
        if not 0 < side <= 2**31 - 1:
            raise ValueError("检测长边必须是正的 int32")
        super().__init__(path, lib.ocr_create_detector, side, confidence)

    def _copy(self, result):
        return [result.detections[i].to_list() for i in range(result.count)]

    def detect_batch(self, images):
        return self._predict(images)

    def detect(self, image):
        return self.detect_batch([image])[0]


class Recognizer(_Engine):
    _kind = OCR_RECOGNITION

    def __init__(self, path: str | os.PathLike[str]):
        super().__init__(path, lib.ocr_create_recognizer)

    def _copy(self, result):
        return [result.lines[i].to_dict() for i in range(result.count)]

    def read(self, crops):
        return self._predict(crops)
