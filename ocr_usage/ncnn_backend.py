import ctypes as c
import json
import weakref
import numpy as np
from pathlib import Path
from time import perf_counter

root = Path(__file__).parent.parent
_load_started = perf_counter()
lib = c.CDLL(str(root / "build" / "windows-x86_64" / "ppocr_ncnn.dll"))
DLL_LOAD_SECONDS = perf_counter() - _load_started
lib.create_engine.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_float]
lib.create_engine.restype = c.c_void_p
lib.destroy_engine.argtypes = [c.c_void_p]
lib.destroy_engine.restype = None
lib.predict.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
lib.predict.restype = c.c_char_p


class Engine:
    def __init__(self, path: str, detect=False, side=768, confidence=0.45):
        self.detection = detect
        self.confidence = confidence
        self.handle = lib.create_engine(path.encode("mbcs"), detect, side, confidence)
        if not self.handle:
            raise RuntimeError("无法加载 models/ncnn 中的模型或字典")
        weakref.finalize(self, lib.destroy_engine, self.handle)

    def _run(self, images):
        if not images:
            return []
        arrays = [np.ascontiguousarray(np.asarray(im)[:, :, ::-1]) for im in images]
        n = len(arrays)
        pixels = (c.c_void_p * n)(*(a.ctypes.data for a in arrays))
        sizes = (c.c_int * (2 * n))(*(s for a in arrays for s in a.shape[:2]))
        data = lib.predict(self.handle, self.detection, n, pixels, sizes)
        if not data:
            raise RuntimeError("ncnn 推理失败")
        return json.loads(data)

    def detect(self, image, confidence):
        if not self.detection or confidence != self.confidence:
            raise ValueError("检测配置不匹配")
        return self._run([image])

    def read(self, crops):
        if self.detection:
            raise ValueError("需要识别模型")
        return self._run(crops)
