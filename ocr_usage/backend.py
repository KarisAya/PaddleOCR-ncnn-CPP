import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from PIL import Image


class OcrImage(ct.Structure):
    """自上而下 BGR8 图像，stride 为 0 表示每行紧密排列。"""

    _fields_ = [
        ("data", ct.POINTER(ct.c_uint8)),
        ("width", ct.c_int32),
        ("height", ct.c_int32),
        ("stride", ct.c_int32),
    ]


def image_to_ocr_image(source: str | Path | Image.Image | np.ndarray) -> OcrImage:
    """将图片路径、Pillow 图片或 OpenCV 的 uint8 数组转为自持有缓冲区的 BGR8 图像。"""
    if isinstance(source, (str, Path)):
        encoded = np.fromfile(source, dtype=np.uint8)
        pixels = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if pixels is None:
            raise ValueError(f"无法解码图片 {source}")
    elif isinstance(source, Image.Image):
        pixels = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    elif isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or not source.size:
            raise ValueError("图片数组必须是非空的 uint8 数组")
        if source.ndim == 2:
            pixels = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        elif source.ndim == 3 and source.shape[2] == 4:
            pixels = cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        elif source.ndim == 3 and source.shape[2] == 3:
            pixels = np.ascontiguousarray(source)
        else:
            raise ValueError("图片数组必须为灰度、BGR 或 BGRA 格式")
    else:
        raise TypeError("需要图片路径、Pillow 图片或 NumPy 数组")

    height, width = pixels.shape[:2]
    if height * width * 3 > 2**31 - 1:
        raise ValueError("BGR 图片尺寸超出 OcrImage 的范围")
    image = OcrImage(pixels.ctypes.data_as(ct.POINTER(ct.c_uint8)), width, height, 0)
    image._pixels = pixels  # 保持像素存储与 OcrImage 一起存活。
    return image


@dataclass(frozen=True)
class Token:
    character: str
    offset: float
    score: float


@dataclass(frozen=True)
class OcrResult:
    corners: tuple[tuple[int, int], ...]
    score: float
    tokens: tuple[Token, ...]

    @property
    def text(self) -> str:
        return "".join(token.character for token in self.tokens)


class BenchmarkResult(TypedDict):
    load_model: float
    read_pages: list[float]
