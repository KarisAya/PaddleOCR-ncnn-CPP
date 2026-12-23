import ctypes as ct
from dataclasses import dataclass
from typing import TypedDict


class OcrImage(ct.Structure):
    """自上而下 BGR8 图像，stride 为 0 表示每行紧密排列。"""

    _fields_ = [
        ("data", ct.POINTER(ct.c_uint8)),
        ("width", ct.c_int32),
        ("height", ct.c_int32),
        ("stride", ct.c_int32),
    ]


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
