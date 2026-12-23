import ctypes as ct
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models"
DLL_PATH = ROOT.parent / "build" / "windows-x86_64" / "ppocr_ncnn.dll"


class OcrImage(ct.Structure):
    """借用的自上而下 BGR8 图像，stride 为 0 表示每行紧密排列。"""

    _fields_ = [
        ("data", ct.POINTER(ct.c_uint8)),
        ("width", ct.c_int32),
        ("height", ct.c_int32),
        ("stride", ct.c_int32),
    ]


class _OcrPoint(ct.Structure):
    _fields_ = [("x", ct.c_int32), ("y", ct.c_int32)]


class _RectCorners(ct.Structure):
    _fields_ = [("points", _OcrPoint * 4)]


class _Token(ct.Structure):
    _fields_ = [
        ("character", ct.c_char_p),
        ("offset", ct.c_float),
        ("score", ct.c_float),
    ]


class _TokenList(ct.Structure):
    _fields_ = [("count", ct.c_uint32), ("items", ct.POINTER(_Token))]


class _OcrResult(ct.Structure):
    _fields_ = [
        ("corners", _RectCorners),
        ("score", ct.c_float),
        ("tokens", _TokenList),
    ]


class _OcrResultList(ct.Structure):
    _fields_ = [("count", ct.c_uint32), ("items", ct.POINTER(_OcrResult))]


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


def _native_error(library: ct.CDLL, operation: str) -> RuntimeError:
    message = library.ocr_last_error()
    detail = message.decode("utf-8", errors="replace") if message else "未知错误"
    return RuntimeError(f"{operation}: {detail}")


def load_library(dll_path: str | Path) -> ct.CDLL:
    library = ct.CDLL(str(Path(dll_path).resolve()))
    library.ocr_create_detector.argtypes = [ct.c_char_p, ct.c_int32, ct.c_float]
    library.ocr_create_detector.restype = ct.c_void_p
    library.ocr_create_recognizer.argtypes = [ct.c_char_p]
    library.ocr_create_recognizer.restype = ct.c_void_p
    library.destroy_model.argtypes = [ct.c_void_p]
    library.destroy_model.restype = None
    library.ocr_predict.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(OcrImage)]
    library.ocr_predict.restype = ct.POINTER(_OcrResultList)
    library.free_ocr_results.argtypes = [ct.POINTER(_OcrResultList)]
    library.free_ocr_results.restype = None
    library.ocr_last_error.argtypes = []
    library.ocr_last_error.restype = ct.c_char_p
    return library


def read_page(
    image: OcrImage,
    *,
    det_model_dir: str | Path = MODEL_PATH / "PP-OCRv6_medium_det",
    rec_model_dir: str | Path = MODEL_PATH / "PP-OCRv6_medium_rec",
    max_side: int = 768,
    threshold: float = 0.45,
    library: ct.CDLL,
) -> list[OcrResult]:
    """识别整张 BGR8 图像，按检测顺序返回文字框。

    调用期间须保持 image.data 指向的缓冲区有效。未检测到文字时返回空列表。
    """
    with ExitStack() as cleanup:
        detector = library.ocr_create_detector(str(det_model_dir).encode("utf-8"), max_side, threshold)
        if not detector:
            raise _native_error(library, "ocr_create_detector")
        cleanup.callback(library.destroy_model, detector)

        recognizer = library.ocr_create_recognizer(str(rec_model_dir).encode("utf-8"))
        if not recognizer:
            raise _native_error(library, "ocr_create_recognizer")
        cleanup.callback(library.destroy_model, recognizer)

        results = library.ocr_predict(detector, recognizer, ct.byref(image))
        if not results:
            raise _native_error(library, "ocr_predict")
        cleanup.callback(library.free_ocr_results, results)

        lines = []
        result_list = results.contents
        for index in range(result_list.count):
            result = result_list.items[index]
            corners = tuple((point.x, point.y) for point in result.corners.points)
            tokens = []
            for token_index in range(result.tokens.count):
                token = result.tokens.items[token_index]
                tokens.append(Token(token.character.decode("utf-8"), token.offset, token.score))
            lines.append(OcrResult(corners, result.score, tuple(tokens)))
        return lines
