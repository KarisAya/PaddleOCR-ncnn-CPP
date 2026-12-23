if __package__:
    from .backend import OcrImage, OcrResult, Token, BenchmarkResult
else:
    from backend import OcrImage, OcrResult, Token, BenchmarkResult

import ctypes as ct
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models"
DLL_PATH = ROOT.parent / "build" / "windows-x86_64" / "ppocr_ncnn.dll"


def load_library(path: str | Path) -> ct.CDLL:
    library = ct.CDLL(Path(path).resolve().as_posix())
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


DLL = load_library(DLL_PATH)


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


def _native_error(library: ct.CDLL, operation: str) -> RuntimeError:
    message = library.ocr_last_error()
    detail = message.decode("utf-8", errors="replace") if message else "未知错误"
    return RuntimeError(f"{operation}: {detail}")


def load_model(cleanup: ExitStack, det_model_dir: str | Path, rec_model_dir: str | Path, max_side: int = 768, threshold: float = 0.45):
    detector = DLL.ocr_create_detector(str(det_model_dir).encode("utf-8"), max_side, threshold)
    if not detector:
        raise _native_error(DLL, "ocr_create_detector")
    cleanup.callback(DLL.destroy_model, detector)
    recognizer = DLL.ocr_create_recognizer(str(rec_model_dir).encode("utf-8"))
    if not recognizer:
        raise _native_error(DLL, "ocr_create_recognizer")
    cleanup.callback(DLL.destroy_model, recognizer)
    return detector, recognizer


def read_page(
    cleanup: ExitStack,
    image: OcrImage,
    detector,
    recognizer,
) -> list[OcrResult]:
    results = DLL.ocr_predict(detector, recognizer, ct.byref(image))
    if not results:
        raise _native_error(DLL, "ocr_predict")
    cleanup.callback(DLL.free_ocr_results, results)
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


def benchmark(images: list[OcrImage]) -> BenchmarkResult:
    from time import perf_counter as clock

    det_model_dir = MODEL_PATH / "PP-OCRv6_medium_det"
    rec_model_dir = MODEL_PATH / "PP-OCRv6_medium_rec"
    start = clock()
    with ExitStack() as cleanup:
        detector, recognizer = load_model(cleanup, det_model_dir, rec_model_dir)
        load_modle_tick = clock()
        read_page_ticks = []
        read_page_ticks.append(clock())
        for image in images:
            read_page(cleanup, image, detector, recognizer)
            read_page_ticks.append(clock())
    return {
        "load_model": load_modle_tick - start,
        "read_pages": [tick - read_page_ticks[index] for index, tick in enumerate(read_page_ticks[1:], 1)],
    }
