if __package__:
    from .backend import OcrImage, OcrResult, Token, BenchmarkResult
else:
    from backend import OcrImage, OcrResult, Token, BenchmarkResult

import ctypes as ct
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForObjectDetection, AutoModelForTextRecognition

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models"

_DET_MEAN = (0.485, 0.456, 0.406)
_DET_STD = (0.229, 0.224, 0.225)
_CTC_WHITESPACE = " \t\n\r\f\v"


@dataclass(frozen=True)
class TorchModels:
    detector: torch.nn.Module
    recognizer: torch.nn.Module
    keys: list[str]
    max_side: int
    threshold: float
    device: torch.device


def ocr_image_to_ndarray(image: OcrImage) -> np.ndarray:
    width, height = image.width, image.height
    row_bytes = width * 3
    stride = image.stride or row_bytes
    if not image.data or width <= 0 or height <= 0:
        raise ValueError("Invalid BGR image")
    if stride < row_bytes or height * stride > 2**31 - 1:
        raise ValueError("Invalid or oversized BGR image stride")

    size = (height - 1) * stride + row_bytes
    pixels = ct.cast(image.data, ct.POINTER(ct.c_uint8 * size)).contents
    pixels._image = image  # Keep owned image storage alive as long as the NumPy view.
    return np.ndarray((height, width, 3), dtype=np.uint8, buffer=pixels, strides=(stride, 3, 1))


def _ordered_corners(rect) -> np.ndarray:
    points = sorted(cv2.boxPoints(rect), key=lambda point: point[0])
    top_left, bottom_left = sorted(points[:2], key=lambda point: point[1])
    top_right, bottom_right = sorted(points[2:], key=lambda point: point[1])
    return np.array([top_left, top_right, bottom_right, bottom_left])


def _box_score(prediction: np.ndarray, corners: np.ndarray) -> float:
    height, width = prediction.shape
    x0, y0 = np.clip(np.floor(corners.min(axis=0)).astype(int), 0, (width - 1, height - 1))
    x1, y1 = np.clip(np.floor(corners.max(axis=0)).astype(int), 0, (width - 1, height - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(corners - (x0, y0)).astype(np.int32)], 1)
    return cv2.mean(prediction[y0 : y1 + 1, x0 : x1 + 1], mask)[0] / 255


def _find_boxes(prediction: np.ndarray, image_shape, threshold: float):
    height, width = image_shape[:2]
    map_height, map_width = prediction.shape
    scale = (width / map_width, height / map_height)
    bitmap = cv2.compare(prediction, 51, cv2.CMP_GT)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in reversed(contours[:1000]):
        if len(contour) <= 2:
            continue
        rect = cv2.minAreaRect(contour)
        center, (rect_width, rect_height), angle = rect
        if max(rect_width, rect_height) < 3:
            continue
        score = _box_score(prediction, _ordered_corners(rect))
        if score < threshold:
            continue

        # The enclosing rectangle expands by the DB offset on each side.
        distance = 1.4 * rect_width * rect_height / (2 * (rect_width + rect_height))
        expanded_size = (rect_width + 2 * distance, rect_height + 2 * distance)
        if min(expanded_size) <= 1 or max(expanded_size) < 5:
            continue
        corners = _ordered_corners((center, expanded_size, angle))
        corners = (corners * scale).astype(np.int32)
        np.clip(corners, 0, (width - 1, height - 1), out=corners)
        if cv2.isContourConvex(corners):
            boxes.append((corners.astype(np.float32), score))
    return boxes


def _crop_line(page: np.ndarray, corners: np.ndarray) -> np.ndarray:
    top_left, top_right, bottom_right, bottom_left = corners
    width = round(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))) + 1
    height = round(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))) + 1
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(page, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)


def _decode_ctc(probabilities: torch.Tensor, keys: list[str]) -> tuple[Token, ...]:
    steps, classes = probabilities.shape
    if classes != len(keys):
        raise RuntimeError("Recognition class count does not match character_list")
    scores, labels = (values.tolist() for values in probabilities.max(dim=1))
    tokens = []
    start = 0
    while start < steps:
        label = labels[start]
        end = start + 1
        while end < steps and labels[end] == label:
            end += 1
        if label:
            character = keys[label]
            if not tokens:
                character = character.lstrip(_CTC_WHITESPACE)
            if character:
                tokens.append(Token(character, (start + end) / (2 * steps), scores[start]))
        start = end

    while tokens:
        last = tokens[-1]
        character = last.character.rstrip(_CTC_WHITESPACE)
        if character:
            tokens[-1] = Token(character, last.offset, last.score)
            break
        tokens.pop()
    return tuple(tokens)


def load_model(
    det_model_dir: str | Path = MODEL_PATH / "PP-OCRv6_medium_det_safetensors",
    rec_model_dir: str | Path = MODEL_PATH / "PP-OCRv6_medium_rec_safetensors",
    max_side: int = 768,
    threshold: float = 0.45,
    device: str | torch.device = "cpu",
) -> TorchModels:
    """加载检测模型、识别模型和字典，供多张图片复用。"""
    if max_side <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Expected max_side > 0 and threshold in [0, 1]")
    device = torch.device(device)
    detector = AutoModelForObjectDetection.from_pretrained(det_model_dir, local_files_only=True, use_safetensors=True).to(device).eval()
    recognizer = AutoModelForTextRecognition.from_pretrained(rec_model_dir, local_files_only=True, use_safetensors=True).to(device).eval()
    config_path = Path(rec_model_dir) / "preprocessor_config.json"
    keys = json.loads(config_path.read_text(encoding="utf-8"))["character_list"]
    if not keys or keys[0] != "blank":
        raise ValueError("Expected CTC blank at index 0 in character_list")
    return TorchModels(detector, recognizer, keys, max_side, threshold, device)


@torch.inference_mode()
def read_page(
    image: np.ndarray,
    models: TorchModels,
) -> list[OcrResult]:
    """识别整张 BGR8 图像，按检测顺序返回文字框。

    传入 models 时复用其模型和配置。其余参数用于本次加载模型。
    """
    height, width = image.shape[:2]
    ratio = min(models.max_side / max(height, width), 1)
    det_width = max(int(width * ratio) // 32 * 32, 32)
    det_height = max(int(height * ratio) // 32 * 32, 32)
    resized = cv2.resize(image, (det_width, det_height))
    pixels = torch.from_numpy(resized).to(models.device, dtype=torch.float32).div_(255)
    pixels = (pixels - pixels.new_tensor(_DET_MEAN)) / pixels.new_tensor(_DET_STD)
    prediction = models.detector(pixels.permute(2, 0, 1).unsqueeze(0)).last_hidden_state[0, 0]
    prediction = prediction.mul(255).clamp_(0, 255).to(torch.uint8).cpu().numpy()

    lines = []
    for corners, score in _find_boxes(prediction, image.shape, models.threshold):
        crop = _crop_line(image, corners)
        # The recognition network pools along the width after two stride-2 layers.
        rec_width = max(8, crop.shape[1] * 48 // crop.shape[0])
        resized = cv2.resize(crop, (rec_width, 48))
        pixels = torch.from_numpy(resized).to(models.device, dtype=torch.float32).div_(127.5).sub_(1)
        probabilities = models.recognizer(pixels.permute(2, 0, 1).unsqueeze(0)).last_hidden_state[0]
        points = tuple((int(x), int(y)) for x, y in corners)
        lines.append(OcrResult(points, score, _decode_ctc(probabilities, models.keys)))
    return lines


def benchmark(images: list[np.ndarray], max_side: int) -> BenchmarkResult:
    from time import perf_counter as clock

    start = clock()
    models = load_model(max_side=max_side)
    load_modle_tick = clock()
    read_page_ticks = [clock()]
    for image in images:
        read_page(image, models)
        read_page_ticks.append(clock())
    return {"load_model": load_modle_tick - start, "read_pages": [curr - prev for prev, curr in zip(read_page_ticks, read_page_ticks[1:])]}
