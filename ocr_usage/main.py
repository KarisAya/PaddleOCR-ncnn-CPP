from time import perf_counter as clock
import json
import numpy as np
from pathlib import Path
import cv2
from PIL import Image, ImageOps

from benchmark_report import write_benchmark_report

ROOT = Path(__file__).resolve().parent
CONFIDENCE = 0.45


def rectify(rgb, points):
    # 检测器按左上、右上、右下、左下顺序返回四个顶点。
    src = np.asarray(points, dtype=np.float32)
    edges = np.linalg.norm(src - np.roll(src, -1, axis=0), axis=1)
    w, h = [max(4, round(float(x))) for x in np.maximum(edges[:2], edges[2:])]
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    crop = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h >= 1.5 * w:
        crop = np.rot90(crop)
    return Image.fromarray(crop)


def crop(image, boxes):
    rgb = np.asarray(image)
    return [rectify(rgb, b["points"]) for b in boxes]


def benchmark(label, detector, recognizer, images, reference):
    first = next(iter(images.values()))
    list(recognizer.read(crop(first, detector.detect(first))))

    rows = {}
    for name, image in images.items():
        start = clock()
        boxes = detector.detect(image)
        middle = clock()
        crops = crop(image, boxes)
        lines = list(recognizer.read(crops))
        end = clock()

        if label == "NCNN768":
            reference[name] = crops
        fixed_crops = reference[name]
        start_fixed = clock()
        same = list(recognizer.read(fixed_crops))
        elapsed = clock() - start_fixed

        assert len(lines) == len(boxes) and len(same) == len(fixed_crops)
        rows[name] = dict(det=middle - start, full=end - start, fixed=elapsed, boxes=boxes, lines=lines, same=same)
        print(label, name, len(boxes), round(end - start, 3), flush=True)
    return rows


def main():
    import ncnn_backend as ncnn

    images = {}
    for path in sorted((ROOT / "OCR测试图片").iterdir()):
        with Image.open(path) as im:
            images[path.name] = ImageOps.exif_transpose(im).convert("RGB")

    out = ROOT / "benchmark_output"
    out.mkdir(exist_ok=True)
    models = ROOT / "models"
    reference = {}
    outputs = []
    startup = {"NCNN768": ncnn.DLL_LOAD_SECONDS, "NCNN4000": ncnn.DLL_LOAD_SECONDS}
    for label, side in (("NCNN768", 768), ("NCNN4000", 4000), ("Torch", None)):
        if side is None:
            start_import = clock()
            import torch

            startup[label] = clock() - start_import
            from torch_backend import Detector, Recognizer

            detector = Detector(confidence=CONFIDENCE)
            recognizer = Recognizer()
        else:
            detector = ncnn.Detector(models / "PP-OCRv6_medium_det", side=side, confidence=CONFIDENCE)
            recognizer = ncnn.Recognizer(models / "PP-OCRv6_medium_rec")
        rows = benchmark(label, detector, recognizer, images, reference)
        output = out / f"{label}.json"
        output.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        outputs.append(output)

    startup_output = out / "startup.json"
    startup_output.write_text(json.dumps(startup, allow_nan=False), encoding="utf-8")
    report = out / "report.md"
    write_benchmark_report(outputs, report, startup_output=startup_output)
    print(f"Benchmark report: {report}", flush=True)


if __name__ == "__main__":
    main()
