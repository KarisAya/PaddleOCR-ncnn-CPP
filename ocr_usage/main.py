from time import perf_counter as clock
import json
import numpy as np
from pathlib import Path
import cv2
from PIL import Image, ImageOps

from ncnn_backend import Engine

ROOT = Path(__file__).parent

out = ROOT / "benchmark_output"
out.mkdir(exist_ok=True)
images = {}
for path in sorted((ROOT / "OCR测试图片").iterdir()):
    with Image.open(path) as im:
        images[path.name] = ImageOps.exif_transpose(im).convert("RGB")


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


def main():
    reference = {}
    results = {}
    for label, side in (("NCNN768", 768), ("NCNN4000", 4000)):
        detector = Engine("models/PP-OCRv6_medium_det", True, side)
        rec = Engine("models/PP-OCRv6_medium_rec", False, side)
        first = next(iter(images.values()))
        list(rec.read(crop(first, detector.detect(first, 0.45))))
        rows = results[label] = {}
        for name, image in images.items():
            start = clock()
            boxes = detector.detect(image, 0.45)
            middle = clock()
            crops = crop(image, boxes)
            lines = list(rec.read(crops))
            end = clock()
            if side == 768:
                reference[name] = crops
            t = clock()
            same = list(rec.read(reference[name]))
            elapsed = clock() - t
            assert len(lines) == len(boxes) and len(same) == len(reference[name])
            rows[name] = dict(det=middle - start, full=end - start, fixed=elapsed, boxes=boxes, lines=lines, same=same)
            print(label, name, len(boxes), round(end - start, 3), flush=True)
        (out / (label + ".json")).write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
