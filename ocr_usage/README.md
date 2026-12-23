# OCR 调用示例

先按[仓库编译说明](../README.md#编译)构建动态库，或把预编译包中的动态库放到[平台表](../README.md#准备动态库和模型)指定的 `build/<preset>/` 目录。Python 会按当前进程的平台和架构加载对应文件。进入 `ocr_usage` 目录后，使用仓库中的模型和 `uv.lock` 即可运行示例。

```bash
cd ocr_usage
uv sync --frozen
```

`Detector` 和 `Recognizer` 分别加载检测模型和识别模型，可独立使用。模型目录可以传 `str` 或 `pathlib.Path`，封装统一使用 UTF-8，支持包含中文、其他文字和 emoji 的目录。请使用与当前代码配套的动态库。

图像应是 RGB 模式的 Pillow 图片或形状为 `(高, 宽, 3)` 的 `uint8` RGB 数组。用 `with` 管理模型，也可以在用完后调用 `close()`。每次返回的列表和字典由 Python 持有，关闭模型后仍可读取。

## 读取一张文本行图片

将下面的示例保存为 `read_line.py`，在本目录中执行 `uv run --frozen python read_line.py line.png`。输入应为已裁剪并转正的文本行，多个行图可以在同一次 `read()` 调用中传入。

```python
import json
import sys
from PIL import Image
from ncnn_backend import Recognizer

with Recognizer("models/PP-OCRv6_medium_rec") as rec, Image.open(sys.argv[1]) as image:
    line = rec.read([image.convert("RGB")])[0]
print(json.dumps(line, ensure_ascii=False, indent=2))
```

`Recognizer.read()` 按输入顺序返回字典列表。以下数值仅用于说明字段含义。`score` 沿用 CTC 解码的行级平均分。

```json
{
  "text": "图片OCR",
  "score": 0.98,
  "tokens": [
    {"text": "图", "center": 0.12, "score": 0.98},
    {"text": "片", "center": 0.36, "score": 0.97},
    {"text": "O", "center": 0.58, "score": 0.99},
    {"text": "C", "center": 0.75, "score": 0.98},
    {"text": "R", "center": 0.91, "score": 0.98}
  ]
}
```

[ncnn_backend.py](ncnn_backend.py) 用 `ocr_predict` 读取结构体，并在引擎下次推理前把 UTF-8 字节片段复制成 Python 字符串。`center` 是行图横向的相对位置。可用[相邻中心的中点计算选区](../README.md#用中心位置计算选区)。全为 blank 的行返回 `{"text": "", "score": 0.0, "tokens": []}`。

## 从整图提取文字

`main.py` 中的 `crop()` 按检测框顺序裁剪图像。高宽比达到 1.5 的行图会逆时针旋转 90 度，中心位置以旋转后的行图为准。需要原图坐标时应逆向应用这些变换。

```python
from PIL import Image, ImageOps
from main import crop
from ncnn_backend import Detector, Recognizer

with Image.open("page.png") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")
with Detector("models/PP-OCRv6_medium_det", side=768, confidence=0.45) as det:
    boxes = det.detect(image)
with Recognizer("models/PP-OCRv6_medium_rec") as rec:
    lines = rec.read(crop(image, boxes))
for box, line in zip(boxes, lines, strict=True):
    print(box["points"], line["text"], line["tokens"])
```

`det.detect(image)` 返回一张图的框列表，每个框包含 `points` 和 `score`。多张整图可以用 `det.detect_batch([image1, image2])`，返回值按输入顺序分组。没有文字的图片对应空列表。检测阈值只在创建 `Detector` 时指定。`rec.read([])` 和 `det.detect_batch([])` 都返回 `[]`。

## 手动运行 Benchmark

```bash
uv run --frozen python main.py
```

脚本使用 `OCR测试图片/` 中的图片，在 `benchmark_output/` 中生成各后端的 JSON、`startup.json` 和 `report.md`。再次运行会更新这些文件。`lines` 对应本后端检测的行图，`same` 对应 NCNN768 的固定裁剪图。两者的元素现在都通过 `line["text"]` 和 `line["score"]` 读取。NCNN 的 `tokens` 包含 CTC 位置，PyTorch 参考后端沿用模型处理器的解码结果，其 `tokens` 为 `null`。
