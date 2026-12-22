# OCR 调用示例

先按[仓库编译说明](../README.md#编译)生成当前平台的动态库，再进入 `ocr_usage` 目录。使用仓库中的模型和 `uv.lock` 即可运行示例。

```bash
cd ocr_usage
uv sync --frozen
```

## 读取一张文本行图片

将下面的示例保存为 `read_line.py`，在本目录中执行 `uv run --frozen python read_line.py line.png`。输入应为已裁剪并转正的文本行，多个行图可以在同一次 `read()` 调用中传入。

```python
import json
import sys
from PIL import Image
from ncnn_backend import Engine

rec = Engine("models/PP-OCRv6_medium_rec")
with Image.open(sys.argv[1]) as image:
    line = rec.read([image.convert("RGB")])[0]
print(json.dumps(line, ensure_ascii=False, indent=2))
```

`Engine.read()` 按输入顺序返回字典列表。以下数值仅用于说明字段含义。`score` 沿用 CTC 解码的行级平均分。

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

[ncnn_backend.py](ncnn_backend.py) 用 `predict_rec` 读取结构体，并在引擎下次推理前把 UTF-8 字节片段复制成 Python 字符串。`center` 是行图横向的相对位置。可用[相邻中心的中点计算选区](../README.md#用中心位置计算选区)。空行返回 `{"text": "", "score": 0.0, "tokens": []}`。

## 从整图提取文字

`main.py` 中的 `crop()` 按检测框顺序裁剪图像。高宽比达到 1.5 的行图会逆时针旋转 90 度，中心位置以旋转后的行图为准。需要原图坐标时应逆向应用这些变换。

```python
from PIL import Image, ImageOps
from main import CONFIDENCE, crop
from ncnn_backend import Engine

det = Engine("models/PP-OCRv6_medium_det", detect=True, side=768, confidence=CONFIDENCE)
rec = Engine("models/PP-OCRv6_medium_rec")
with Image.open("page.png") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")
boxes = det.detect(image, CONFIDENCE)
lines = rec.read(crop(image, boxes))
for box, line in zip(boxes, lines, strict=True):
    print(box["points"], line["text"], line["tokens"])
```

## 手动运行 Benchmark

```bash
uv run --frozen python main.py
```

脚本使用 `OCR测试图片/` 中的图片，在 `benchmark_output/` 中生成各后端的 JSON、`startup.json` 和 `report.md`。再次运行会更新这些文件。`lines` 对应本后端检测的行图，`same` 对应 NCNN768 的固定裁剪图。两者的元素现在都通过 `line["text"]` 和 `line["score"]` 读取。NCNN 的 `tokens` 包含 CTC 位置，PyTorch 参考后端沿用模型处理器的解码结果，其 `tokens` 为 `null`。
