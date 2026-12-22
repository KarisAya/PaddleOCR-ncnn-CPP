# 说明

本项目完全用 GCC 编译。

Det 模型为 [PP-OCRv6-Det Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)
Rec 模型为 [PP-OCRv6-Rec Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors)

当然理论上可以使用其他模型，可以在 [原仓库](https://github.com/Avafly/PaddleOCR-ncnn-CPP) 的 Release 中下载，但需要按文件名约定改一下名。

## 文件名约定

Det 模型需包含 `model.bin`, `model.param`
Rec 模型需包含 `model.bin`, `model.param`, `ppocr_keys.txt`

# 使用方法

## 准备动态库和模型

按[编译说明](#编译)生成与调用进程架构匹配的动态库。将对应文件复制到应用目录，保留文件名。

| 运行环境       | 编译产物                              |
| -------------- | ------------------------------------- |
| Windows x86-64 | `build/windows-x86_64/ppocr_ncnn.dll` |
| Linux x86-64   | `build/linux-x86_64/libocr.so`        |
| Linux arm64    | `build/linux-arm64/libocr.so`         |

下面两个示例都从应用目录运行，使用以下模型布局。目录名可以自定，目录内的文件名固定。只识别已裁好的文本行时，仅需识别模型和配套字典。

```text
models/
├── det/
│   ├── model.param
│   └── model.bin
└── rec/
    ├── model.param
    ├── model.bin
    └── ppocr_keys.txt
```

C/C++ 调用方将 [src/ocr.h](src/ocr.h) 复制到应用的头文件目录即可。头文件只依赖标准库。Python 调用示例见 [ocr_usage](ocr_usage/README.md)。

## 动态库接口

整图识别时，先用 `predict(det, 1, ...)` 检测文本框，按框裁剪并校正方向，再用 `predict_rec(rec, ...)` 批量识别。已有程序可以继续使用 `predict(rec, 0, ...)` 读取原来的 JSON 二元数组。两个识别入口都会执行推理，每批选一个即可。

```c
Engine* create_engine(const char* path, int detect, int side, float threshold);
const char* predict(Engine* engine, int detect, int count, unsigned char** pixels, int* sizes);
const OcrResult* predict_rec(Engine* engine, int count, unsigned char** pixels, int* sizes);
void destroy_engine(Engine* engine);
```

`Engine` 是不透明句柄。**同一引擎上的调用应串行执行**。所有返回的字符串、结构体及其嵌套指针都由引擎持有，只读且无需释放。请在同一引擎下一次调用 `predict`、`predict_rec` 或销毁前读完或复制所需数据。

### `create_engine` 加载模型

| 参数        | 含义                                                                                      |
| ----------- | ----------------------------------------------------------------------------------------- |
| `path`      | 以 `\0` 结尾的模型目录路径，如 `models/det` 或 `models/rec`。相对路径从进程工作目录解析。 |
| `detect`    | `1` 加载检测模型，用于定位文字。`0` 加载识别模型，用于读取文本行。                        |
| `side`      | 检测时缩放的目标长边上限，单位为像素，例如 `768`。识别时忽略，可传 `0`。                  |
| `threshold` | 检测框最低得分，例如 `0.45f`。识别时忽略，可传 `0.0f`。                                   |

成功返回可重复使用的 `Engine*`，初始化失败返回 `NULL`。整图 OCR 需要分别创建检测和识别两个引擎。

### `predict` 与 `predict_rec` 的输入

| 参数     | 含义                                                                             |
| -------- | -------------------------------------------------------------------------------- |
| `engine` | `create_engine` 成功返回且尚未销毁的句柄。                                       |
| `detect` | 仅 `predict` 需要，与创建该引擎时一致。`1` 检测整图，`0` 识别文本行。            |
| `count`  | 输入图片数。检测时传 `1`，只处理第一张图。识别时传本批文本行图片数。             |
| `pixels` | 含 `count` 个指针的数组。`pixels[i]` 指向第 `i` 张图的第一个像素。               |
| `sizes`  | 含 `2 * count` 个 `int` 的数组，依次为 `[高0, 宽0, 高1, 宽1, ...]`，单位为像素。 |

每张图都要先解码为 **8 位三通道 BGR**，从上到下逐行连续存储，字节顺序为 `B0 G0 R0 B1 G1 R1 ...`。高、宽均为正数，每行恰好 `宽 × 3` 字节，行尾不能有填充。不要传入 PNG 或 JPEG 文件的压缩字节。两个数组和所有像素缓冲区都必须保持有效，直到调用返回。

### `predict_rec` 批量识别并返回 CTC 位置

传入 `detect=0` 创建的识别引擎。成功时返回 `const OcrResult*`，传入检测引擎或无效输入时返回 `NULL`。`count=0` 时可将两个数组传 `NULL`，返回的结果包含零行。

```c
typedef struct OcrToken {
    uint32_t offset;
    uint32_t length;
    float center;
    float score;
} OcrToken;

typedef struct OcrLine {
    const char* text;
    float score;
    uint32_t token_count;
    const OcrToken* tokens;
} OcrLine;

typedef struct OcrResult {
    uint32_t count;
    const OcrLine* lines;
} OcrResult;
```

`lines[i]` 与输入的 `pixels[i]` 一一对应。`text` 是以 `\0` 结尾的 UTF-8 字符串。解码会移除首尾 ASCII 空白并保留内部空格。空行仍占一个位置，`text` 为 `""`，`score` 和 `token_count` 为 0，`tokens` 为 `NULL`。

| 字段               | 使用方法                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| `offset`、`length` | 从该行 `text` 起算的 UTF-8 字节偏移和字节长度。按顺序拼接各段即可还原整行。一个词条可以包含多个字符。 |
| `center`           | 相对于送入识别接口的整张行图宽度的估计位置，左端为 0，右端为 1。包括图中原有的留白。                  |
| `OcrToken.score`   | 该词条连续激活区间第一个时间步的得分。                                                                |
| `OcrLine.score`    | 所有已解码非空标签的得分平均值，沿用 JSON 接口的计分方式，首尾空白移除前计算。                        |

例如 `图片OCR` 中，`图`、`片`、`O` 的 `(offset, length)` 分别为 `(0, 3)`、`(3, 3)`、`(6, 1)`。Python 应先对 `bytes` 切片，再用 UTF-8 解码。

#### 用中心位置计算选区

解码器逐步选取得分最高的标签，将连续相同的非空标签合为一个 token。空白标签 `blank` 会分隔重复字，例如 `哈 哈 blank 哈` 得到两个 `哈`。若激活区间为 `[start, end)`，模型共输出 `T` 个时间步，则 `center = (start + end) / (2 * T)`。位置直接来自 CTC，对不同字体和模型可能有偏差，接口不附加固定偏移或字间空隙修正。

插件可以把首尾边界设为 0 和 1，内部边界取相邻中心的中点。以下函数返回选中第 `first` 到第 `stop - 1` 个 token 时的文本和相对范围。

```python
def selection(tokens, first, stop):
    if not 0 <= first < stop <= len(tokens):
        raise ValueError("选区超出文本行")
    centers = [t["center"] for t in tokens]
    edges = [0.0] + [(a + b) / 2 for a, b in zip(centers, centers[1:])] + [1.0]
    return "".join(t["text"] for t in tokens[first:stop]), edges[first], edges[stop]
```

例如中心为 `[0.12, 0.36, 0.58, 0.75, 0.91]` 时，`selection(tokens, 1, 3)` 选中 `片O`，范围约为 `[0.24, 0.665]`。要在原图高亮，可将左右边界换算到校正后的行图，取上下两端形成四个点，再逆向应用裁剪时的旋转和透视变换。单个 token 的范围为整行，空行没有可选区域。

### `predict` 返回 JSON

返回值为 `const char*`。先检查指针，捕获到异常时函数返回 `NULL`。非空指针指向以 `\0` 结尾的 UTF-8 JSON 字符串，顶层始终是数组。`[]` 是有效结果。

#### 检测结果（`detect=1`）

每个元素代表一个文本框。一张图可以返回多个框，没有检测到文字时返回 `[]`。

```json
[
  {
    "points": [
      [12, 8],
      [110, 8],
      [110, 32],
      [12, 32]
    ],
    "score": 0.96
  },
  {
    "points": [
      [14, 50],
      [92, 48],
      [93, 72],
      [15, 74]
    ],
    "score": 0.91
  }
]
```

- `points` 是左上、右上、右下、左下四个顶点。每个点为原图中的整数像素坐标 `[x, y]`，原点在左上角，向右为 `x` 正方向，向下为 `y` 正方向。可直接在原图上画框或做透视裁剪。
- `score` 是检测框得分，用于判断该区域是否有文字。检测结果不含文本，也不保证按阅读顺序排列。

#### 识别结果（`detect=0`）

返回数组长度为 `count`。第 `i` 项是与 `pixels[i]` 对应的二元数组 `[文本, 识别得分]`。例如按上面两个框的顺序裁剪并送入识别引擎，可能得到以下结果。

```json
[
  ["订单编号", 0.98],
  ["A1024", 0.93]
]
```

- `rows[i][0]` 是该行的完整字符串。例如 `rows[1][0]` 为 `"A1024"`。
- `rows[i][1]` 沿用原来的计分方式，在移除首尾空白前计算平均值。因此含首尾空白时，分数可能与 `predict_rec` 略有差异。全为 `blank` 时该行是 `["", 0]`。

此 JSON 识别结果不含 token 位置。按相同下标组合 `boxes[i]["points"]`、`boxes[i]["score"]` 和 `rows[i]`，即可同时保留位置、检测得分、文本和识别得分。

### `destroy_engine` 释放引擎

唯一参数 `engine` 是要释放的句柄，返回类型为 `void`，无返回值。传入 `NULL` 无操作。每个成功创建的句柄用完后释放一次，释放后该句柄及其返回的全部指针均失效。

## 示例一：C++ 批量识别两张文本行图片

下面的 `read.cpp` 直接使用 `ocr.h` 中的 `predict_rec`。假设应用已经解码出两张文本行图，分别为高 32、宽 160 和高 48、宽 96。为了直接展示内存布局，示例从 `line0.bgr` 和 `line1.bgr` 读取无文件头的原始像素，分别占 15360 和 13824 字节。使用 OpenCV 时，也可以直接传连续 `CV_8UC3` 图像的 `data`，非连续的裁剪区域需先 `clone()`。

```cpp
#include "ocr.h"
#include <string_view>
#include <fstream>
#include <iostream>

int main() {
    unsigned char line0[32 * 160 * 3], line1[48 * 96 * 3];
    if (!std::ifstream("line0.bgr", std::ios::binary).read(
            reinterpret_cast<char*>(line0), sizeof line0) ||
        !std::ifstream("line1.bgr", std::ios::binary).read(
            reinterpret_cast<char*>(line1), sizeof line1)) {
        std::cerr << "Cannot read BGR input\n";
        return 1;
    }

    Engine* rec = create_engine("models/rec", 0, 0, 0.0f);
    if (!rec) return 2;

    unsigned char* pixels[] = {line0, line1};
    int sizes[] = {32, 160, 48, 96};  // 高0, 宽0, 高1, 宽1
    const OcrResult* result = predict_rec(rec, 2, pixels, sizes);
    if (!result) {
        destroy_engine(rec);
        return 3;
    }
    for (uint32_t i = 0; i < result->count; ++i) {
        const OcrLine& line = result->lines[i];
        std::cout << line.text << " (" << line.score << ")\n";
        for (uint32_t j = 0; j < line.token_count; ++j) {
            const OcrToken& token = line.tokens[j];
            std::string_view text(line.text + token.offset, token.length);
            std::cout << text << " @ " << token.center << '\n';
        }
    }
    destroy_engine(rec);
}
```

Windows（MinGW-w64）和 Linux 分别使用以下命令编译。

```cmd
g++ -std=c++17 read.cpp ppocr_ncnn.dll -o read.exe
```

```bash
g++ -std=c++17 read.cpp -L. -locr -Wl,-rpath,'$ORIGIN' -o read
```

## 示例二：Python 从整图提取文字和位置

将下面的脚本保存为 `scan.py`，在应用目录运行。脚本用 `ctypes` 加载当前平台的动态库，用 OpenCV 解码图片、裁剪文本行，最后把每行文字、检测框和 token 位置写入 `result.json`。

```bash
python -m pip install numpy opencv-python-headless
python scan.py page.png
```

```python
import ctypes as c
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


class Token(c.Structure):
    _fields_ = [("offset", c.c_uint32), ("length", c.c_uint32),
                ("center", c.c_float), ("score", c.c_float)]


class Line(c.Structure):
    _fields_ = [("text", c.c_char_p), ("score", c.c_float),
                ("token_count", c.c_uint32), ("tokens", c.POINTER(Token))]


class Result(c.Structure):
    _fields_ = [("count", c.c_uint32), ("lines", c.POINTER(Line))]


name = "ppocr_ncnn.dll" if os.name == "nt" else "libocr.so"
lib = c.CDLL(str(Path(name).resolve()))
PixelPtr = c.POINTER(c.c_ubyte)
lib.create_engine.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_float]
lib.create_engine.restype = c.c_void_p
lib.predict.argtypes = [c.c_void_p, c.c_int, c.c_int,
                        c.POINTER(PixelPtr), c.POINTER(c.c_int)]
lib.predict.restype = c.c_char_p
lib.predict_rec.argtypes = [c.c_void_p, c.c_int, c.POINTER(PixelPtr), c.POINTER(c.c_int)]
lib.predict_rec.restype = c.POINTER(Result)
lib.destroy_engine.argtypes = [c.c_void_p]
lib.destroy_engine.restype = None


def predict(engine, detect, images):
    if not images:
        return []
    # 保留数组引用，确保调用期间每个指针都有效
    arrays = [np.ascontiguousarray(im, dtype=np.uint8) for im in images]
    n = len(arrays)
    pixels = (PixelPtr * n)(*(im.ctypes.data_as(PixelPtr) for im in arrays))
    sizes = (c.c_int * (2 * n))(*(v for im in arrays for v in im.shape[:2]))
    if detect:
        raw = lib.predict(engine, 1, n, pixels, sizes)
        if raw is None:
            raise RuntimeError("检测失败")
        return json.loads(raw)
    result = lib.predict_rec(engine, n, pixels, sizes)
    if not result or result.contents.count != n:
        raise RuntimeError("识别失败")
    rows = []
    for i in range(n):
        line = result.contents.lines[i]
        raw = line.text
        tokens = []
        for j in range(line.token_count):
            token = line.tokens[j]
            value = raw[token.offset:token.offset + token.length]
            tokens.append({"text": value.decode("utf-8"), "center": token.center, "score": token.score})
        rows.append({"text": raw.decode("utf-8"), "rec_score": line.score, "tokens": tokens})
    return rows


def crop(image, points):
    src = np.asarray(points, dtype=np.float32)
    w = max(2, round(float(np.linalg.norm(src[1] - src[0]))))
    h = max(2, round(float(np.linalg.norm(src[3] - src[0]))))
    dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h))


def scan(filename):
    image = cv2.imdecode(np.fromfile(filename, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图片 {filename}")
    det = lib.create_engine(b"models/det", 1, 768, 0.45)
    if not det:
        raise RuntimeError("检测模型加载失败")
    try:
        boxes = predict(det, 1, [image])
    finally:
        lib.destroy_engine(det)
    if not boxes:
        return []

    lines = [crop(image, box["points"]) for box in boxes]
    rec = lib.create_engine(b"models/rec", 0, 0, 0.0)
    if not rec:
        raise RuntimeError("识别模型加载失败")
    try:
        rows = predict(rec, 0, lines)
    finally:
        lib.destroy_engine(rec)
    return [
        {"points": box["points"], "det_score": box["score"], **row}
        for box, row in zip(boxes, rows)
    ]


if __name__ == "__main__":
    records = scan(sys.argv[1])
    for item in records:
        print(item["text"], item["rec_score"])
    Path("result.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
```

`cv2.IMREAD_COLOR` 得到形状为 `(高, 宽, 3)` 的 BGR 数组。检测入口返回 JSON，识别入口返回结构体指针。示例在释放引擎前将行文本和 token 复制到 Python 对象中。对经过旋转的行图，`center` 沿旋转后行图的横轴计算。

`scan()` 返回的 `records` 可以直接用于业务逻辑。例如 `[r["text"] for r in records if r["rec_score"] >= 0.9]` 会提取识别得分至少为 0.9 的文本。没有检测框时，`records` 为 `[]`。

# Benchmark

各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。

## 加载与导入耗时

NCNN768 与 NCNN4000 共用一次 `ppocr_ncnn.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。

| 项目                    |            PyTorch |            NCNN768 |           NCNN4000 |
| ----------------------- | -----------------: | -----------------: | -----------------: |
| DLL 加载 / PyTorch 导入 | 2413.66 ms (1.00×) | 1.38 ms (1749.66×) | 1.38 ms (1749.66×) |

## 各图片耗时

端到端耗时包含检测、裁剪和识别。固定裁剪识别使用 NCNN768 检测框生成的同一批裁剪图。

| 图片      | 项目         |            PyTorch |            NCNN768 |           NCNN4000 |
| --------- | ------------ | -----------------: | -----------------: | -----------------: |
| ocr_0.png | 检测         | 5628.04 ms (1.00×) | 547.95 ms (10.27×) | 6836.76 ms (0.82×) |
| ocr_0.png | 端到端       | 8680.00 ms (1.00×) | 1467.72 ms (5.91×) | 7799.22 ms (1.11×) |
| ocr_0.png | 固定裁剪识别 | 2549.19 ms (1.00×) |  922.03 ms (2.76×) |  986.33 ms (2.58×) |
| ocr_1.jpg | 检测         | 3101.49 ms (1.00×) | 1008.20 ms (3.08×) | 3540.62 ms (0.88×) |
| ocr_1.jpg | 端到端       | 3662.94 ms (1.00×) | 1258.13 ms (2.91×) | 3808.51 ms (0.96×) |
| ocr_1.jpg | 固定裁剪识别 |  495.42 ms (1.00×) |  243.94 ms (2.03×) |  267.34 ms (1.85×) |
| ocr_2.jpg | 检测         | 3893.04 ms (1.00×) |  844.90 ms (4.61×) | 4357.30 ms (0.89×) |
| ocr_2.jpg | 端到端       | 6117.28 ms (1.00×) | 1503.30 ms (4.07×) | 5032.22 ms (1.22×) |
| ocr_2.jpg | 固定裁剪识别 | 2040.68 ms (1.00×) |  659.57 ms (3.09×) |  654.43 ms (3.12×) |
| ocr_3.jpg | 检测         | 6792.76 ms (1.00×) | 1199.73 ms (5.66×) | 8720.74 ms (0.78×) |
| ocr_3.jpg | 端到端       | 7393.78 ms (1.00×) | 1290.22 ms (5.73×) | 8811.01 ms (0.84×) |
| ocr_3.jpg | 固定裁剪识别 |  391.21 ms (1.00×) |   88.46 ms (4.42×) |   94.13 ms (4.16×) |

# 编译

## 准备依赖

安装 CMake 3.20 或更新版本、Ninja 和目标所需的 GCC 工具链。从下列发布页下载源码压缩包，按指定文件名放入仓库的 `deps/` 目录。构建脚本会解压源码，构建静态版 ncnn 和 OpenCV，并将它们链接进 OCR 动态库。

| 依赖                                                                                | 压缩包路径                           |
| ----------------------------------------------------------------------------------- | ------------------------------------ |
| [ncnn 20261020](https://github.com/Tencent/ncnn/releases#release-20261020) 完整源码 | `deps/ncnn-20261020-full-source.zip` |
| [OpenCV 5.1.0](https://github.com/opencv/opencv/releases/tag/5.1.0) 源码            | `deps/opencv-5.1.0.zip`              |

## Windows x86-64

将 x86-64 MinGW-w64 的 `gcc`、`g++`，以及 `cmake`、`ninja` 和 `tar` 加入 `PATH`。在仓库根目录运行以下命令。

```cmd
.\build-windows-x86_64.cmd
```

产物为 `build/windows-x86_64/ppocr_ncnn.dll`，编译数据库为 `build/windows-x86_64/ocr/compile_commands.json`。脚本自动安装 ncnn，并从 OpenCV 的构建目录获取 CMake 配置。

## Linux x86-64

在 x86-64 Linux 主机上使用 GCC 原生编译。以 Ubuntu 24.04 为例，在仓库根目录运行以下命令。

```bash
sudo apt-get install cmake ninja-build g++
bash build-linux-x86_64.sh
```

产物为 `build/linux-x86_64/libocr.so`。

## Linux arm64

在 arm64 Ubuntu 主机上使用 GCC 原生编译。

```bash
sudo apt-get install cmake ninja-build g++
bash build-linux-arm64.sh
```

在 x86-64 Ubuntu 主机上，安装 AArch64 GCC 交叉工具链后运行同一个脚本。

```bash
sudo apt-get install cmake ninja-build g++-aarch64-linux-gnu
bash build-linux-arm64.sh
```

产物为 `build/linux-arm64/libocr.so`。

## Linux 构建目录和运行时依赖

Linux 脚本按目标架构保存中间文件，可用 `JOBS` 设置并行任务数。在 WSL 中，可以通过 `OCR_BUILD_ROOT` 把中间文件放在 Linux 文件系统上。最终产物仍写入仓库的 `build/` 目录。

```bash
OCR_BUILD_ROOT="$HOME/ocr-build" JOBS=6 bash build-linux-arm64.sh
```

运行 Linux 产物时，目标系统需要提供与构建工具链兼容的 glibc、`libstdc++` 和 OpenMP 运行库 `libgomp`。
