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

下文的 C/C++ 示例从应用目录运行。目录名可以自定，模型文件名固定。检测和识别可以单独使用。处理已经裁好并转正的行图时，只需要识别模型和配套字典。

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

用 `ocr_create_detector` 和 `ocr_create_recognizer` 创建句柄。两种句柄都调用 `ocr_predict`，直接读取结构体。

```c
OcrEngine* ocr_create_detector(const char* model_dir, int32_t max_side, float threshold);
OcrEngine* ocr_create_recognizer(const char* model_dir);
const OcrResult* ocr_predict(OcrEngine* engine, const OcrImage* images, int32_t count);
const char* ocr_last_error(void);
void ocr_destroy(OcrEngine* engine);
```

- `model_dir` 是以 `\0` 结尾的 **UTF-8** 模型目录。相对路径从进程工作目录解析。Windows 内部用宽字符路径打开参数、权重和字典。Python 传入 `str` 或 `Path` 即可，直接调用 C 接口时用 `path.encode("utf-8")`。
- `max_side` 是检测缩放的目标长边上限，传正整数，例如 `768`。模型输入的宽高会对齐到 32 的倍数，最小为 32。`threshold` 是检测框得分下限，范围 `[0, 1]`，例如 `0.45f`。
- 创建和推理失败时返回 `NULL`。在同一线程下一次创建或推理前调用 `ocr_last_error()` 读取错误说明。成功后错误说明为空字符串。正常的空批次、无文字图片和空行都有非空的结果指针。
- 每个句柄只持有自己的模型和结果。**同一句柄的调用要串行执行**，在下一次推理或释放该句柄之前读取或复制结果，包括所有嵌套指针。另一个句柄的调用不影响这些数据。`ocr_destroy` 释放句柄，传 `NULL` 无操作。无需单独释放结果或错误说明。

### 输入图片

```c
typedef struct OcrImage {
    const uint8_t* data;
    int32_t width;
    int32_t height;
    int32_t stride;
} OcrImage;
```

`images` 指向 `count` 张已解码的 8 位三通道 **BGR** 图。像素从左到右、从上到下存储，宽高为正。`data` 指向左上角像素，调用方负责保证像素缓冲区在调用期间有效。`stride` 是相邻行起点的字节间距，至少为 `width * 3`。紧密排列时可传 `0`。OpenCV 的 `CV_8UC3` 裁剪区域可直接传 `data` 和 `step[0]`，行末允许有填充。每张图的 `stride * height` 应在有符号 32 位整数范围内。

检测可以一次传多张整图，识别可以一次传多张大小不同的行图。`count` 为 `0` 时允许 `images` 为 `NULL`，返回的 `count` 也为 `0`，对应的数组指针为 `NULL`。

### 读取结果

[ocr.h](src/ocr.h) 定义了完整的 C11 / C++ 结构体。`kind` 和 `count` 均为 `uint32_t`。两个数组指针共享一个匿名联合体，按 `kind` 读取对应成员。`count` 始终等于输入图片数。

| `kind`                 | 第 `i` 张输入的结果     | 含义                                                               |
| ---------------------- | ----------------------- | ------------------------------------------------------------------ |
| `OCR_DETECTION`（1）   | `result->detections[i]` | `OcrDetection`，包含 `box_count` 个 `OcrBox`                       |
| `OCR_RECOGNITION`（2） | `result->lines[i]`      | `OcrLine`，包含整行 `text`、`score` 和 `token_count` 个 `OcrToken` |

整图 OCR 先检测，再按框裁剪并转正，然后按裁剪顺序将行图送入识别句柄。下面的 C 函数展示如何遍历批次内每张图片的框。

```c
#include "ocr.h"
#include <stdio.h>

int detect_pages(OcrEngine* det, const OcrImage* pages, int32_t count) {
    const OcrResult* r = ocr_predict(det, pages, count);
    if (!r) {
        fprintf(stderr, "%s\n", ocr_last_error());
        return 1;
    }
    if (r->kind != OCR_DETECTION) return 2;
    for (uint32_t i = 0; i < r->count; ++i) {
        const OcrDetection* page = &r->detections[i];
        for (uint32_t j = 0; j < page->box_count; ++j) {
            const OcrBox* box = &page->boxes[j];
            printf("page %u, score %.3f", (unsigned)i, box->score);
            for (int k = 0; k < 4; ++k)
                printf(" (%d,%d)", (int)box->points[k].x, (int)box->points[k].y);
            puts("");
        }
    }
    return 0;
}
```

`OcrBox.points[4]` 的顺序为左上、右上、右下、左下。每个点为原图的整数像素坐标，原点在左上角，向右为 `x` 正方向，向下为 `y` 正方向。`score` 为检测框得分。无文字的图片保留在批次中，`box_count` 为 0，`boxes` 为 `NULL`。框的顺序不保证是阅读顺序。

### 识别文本和 CTC 位置

`OcrLine.text` 是以 `\0` 结尾的 UTF-8 字符串。解码移除首尾 ASCII 空白，保留内部空格。空行仍占一个位置，`text` 为 `""`，`token_count` 为 0，`tokens` 为 `NULL`。

| 字段                        | 含义                                                                                                   |
| --------------------------- | ------------------------------------------------------------------------------------------------------ |
| `OcrToken.offset`、`length` | 在整行 `text` 中的 UTF-8 字节偏移和字节长度。按顺序拼接各段可还原整行，一个词条可以有多个字符。        |
| `OcrToken.center`           | 相对于送入识别接口的行图宽度的估计位置，左端为 0，右端为 1。包括图中原有的留白。                       |
| `OcrToken.score`            | 该词条连续激活区间第一个时间步的得分。                                                                 |
| `OcrLine.score`             | 去重后、移除首尾空白前的非 blank 标签平均分。全为 blank 时得分为 0，仅含空格时文本为空但得分可能非零。 |

例如 `图片OCR` 中，`图`、`片`、`O` 的 `(offset, length)` 分别为 `(0, 3)`、`(3, 3)`、`(6, 1)`。Python 应先对 `bytes` 切片，再用 UTF-8 解码。

### 用中心位置计算选区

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

## C++ 批量识别两张行图

将下面的代码保存为 `read.cpp`。示例从 `line0.bgr` 和 `line1.bgr` 读取无文件头的 BGR 原始像素。两张图的宽高分别为 160 × 32 和 96 × 48，文件大小分别为 15360 和 13824 字节。

```cpp
#include "ocr.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>

int main() {
    uint8_t line0[32 * 160 * 3], line1[48 * 96 * 3];
    if (!std::ifstream("line0.bgr", std::ios::binary).read(
            reinterpret_cast<char*>(line0), sizeof line0) ||
        !std::ifstream("line1.bgr", std::ios::binary).read(
            reinterpret_cast<char*>(line1), sizeof line1)) return 1;

    std::unique_ptr<OcrEngine, decltype(&ocr_destroy)> rec(
        ocr_create_recognizer("models/rec"), ocr_destroy);
    if (!rec) {
        std::cerr << ocr_last_error() << '\n';
        return 2;
    }
    const OcrImage images[] = {{line0, 160, 32, 0}, {line1, 96, 48, 0}};
    const auto* result = ocr_predict(rec.get(), images, 2);
    if (!result) {
        std::cerr << ocr_last_error() << '\n';
        return 3;
    }
    for (uint32_t i = 0; i < result->count; ++i) {
        const auto& line = result->lines[i];
        std::cout << line.text << " (" << line.score << ")\n";
        for (uint32_t j = 0; j < line.token_count; ++j) {
            const auto& token = line.tokens[j];
            std::string_view text(line.text + token.offset, token.length);
            std::cout << text << " @ " << token.center << '\n';
        }
    }
}
```

Windows（MinGW-w64）和 Linux 分别使用以下命令编译。

```cmd
g++ -std=c++17 read.cpp ppocr_ncnn.dll -o read.exe
```

```bash
g++ -std=c++17 read.cpp -L. -locr -Wl,-rpath,'$ORIGIN' -o read
```

## Python 从整图提取文字和位置

[ocr_usage/ncnn_backend.py](ocr_usage/ncnn_backend.py) 提供了对应的 `ctypes` 结构和函数声明。按 [Python 示例](ocr_usage/README.md) 准备环境后，在 `ocr_usage` 中将以下脚本保存为 `scan.py`，执行 `uv run --frozen python scan.py page.png`。示例将结果写入 `result.json`。

```python
import json
import sys
from pathlib import Path
from PIL import Image, ImageOps
from main import crop
from ncnn_backend import Detector, Recognizer

with Image.open(sys.argv[1]) as source:
    image = ImageOps.exif_transpose(source).convert("RGB")
with Detector("models/PP-OCRv6_medium_det") as det, Recognizer("models/PP-OCRv6_medium_rec") as rec:
    boxes = det.detect(image)
    lines = rec.read(crop(image, boxes))
records = [
    {"points": box["points"], "det_score": box["score"], "text": line["text"],
     "rec_score": line["score"], "tokens": line["tokens"]}
    for box, line in zip(boxes, lines, strict=True)
]
Path("result.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
```

Python 封装接收 RGB 图片，负责转换为 BGR，并在返回前将所有结果复制到 Python 对象。`crop()` 会对高宽比达到 1.5 的行图逆时针旋转 90 度。此时 `center` 沿旋转后的横轴计算。

# OCR Benchmark 报告

各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。

## 加载与导入耗时

NCNN768 与 NCNN4000 共用一次 `ppocr_ncnn.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。

| 项目                    |            PyTorch |            NCNN768 |           NCNN4000 |
| ----------------------- | -----------------: | -----------------: | -----------------: |
| DLL 加载 / PyTorch 导入 | 5779.47 ms (1.00×) | 2.10 ms (2752.91×) | 2.10 ms (2752.91×) |

## 各图片耗时

端到端耗时包含检测、裁剪和识别。固定裁剪识别使用 NCNN768 检测框生成的同一批裁剪图。

| 图片      | 项目         |            PyTorch |            NCNN768 |           NCNN4000 |
| --------- | ------------ | -----------------: | -----------------: | -----------------: |
| ocr_0.png | 检测         | 6208.77 ms (1.00×) | 568.88 ms (10.91×) | 6448.96 ms (0.96×) |
| ocr_0.png | 端到端       | 9461.55 ms (1.00×) | 1591.93 ms (5.94×) | 7433.95 ms (1.27×) |
| ocr_0.png | 固定裁剪识别 | 2745.70 ms (1.00×) | 1174.23 ms (2.34×) |  896.08 ms (3.06×) |
| ocr_1.jpg | 检测         | 3314.96 ms (1.00×) |  979.47 ms (3.38×) | 3802.50 ms (0.87×) |
| ocr_1.jpg | 端到端       | 3874.22 ms (1.00×) | 1232.31 ms (3.14×) | 4130.53 ms (0.94×) |
| ocr_1.jpg | 固定裁剪识别 |  521.90 ms (1.00×) |  254.27 ms (2.05×) |  315.13 ms (1.66×) |
| ocr_2.jpg | 检测         | 3997.82 ms (1.00×) |  838.54 ms (4.77×) | 4896.46 ms (0.82×) |
| ocr_2.jpg | 端到端       | 6213.37 ms (1.00×) | 1527.49 ms (4.07×) | 5662.99 ms (1.10×) |
| ocr_2.jpg | 固定裁剪识别 | 2071.33 ms (1.00×) |  666.22 ms (3.11×) |  847.68 ms (2.44×) |
| ocr_3.jpg | 检测         | 7109.29 ms (1.00×) | 1206.06 ms (5.89×) | 9459.09 ms (0.75×) |
| ocr_3.jpg | 端到端       | 7832.40 ms (1.00×) | 1297.85 ms (6.03×) | 9541.59 ms (0.82×) |
| ocr_3.jpg | 固定裁剪识别 |  403.00 ms (1.00×) |   90.19 ms (4.47×) |   96.81 ms (4.16×) |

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

## 接口测试

构建动态库后，在对应的原生平台执行以下命令。Linux 请将目录替换成实际的 `linux-x86_64/ocr` 或 `linux-arm64/ocr` 构建目录。测试用临时生成的小模型检查 UTF-8 路径、批次顺序、行步长、错误处理和 CTC 解码。

```bash
cmake --build build/windows-x86_64/ocr --target ctc_decode_test ocr_api_test
ctest --test-dir build/windows-x86_64/ocr --output-on-failure
```
