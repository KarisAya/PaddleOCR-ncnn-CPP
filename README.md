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

`ocr_usage/` 仅供参考。应用直接调用 DLL 或 SO 导出的三个 C 函数，无需引入仓库里的示例代码。

## 动态库接口

将以下声明保存为 `ocr.h` 即可在 C 或 C++ 中使用。`Engine` 是不透明句柄，调用方只保存和传递指针。

```c
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

typedef struct Engine Engine;
Engine* create_engine(const char* path, int detect, int side, float threshold);
const char* predict(Engine* engine, int detect, int count, unsigned char** pixels, int* sizes);
void destroy_engine(Engine* engine);

#ifdef __cplusplus
}
#endif
```

### `create_engine` 加载模型

| 参数        | 含义                                                                                      |
| ----------- | ----------------------------------------------------------------------------------------- |
| `path`      | 以 `\0` 结尾的模型目录路径，如 `models/det` 或 `models/rec`。相对路径从进程工作目录解析。 |
| `detect`    | `1` 加载检测模型，用于定位文字。`0` 加载识别模型，用于读取文本行。                        |
| `side`      | 检测时缩放的目标长边上限，单位为像素，例如 `768`。识别时忽略，可传 `0`。                  |
| `threshold` | 检测框最低得分，例如 `0.45f`。识别时忽略，可传 `0.0f`。                                   |

成功返回可重复使用的 `Engine*`，初始化失败返回 `NULL`。整图 OCR 需要分别创建检测和识别两个引擎。

### `predict` 执行检测或识别

| 参数     | 含义                                                                             |
| -------- | -------------------------------------------------------------------------------- |
| `engine` | `create_engine` 成功返回且尚未销毁的句柄。                                       |
| `detect` | 与创建该引擎时一致。`1` 检测整图，`0` 识别文本行。                               |
| `count`  | 输入图片数。检测时传 `1`，只处理第一张图。识别时传本批文本行图片数。             |
| `pixels` | 含 `count` 个指针的数组。`pixels[i]` 指向第 `i` 张图的第一个像素。               |
| `sizes`  | 含 `2 * count` 个 `int` 的数组，依次为 `[高0, 宽0, 高1, 宽1, ...]`，单位为像素。 |

每张图都要先解码为 **8 位三通道 BGR**，从上到下逐行连续存储，字节顺序为 `B0 G0 R0 B1 G1 R1 ...`。高、宽均为正数，每行恰好 `宽 × 3` 字节，行尾不能有填充。不要传入 PNG 或 JPEG 文件的压缩字节。两个数组和所有像素缓冲区都必须保持有效，直到调用返回。

**返回值**为 `const char*`。先检查指针，捕获到异常时函数返回 `NULL`。非空指针指向以 `\0` 结尾的 UTF-8 JSON 字符串，顶层始终是数组。`[]` 是有效结果。字符串由引擎持有，不能修改或释放。请在同一引擎下次推理或销毁前完成解析或复制，同一引擎上的调用应串行执行。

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
- `rows[i][1]` 是该行已解码字符得分的算术平均值。没有识别出字符时该项为 `["", 0]`，仍占用原来的位置。

识别结果不含坐标。按相同下标组合 `boxes[i]["points"]`、`boxes[i]["score"]` 和 `rows[i]`，即可同时保留位置、检测得分、文本和识别得分。

### `destroy_engine` 释放引擎

唯一参数 `engine` 是要释放的句柄，返回类型为 `void`，无返回值。传入 `NULL` 无操作。每个成功创建的句柄用完后释放一次，释放后该句柄及其返回的字符串指针均失效。

## 示例一：C++ 批量识别两张文本行图片

下面的 `read.cpp` 使用前面的 `ocr.h` 和单头文件版 nlohmann/json（保存为 `json.hpp`）。假设应用已经解码出两张文本行图，分别为高 32、宽 160 和高 48、宽 96。为了直接展示内存布局，示例从 `line0.bgr` 和 `line1.bgr` 读取无文件头的原始像素，分别占 15360 和 13824 字节。使用 OpenCV 时，也可以直接传连续 `CV_8UC3` 图像的 `data`，非连续的裁剪区域需先 `clone()`。

```cpp
#include "ocr.h"
#include "json.hpp"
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
    const char* raw = predict(rec, 0, 2, pixels, sizes);
    if (!raw) {
        destroy_engine(rec);
        return 3;
    }
    std::cout << raw << '\n';  // 例如 [["订单编号",0.98],["A1024",0.93]]
    auto rows = nlohmann::json::parse(raw);
    destroy_engine(rec);       // rows 已独立持有解析后的数据

    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto text = rows[i][0].get<std::string>();
        double score = rows[i][1].get<double>();
        std::cout << "line" << i << ": " << text << " (" << score << ")\n";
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

## 示例二：Python 从整图提取文字和位置

将下面的脚本保存为 `scan.py`，在应用目录运行。脚本用 `ctypes` 加载当前平台的动态库，用 OpenCV 解码图片、裁剪文本行，最后把每行文字和坐标写入 `result.json`。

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

name = "ppocr_ncnn.dll" if os.name == "nt" else "libocr.so"
lib = c.CDLL(str(Path(name).resolve()))
PixelPtr = c.POINTER(c.c_ubyte)
lib.create_engine.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_float]
lib.create_engine.restype = c.c_void_p
lib.predict.argtypes = [c.c_void_p, c.c_int, c.c_int,
                        c.POINTER(PixelPtr), c.POINTER(c.c_int)]
lib.predict.restype = c.c_char_p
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
    raw = lib.predict(engine, detect, n, pixels, sizes)
    if raw is None:
        raise RuntimeError("推理失败")
    return json.loads(raw.decode("utf-8"))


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
        {"points": box["points"], "det_score": box["score"],
         "text": text, "rec_score": score}
        for box, (text, score) in zip(boxes, rows)
    ]


if __name__ == "__main__":
    records = scan(sys.argv[1])
    for item in records:
        print(item["text"], item["rec_score"])
    Path("result.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
```

`cv2.IMREAD_COLOR` 直接得到形状为 `(高, 宽, 3)` 的 BGR 数组。`pixels` 传各数组的首地址，`sizes` 只取每个数组的前两维。`restype = c.c_char_p` 让 `ctypes` 将返回的字符串复制为 Python `bytes`，空指针则变成 `None`。解码并调用 `json.loads` 后，`boxes` 是字典列表，`rows` 是可按 `(text, score)` 解包的列表。

`scan()` 返回的 `records` 可以直接用于业务逻辑。例如 `[r["text"] for r in records if r["rec_score"] >= 0.9]` 会提取识别得分至少为 0.9 的文本。没有检测框时，`records` 为 `[]`。

# Benchmark

各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。

## 加载与导入耗时

NCNN768 与 NCNN4000 共用一次 `ppocr_ncnn.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。

| 项目                    |            PyTorch |     ppocr_ncnn.dll |
| ----------------------- | -----------------: | -----------------: |
| DLL 加载 / PyTorch 导入 | 3729.33 ms (1.00×) | 0.96 ms (3871.41×) |

## 各图片耗时

端到端耗时包含检测、裁剪和识别。固定裁剪识别使用 NCNN768 检测框生成的同一批裁剪图。

| 图片      | 项目         |            PyTorch |            NCNN768 |           NCNN4000 |
| --------- | ------------ | -----------------: | -----------------: | -----------------: |
| ocr_0.png | 检测         | 5926.81 ms (1.00×) | 536.70 ms (11.04×) | 7851.97 ms (0.75×) |
| ocr_0.png | 端到端       | 9278.98 ms (1.00×) | 1498.87 ms (6.19×) | 9026.25 ms (1.03×) |
| ocr_0.png | 固定裁剪识别 | 2813.73 ms (1.00×) |  889.89 ms (3.16×) |  990.71 ms (2.84×) |
| ocr_1.jpg | 检测         | 3297.87 ms (1.00×) | 1038.57 ms (3.18×) | 4046.41 ms (0.82×) |
| ocr_1.jpg | 端到端       | 3896.30 ms (1.00×) | 1292.09 ms (3.02×) | 4359.50 ms (0.89×) |
| ocr_1.jpg | 固定裁剪识别 |  500.78 ms (1.00×) |  233.98 ms (2.14×) |  303.19 ms (1.65×) |
| ocr_2.jpg | 检测         | 4247.13 ms (1.00×) |  862.53 ms (4.92×) | 4669.25 ms (0.91×) |
| ocr_2.jpg | 端到端       | 6683.65 ms (1.00×) | 1540.93 ms (4.34×) | 5370.94 ms (1.24×) |
| ocr_2.jpg | 固定裁剪识别 | 2218.01 ms (1.00×) |  693.32 ms (3.20×) |  663.15 ms (3.34×) |
| ocr_3.jpg | 检测         | 7080.80 ms (1.00×) | 1230.61 ms (5.75×) | 8996.76 ms (0.79×) |
| ocr_3.jpg | 端到端       | 7796.42 ms (1.00×) | 1347.21 ms (5.79×) | 9083.68 ms (0.86×) |
| ocr_3.jpg | 固定裁剪识别 |  417.07 ms (1.00×) |   99.19 ms (4.20×) |   87.98 ms (4.74×) |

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
