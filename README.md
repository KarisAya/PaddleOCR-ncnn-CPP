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

先按下方的[编译说明](#编译)生成动态库，再按运行环境加载对应的文件。

| 运行环境       | 动态库                         |
| -------------- | ------------------------------ |
| Windows x86-64 | `build/windows-x86_64/ppocr_ncnn.dll` |
| Linux x86-64   | `build/linux-x86_64/libocr.so` |
| Linux arm64    | `build/linux-arm64/libocr.so`  |

仓库里的 ncnn 示例模型目录如下。`create_engine` 的 `path` 参数接收其中一个模型目录，内部会拼接 `model.param` 和 `model.bin`，识别模式还会读取与模型匹配的 `ppocr_keys.txt`。

```text
ocr_usage/models/
├── PP-OCRv6_medium_det/
│   ├── model.param
│   └── model.bin
└── PP-OCRv6_medium_rec/
    ├── model.param
    ├── model.bin
    └── ppocr_keys.txt
```

## 动态库接口

[bridge.cpp](bridge.cpp) 导出三个 C ABI 函数。C++ 调用方可以按以下签名声明，`Engine` 作为不透明句柄使用。

```cpp
struct Engine;

extern "C" {
Engine* create_engine(const char* path, int detect, int side, float threshold);
void destroy_engine(Engine* engine);
const char* predict(Engine* engine, int detect, int count, unsigned char** pixels, int* sizes);
}
```

1. **创建引擎**。检测传 `detect=1`，识别传 `detect=0`。检测的 `side` 控制缩放时的长边上限，`threshold` 是检测框的最低得分。Python 封装默认使用 `768` 和 `0.45`。识别模式忽略这两个参数。初始化失败返回空指针。
2. **准备输入**。每张图传入连续存储的 8 位三通道 BGR 像素，按行排列，每行占 `width * 3` 字节。`pixels` 包含 `count` 个像素缓冲区指针，`sizes` 包含 `2 * count` 个整数，依次为 `[高0, 宽0, 高1, 宽1, ...]`。缓冲区应保持有效直到 `predict` 返回。使用 OpenCV 时，非连续的 `CV_8UC3` 图像（例如部分 ROI）需要先 `clone()`。
3. **调用推理**。`predict` 的 `detect` 必须与创建引擎时一致。检测时传整图并设置 `count=1`，源码只处理第一张图。识别时可一次传入多个文本行裁剪图，结果顺序与输入一致。仅识别已有文本行时，可以直接创建识别引擎并传入裁剪图。
4. **读取结果并释放**。成功时返回 UTF-8 JSON 字符串，捕获到异常时返回空指针。字符串由引擎持有，调用方应在同一引擎的下次推理或销毁前解析或复制，无需释放该字符串。同一引擎的调用应串行执行。处理完毕后调用 `destroy_engine` 释放引擎。

检测返回由 `points` 和 `score` 组成的对象数组。四点依次为左上、右上、右下、左下，每个点是原图中的 `[x, y]` 像素坐标。没有检测框时返回 `[]`。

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
  }
]
```

识别返回 `[文本, 得分]` 数组。得分是识别出的字符得分的算术平均值，没有字符得分时为 `0`。

```json
[["示例文字", 0.98]]
```

整图 OCR 需要先检测，再按每个检测框的四点做透视裁剪，最后批量识别裁剪图。调用方按检测框顺序生成裁剪图，即可把每行识别结果和对应的检测框配对。[ocr_usage/main.py](ocr_usage/main.py) 提供了透视裁剪的实现。

## Python 示例（Windows x86-64）

[ncnn_backend.py](ocr_usage/ncnn_backend.py) 使用 `ctypes` 加载 `build/windows-x86_64/ppocr_ncnn.dll`。示例先用 Pillow 将图片转成 RGB，封装会将 RGB 转成连续的 BGR 缓冲区再传入 C++。在仓库根目录安装示例所需依赖。

```powershell
python -m pip install numpy pillow opencv-python-headless
```

把下面的代码保存为 `ocr_usage/ocr_example.py`，然后在仓库根目录运行 `python ocr_usage/ocr_example.py`。

```python
from pathlib import Path

from PIL import Image, ImageOps

from main import crop
from ncnn_backend import Engine

usage = Path(__file__).resolve().parent

models = usage / "models"
confidence = 0.45

detector = Engine(str(models / "PP-OCRv6_medium_det"), detect=True,
                  side=768, confidence=confidence)
recognizer = Engine(str(models / "PP-OCRv6_medium_rec"))

with Image.open(usage / "OCR测试图片" / "ocr_0.png") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")

boxes = detector.detect(image, confidence)
lines = recognizer.read(crop(image, boxes))
for box, (text, score) in zip(boxes, lines):
    print(box["points"], text, f"{score:.3f}")
```

`Engine.detect()` 所传的 `confidence` 要与创建检测引擎时一致。可以在多张图之间复用两个 `Engine` 实例。空裁剪列表会直接返回 `[]`，封装会在实例回收时释放对应的原生引擎。Linux 调用同一组导出函数，使用 Python 封装时需把 `ctypes.CDLL` 的路径设为对应架构的 `libocr.so`，并用 `os.fsencode(path)` 编码模型路径。

# Benchmark

各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。

## 加载与导入耗时

NCNN768 与 NCNN4000 共用一次 `ppocr_ncnn.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。

| 项目                    |            PyTorch |            ppocr_ncnn.dll |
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
