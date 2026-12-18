# 说明

本项目完全用 GCC 编译。

Det 模型为 [PP-OCRv6-Det Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)
Rec 模型为 [PP-OCRv6-Rec Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors)

当然理论上可以使用其他模型，可以在 [原仓库](https://github.com/Avafly/PaddleOCR-ncnn-CPP) 的 Release 中下载，但需要按文件名约定改一下名。

## 文件名约定

Det 模型需包含 `model.bin`, `model.param`
Rec 模型需包含 `model.bin`, `model.param`, `ppocr_keys.txt`

# 使用方法

Windows 构建生成 `ocr.dll`，Linux 构建生成 `libocr.so`。

# Benchmark

各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。

## 加载与导入耗时

NCNN768 与 NCNN4000 共用一次 `ocr.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。

| 项目                    |            PyTorch |            ocr.dll |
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

| 依赖 | 压缩包路径 |
| --- | --- |
| [ncnn 20261020](https://github.com/Tencent/ncnn/releases#release-20261020) 完整源码 | `deps/ncnn-20261020-full-source.zip` |
| [OpenCV 5.1.0](https://github.com/opencv/opencv/releases/tag/5.1.0) 源码 | `deps/opencv-5.1.0.zip` |

## Windows x86-64

将 x86-64 MinGW-w64 的 `gcc`、`g++`，以及 `cmake`、`ninja` 和 `tar` 加入 `PATH`。在仓库根目录运行以下命令。

```cmd
.\build-windows-x86_64.cmd
```

产物为 `build/gcc/ocr.dll`，编译数据库为 `build/gcc/compile_commands.json`。脚本自动安装 ncnn，并从 OpenCV 的构建目录获取 CMake 配置。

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
