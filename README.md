# 说明

Det 模型为 [PP-OCRv6-Det Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors)
Rec 模型为 [PP-OCRv6-Rec Medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors)

当然理论上可以使用其他模型，可以在 [原仓库](https://github.com/Avafly/PaddleOCR-ncnn-CPP) 的 Release 中下载，但需要按文件名约定改一下名。

## 文件名约定

Det 模型需包含 `model.bin`, `model.param`
Rec 模型需包含 `model.bin`, `model.param`, `ppocr_keys.txt`

# 使用方法

## 准备动态库和模型

从 Release 下载与调用进程架构匹配的预编译包，或按[编译说明](#编译)自行构建。将 `ppocr_ncnn` 动态库复制到应用目录，保留文件名。

| 运行环境            | CMake preset     | 本地构建产物                            |
| ------------------- | ---------------- | --------------------------------------- |
| Windows x86-64      | `windows-x86_64` | `build/windows-x86_64/ppocr_ncnn.dll`   |
| Linux x86-64        | `linux-x86_64`   | `build/linux-x86_64/libppocr_ncnn.so`   |
| Linux arm64         | `linux-arm64`    | `build/linux-arm64/libppocr_ncnn.so`    |
| macOS Apple Silicon | `macos-arm64`    | `build/macos-arm64/libppocr_ncnn.dylib` |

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

# OCR Benchmark 报告

# 编译

使用 CMake 3.21+、Ninja 和已初始化的 vcpkg，设置 `VCPKG_ROOT` 指向 vcpkg 根目录。首次配置时，CMake 会按 [vcpkg.json](vcpkg.json) 安装 ncnn、OpenCV 4 和 Clipper2。四个 preset 都静态链接这些依赖。

- Windows 使用 MinGW-w64 GCC 和 libgomp（MSYS2 UCRT64）。
- Linux 使用 GCC。`linux-arm64` 也支持在 x86-64 Linux 上用 `aarch64-linux-gnu-g++` 交叉编译。运行时需要兼容的 glibc、libstdc++ 和 libgomp。
- macOS 使用 Apple Clang 和 Homebrew 的 `libomp`。配置前执行 `export CMAKE_PREFIX_PATH="$(brew --prefix libomp)"`。

在仓库根目录执行以下命令，将 `windows-x86_64` 换成[平台表](#准备动态库和模型)里的 preset。默认只构建 `ppocr_ncnn` 动态库。最后一步可选，用于将动态库、头文件和许可证放入 `package/`。

```sh
cmake --preset windows-x86_64
cmake --build --preset windows-x86_64
cmake --install build/windows-x86_64 --prefix package --strip
```

如需把构建目录放在 WSL 的 Linux 文件系统，可将 [CMakeUserPresets.json.example](CMakeUserPresets.json.example) 复制为 `CMakeUserPresets.json`，再使用 `linux-arm64-local`。`VCPKG_MAX_CONCURRENCY` 和 `CMAKE_BUILD_PARALLEL_LEVEL` 分别控制依赖和项目的编译并行度。
