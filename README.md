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

C/C++ 调用方将 [src/ppocr_ncnn.h](src/ppocr_ncnn.h) 复制到应用的头文件目录即可。头文件只依赖标准库。

## 动态库接口

调用方负责读图和格式转换。`OcrImage` 从上往下存放 BGR8 像素，`stride` 为相邻两行的字节间距，紧密排列时可填 `0`。输入缓冲区只需在本次调用期间有效。模型路径使用以 `\0` 结尾的 UTF-8 字符串。

模型可以重复使用。每次调用返回独立的只读列表，用 `count` 和 `items[i]` 访问。即使再次预测或销毁模型，已返回的结果也仍然有效。空列表的 `count` 为 `0`，`items` 为 `NULL`。返回 `NULL` 表示失败，可在当前线程下一次创建、预测或裁剪前调用 `ocr_last_error()` 读取原因。

| 函数          | 输入                       | 返回值                               | 释放函数           |
| ------------- | -------------------------- | ------------------------------------ | ------------------ |
| `ocr_predict` | 检测模型、识别模型、原图   | 每个文字框的四角、检测分数和字符列表 | `free_ocr_results` |
| `det_predict` | 检测模型、原图             | 文字框四角和检测分数                 | `free_det_results` |
| `crop_rects`  | 四角数组、数量、原图       | 按输入顺序透视校正的行图             | `free_images`      |
| `rec_predict` | 识别模型、裁好的单行文字图 | 字符列表                             | `free_tokens`      |

只释放每次调用返回的顶层列表。`OcrResult.tokens` 和字符字符串随整图结果一起释放，裁剪图的像素随图像列表一起释放。`Token.character` 是一个 UTF-8 字典项，可能包含多个字符。`offset` 表示该项在行图中的水平中心位置，归一化到 `[0, 1]`。`Token.score` 是识别分数，`OcrResult.score` 是检测分数。

### 整图识别（C）

将调用方准备好的图像传给 `read_page`。处理多张图片时，可将创建和销毁模型的代码移到循环外。

```c
#include <stdio.h>

#include "ppocr_ncnn.h"

int read_page(const OcrImage* image) {
    int return_code = -1;
    OcrModel* det = NULL;
    OcrModel* rec = NULL;
    const OcrResultList* lines = NULL;
    det = ocr_create_detector("models/det", 768, 0.45f);
    if(!det) goto cleanup;
    rec = ocr_create_recognizer("models/rec");
    if(!rec) goto cleanup;
    lines = ocr_predict(det, rec, image);
    if(!lines) goto cleanup;
    for (uint32_t i = 0; i < lines->count; ++i) {
        const TokenList tokens = lines->items[i].tokens;
        for (uint32_t j = 0; j < tokens.count; ++j)
            fputs(tokens.items[j].character, stdout);
        putchar('\n');
    }
    return_code = 0;
cleanup:
    if(lines) free_ocr_results(lines);
    if(rec) destroy_model(rec);
    if(det) destroy_model(det);
    return return_code;
}
```

### 分步识别（C++）

需要筛选或重排检测框时，先提取 `corners` 形成连续数组。`points[0..3]` 依次是左上、右上、右下、左下四个像素坐标。`crop_rects` 要求四点位于图内并构成凸四边形。已有单行文字图时，直接调用 `rec_predict` 即可。

```cpp
#include <iostream>
#include <memory>
#include <vector>

#include "ppocr_ncnn.h"

bool read_lines(const OcrModel* det, const OcrModel* rec, const OcrImage* page) {
    std::unique_ptr<const DetResultList, decltype(&free_det_results)> boxes(det_predict(det, page), free_det_results);
    if(!boxes) return false;
    std::vector<RectCorners> rects;
    for(uint32_t i = 0; i < boxes->count; ++i) rects.push_back(boxes->items[i].corners);
    std::unique_ptr<const OcrImageList, decltype(&free_images)> crops(
        crop_rects(rects.data(), static_cast<uint32_t>(rects.size()), page), free_images);
    if(!crops) return false;
    for(uint32_t i = 0; i < crops->count; ++i) {
        std::unique_ptr<const TokenList, decltype(&free_tokens)> line(rec_predict(rec, &crops->items[i]), free_tokens);
        if(!line) return false;
        for(uint32_t j = 0; j < line->count; ++j) std::cout << line->items[j].character;
        std::cout << std::endl;
    }
    return true;
}
```

# OCR Benchmark 报告

对比加载 `ppocr_ncnn.dll` 和 `import torch` 的耗时。

## 加载与导入耗时

| 项目     | PyTorch             | NCNN                |
| -------- | ------------------- | ------------------- |
| 初始化   | 3857.353 ms (1.00×) | 3.107 ms (1241.38×) |
| 加载模型 | 2920.966 ms (1.00×) | 77.283 ms (37.80×)  |

## 各图片耗时

| 图片      | PyTorch768          | NCNN768             | PyTorch4000         | NCNN4000            |
| --------- | ------------------- | ------------------- | ------------------- | ------------------- |
| ocr_0.png | 2455.805 ms (1.00×) | 1573.782 ms (1.56×) | 8060.192 ms (1.00×) | 7498.143 ms (1.07×) |
| ocr_1.jpg | 1565.000 ms (1.00×) | 1241.859 ms (1.26×) | 3827.432 ms (1.00×) | 3703.196 ms (1.03×) |
| ocr_2.jpg | 2771.335 ms (1.00×) | 1523.342 ms (1.82×) | 5887.902 ms (1.00×) | 5025.891 ms (1.17×) |
| ocr_3.jpg | 1311.075 ms (1.00×) | 1211.812 ms (1.08×) | 7018.214 ms (1.00×) | 8291.776 ms (0.85×) |

# 编译

使用 CMake 3.21+、Ninja 和已初始化的 vcpkg，设置 `VCPKG_ROOT` 指向 vcpkg 根目录。

- Windows 使用 MinGW-w64 GCC 和 libgomp（MSYS2 UCRT64）。
- Linux 使用 GCC。`linux-arm64` 也支持在 x86-64 Linux 上用 `aarch64-linux-gnu-g++` 交叉编译。运行时需要兼容的 glibc、libstdc++ 和 libgomp。
- macOS 使用 Apple Clang 和 Homebrew 的 `libomp`。配置前执行 `export CMAKE_PREFIX_PATH="$(brew --prefix libomp)"`。

在仓库根目录执行以下命令，将 `windows-x86_64` 换成[平台表](#准备动态库和模型)里的 preset。最后一步可选，用于将动态库、头文件和许可证放入 `package/`。

```sh
cmake --preset windows-x86_64
cmake --build --preset windows-x86_64
cmake --install build/windows-x86_64 --prefix package --strip
```

如需把构建目录放在 WSL 的 Linux 文件系统，可将 [CMakeUserPresets.json.example](CMakeUserPresets.json.example) 复制为 `CMakeUserPresets.json`，再使用 `linux-arm64-local`。`VCPKG_MAX_CONCURRENCY` 和 `CMAKE_BUILD_PARALLEL_LEVEL` 分别控制依赖和项目的编译并行度。

## 集成测试

默认只构建 `ppocr_ncnn` 动态库。打开 `BUILD_TESTING` 后，vcpkg 会额外安装供测试读取 PNG 的 `libpng`。测试程序不会进入发布包。

```sh
cmake --preset windows-x86_64 -DBUILD_TESTING=ON
cmake --build --preset windows-x86_64
ctest --test-dir build/windows-x86_64 --verbose
```

CTest 从仓库根目录读取 [tests/ocr.png](tests/ocr.png) 和 `ocr_usage/models/` 下的 `PP-OCRv6_medium_det`、`PP-OCRv6_medium_rec`。可在 `ctest` 命令后加 `-R read_page` 或 `-R read_lines` 单独运行一个用例。

- `read_page` 调用 `ocr_predict`，校验分数、字符位置和识别文字。样图包含手写字，要求至少识别出「电力」「人工智能」「开发者」中的一项。
- `read_lines` 对同一张图依次调用 `det_predict`、`crop_rects`、`rec_predict`，与整图结果逐行比较四角坐标、检测分数、字符、位置和识别分数。

## 发布

在 Windows 上执行 `release.cmd vX.Y.Z`，将 `vX.Y.Z` 替换为尚未使用的版本标签。脚本会为当前提交创建带注释的标签并推送到 `origin`，触发四个平台的构建和草稿发布。
