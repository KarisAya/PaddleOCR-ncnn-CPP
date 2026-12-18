如果你需要使用预编译版本则可以让 ai 帮你修改 CMakeLists.txt 再执行编译

# 构建 NCNN

从 [NCNN Release 20261020](https://github.com/Tencent/ncnn/releases#release-20261020) 下载源码，放入本项目的 `deps` 目录。

使用 GCC 编译

```bash
./build-ncnn.cmd
```

NCNN 需要安装

```bash
cmake --install deps/ncnn-20261020-gcc
```

# 构建 OpenCV

从 [OpenCV Release 5.1.0](https://github.com/opencv/opencv/releases/tag/5.1.0) 下载源码，放入本项目的 `deps` 目录。

使用 GCC 编译

```bash
./build-opencv.cmd
```

# 构建本项目

使用 CMake 构建本项目。
