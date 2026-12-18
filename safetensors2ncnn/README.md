# PP-OCRv6 safetensors 转 ncnn

在仓库根目录用 PowerShell 执行以下命令。uv 会按 `uv.lock` 同步本目录的 Python 3.12 环境。

```powershell
cd safetensors2ncnn
uv run --locked python main.py
```

脚本扫描 `../models/safetensors/*/*.safetensors`，通过同目录的 `config.json` 加载本地 Transformers 模型。每个子目录对应一个模型，权重使用标准的 `model.safetensors` 或分片索引命名。

| config.json 中的 model_type | 输入 NCHW | ncnn 输出 |
| --- | --- | --- |
| `pp_ocrv6_medium_det` | 1×3×H×W，高宽为 32 的倍数 | 1×H×W 概率图 |
| `pp_ocrv6_small_rec` | 1×3×48×W | 时间步×类别数的概率矩阵 |

当前 `PP-OCRv6_medium_rec_safetensors` 使用第二种配置。扩展其他架构需要提供相应的网络定义和输入尺寸。

按 [ncnn 官方指南](https://github.com/Tencent/ncnn/wiki/use-ncnn-with-pytorch-or-onnx) 采用 TorchScript 跟踪和 pnnx 命令行转换。保留 PyTorch 2.10.0 以使用 `torch.jit.trace`。识别模型导出时先拆分 Q/K/V，避免五维转置，并省略 FP32 下多余的类型转换。

每个模型用两组随机输入对比原始 PyTorch 和 ncnn CPU 输出，容差为 `atol=1e-4, rtol=1e-3`。通过后写入 `../models/ncnn/<原目录名>/model.param` 和 `model.bin`，覆盖同名文件。某个模型失败时继续处理其余目录，最后返回非零退出码。

输入、输出节点分别为 `input` 和 `output`。要复现校验精度，在加载 ncnn 模型前将 `use_fp16_storage`、`use_fp16_packed` 和 `use_fp16_arithmetic` 设为 `false`。图像预处理和 CTC 解码在模型外完成，识别字符表取自原目录 `preprocessor_config.json` 的 `character_list`。
