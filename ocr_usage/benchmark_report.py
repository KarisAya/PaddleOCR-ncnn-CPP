from pathlib import Path

ROOT = Path(__file__).parent
FORMATS = [".png", ".jpg", ".jpeg", ".webp", ".avif"]


if __name__ == "__main__":
    md = ["# OCR Benchmark 报告\n"]
    md.append("对比加载 `ppocr_ncnn.dll` 和 `import torch` 的耗时。\n")

    from backend import image_to_ocr_image
    from time import perf_counter as clock

    ncnn_init_start = clock()
    from ncnn_backend import benchmark as ncnn_benchmark

    ncnn_init_end = clock()

    torch_init_start = clock()
    from torch_backend import benchmark as torch_benchmark, ocr_image_to_ndarray

    torch_init_end = clock()

    ncnn_init_t = (ncnn_init_end - ncnn_init_start) * 1000
    torch_init_t = (torch_init_end - torch_init_start) * 1000
    md.append("## 加载与导入耗时\n")
    md.append(f"| 项目 | PyTorch | NCNN |")
    md.append(f"| --- | --- | --- |")
    md.append(f"| 初始化 | {torch_init_t:.3f} ms (1.00×) | {ncnn_init_t:.3f} ms ({ torch_init_t / ncnn_init_t:.2f}×) |")

    image_paths = [p for p in (ROOT / "OCR测试图片").iterdir() if p.suffix in FORMATS]
    ncnn_images = [image_to_ocr_image(p) for p in image_paths]
    torch_images = [ocr_image_to_ndarray(img) for img in ncnn_images]

    ncnn768_benchmark_result = ncnn_benchmark(ncnn_images, 768)
    torch768_benchmark_result = torch_benchmark(torch_images, 768)
    ncnn4000_benchmark_result = ncnn_benchmark(ncnn_images, 4000)
    torch4000_benchmark_result = torch_benchmark(torch_images, 4000)
    ncnn_lm_t = ncnn768_benchmark_result["load_model"] * 1000
    torch_lm_t = torch768_benchmark_result["load_model"] * 1000

    md.append(f"| 加载模型 |  {torch_lm_t:.3f} ms (1.00×) | {ncnn_lm_t:.3f} ms ({ torch_lm_t / ncnn_lm_t:.2f}×) |")
    md.append("\n")
    md.append("## 各图片耗时\n")
    md.append(f"| 图片 | PyTorch768 | NCNN768 | PyTorch4000 | NCNN4000 |")
    md.append(f"| --- | --- | --- | --- | --- |")
    for i, path in enumerate(image_paths):
        ncnn768_t = ncnn768_benchmark_result["read_pages"][i] * 1000
        torch768_t = torch768_benchmark_result["read_pages"][i] * 1000
        ncnn4000_t = ncnn4000_benchmark_result["read_pages"][i] * 1000
        torch4000_t = torch4000_benchmark_result["read_pages"][i] * 1000
        md.append(
            f"| {path.name} | {torch768_t:.3f} ms (1.00×) | {ncnn768_t:.3f} ms ({ torch768_t / ncnn768_t:.2f}×) | {torch4000_t:.3f} ms (1.00×) | {ncnn4000_t:.3f} ms ({ torch4000_t / ncnn4000_t:.2f}×) |"
        )
    md.append("\n")

    md = "\n".join(md)
    with open(ROOT / "benchmark_report.md", "w", encoding="utf8") as f:
        f.write(md)
