import json
from collections.abc import Iterable
from pathlib import Path


BASELINE = "Torch"
BACKEND_NAMES = {BASELINE: "PyTorch"}
METRICS = {"det": "检测", "full": "端到端", "fixed": "固定裁剪识别"}


def _timing_cell(seconds: float | None, baseline: float | None) -> str:
    if seconds is None:
        return "—"
    speed = f"{baseline / seconds:.2f}×" if baseline is not None and seconds > 0 else "—"
    return f"{seconds * 1000:.2f} ms ({speed})"


def write_benchmark_report(
    outputs: Iterable[Path], destination: Path, *, startup_output: Path | None = None
) -> None:
    """Convert Benchmark Output JSON files to a Markdown timing comparison."""
    results = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in outputs
    }
    backends = sorted(results, key=lambda backend: backend != BASELINE)
    backend_names = [BACKEND_NAMES.get(backend, backend) for backend in backends]
    report = [
        "# OCR Benchmark 报告",
        "",
        "各单元格显示耗时和速度倍率。PyTorch 为 1.00×，倍率为 PyTorch 耗时除以对应后端耗时。",
    ]

    if startup_output is not None:
        startup = json.loads(startup_output.read_text(encoding="utf-8"))
        startup_cells = [_timing_cell(startup.get(backend), startup.get(BASELINE)) for backend in backends]
        report.extend([
            "",
            "## 加载与导入耗时",
            "",
            "NCNN768 与 NCNN4000 共用一次 `ppocr_ncnn.dll` 加载。PyTorch 记录 `import torch` 的耗时。模型初始化和预热另行执行。",
            "",
            "| 项目 | " + " | ".join(backend_names) + " |",
            "| --- |" + " ---: |" * len(backends),
            "| DLL 加载 / PyTorch 导入 | " + " | ".join(startup_cells) + " |",
        ])

    report.extend([
        "",
        "## 各图片耗时",
        "",
        "端到端耗时包含检测、裁剪和识别。固定裁剪识别使用 NCNN768 检测框生成的同一批裁剪图。",
        "",
        "| 图片 | 项目 | " + " | ".join(backend_names) + " |",
        "| --- | --- |" + " ---: |" * len(backends),
    ])
    images = sorted({name for rows in results.values() for name in rows})
    for name in images:
        image_label = name.replace("|", r"\|")
        baseline = results.get(BASELINE, {}).get(name, {})
        for key, metric in METRICS.items():
            cells = [
                _timing_cell(results[backend].get(name, {}).get(key), baseline.get(key))
                for backend in backends
            ]
            report.append(f"| {image_label} | {metric} | " + " | ".join(cells) + " |")

    destination.write_text("\n".join(report) + "\n", encoding="utf-8")
