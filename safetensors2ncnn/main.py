"""Convert local PP-OCR checkpoints to verified FP32 ncnn models."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import ncnn
import numpy as np
import pnnx
import torch
from transformers import PPOCRV6MediumDetForObjectDetection, PPOCRV6SmallRecForTextRecognition

from typing import cast

MODELS = Path(__file__).resolve().parents[1] / "models"
# Two shapes let pnnx infer dynamic spatial dimensions.
SUPPORTED = {
    "pp_ocrv6_medium_det": (PPOCRV6MediumDetForObjectDetection, (320, 320), (256, 384)),
    "pp_ocrv6_small_rec": (PPOCRV6SmallRecForTextRecognition, (48, 320), (48, 192)),
}


class OCR(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image).last_hidden_state


class RecognitionExport(OCR):
    def forward(self, image):
        # In FP32 the original softmax dtype conversion is redundant.
        features = self.model.model(image).last_hidden_state
        encoded = self.model.head.encoder(features).last_hidden_state
        return self.model.head.head(encoded).softmax(dim=2)


class ExportAttention(torch.nn.Module):
    """Split Q/K/V before reshaping to avoid a rank-five permutation in ncnn."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states, **kwargs):
        layer = self.layer
        q, k, v = (x.reshape(1, -1, layer.num_heads, layer.head_dim).transpose(1, 2) for x in layer.qkv(hidden_states).chunk(3, dim=-1))
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return layer.projection(output.transpose(1, 2).reshape(1, -1, layer.embed_dim)), None


def verify(folder, references, images):
    with ncnn.Net() as net:
        net.opt.num_threads = 4
        net.opt.use_fp16_arithmetic = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_packed = False
        if net.load_param(str(folder / "model.param")) or net.load_model(str(folder / "model.bin")):
            raise RuntimeError("ncnn failed to load model")
        for image, expected in zip(images, references):
            with net.create_extractor() as ex:
                if ex.input("input", ncnn.Mat(image[0].numpy()).clone()):
                    raise RuntimeError("ncnn input failed")
                status, result = ex.extract("output")
                if status:
                    raise RuntimeError(f"ncnn inference failed ({status})")
                actual = np.asarray(result)
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3, equal_nan=False)
                print(f"{tuple(image.shape)} -> {actual.shape}, max error {np.max(abs(actual-expected)):.3g}")


def export_keys(source, destination, num_classes):
    config = json.loads((source / "preprocessor_config.json").read_text(encoding="utf-8"))
    keys = config["character_list"]
    if not isinstance(keys, list) or len(keys) != num_classes:
        raise ValueError(f"Expected character_list with {num_classes} entries")
    if keys[0] != "blank":
        raise ValueError("Expected CTC blank at index 0")
    if any(not isinstance(key, str) or "\n" in key or "\r" in key for key in keys):
        raise ValueError("Each character_list entry must be a single-line string")
    # crnn_net.cpp indexes lines directly, including the blank and space entries.
    destination.write_text("\n".join(keys) + "\n", encoding="utf-8", newline="\n")


@torch.no_grad()
def convert(source):
    kind = json.loads((source / "config.json").read_text(encoding="utf-8"))["model_type"]
    if kind not in SUPPORTED:
        raise ValueError(f"Unsupported model_type: {kind}")
    cls, first, second = SUPPORTED[kind]
    network, info = cls.from_pretrained(
        source, local_files_only=True, use_safetensors=True, output_loading_info=True, attn_implementation="eager"
    )
    if any(info.values()):
        raise ValueError(f"Checkpoint mismatch: {info}")
    model = OCR(network).eval()
    images = [torch.randn(1, 3, h, w) for h, w in (first, second)]
    references = [model(image)[0].numpy() for image in images]
    if kind == "pp_ocrv6_small_rec":
        from transformers.models.pp_ocrv6_small_rec.modeling_pp_ocrv6_small_rec import PPOCRV6SmallRecAttention

        model = RecognitionExport(network).eval()
        for name, layer in list(model.named_modules()):
            if isinstance(layer, PPOCRV6SmallRecAttention):
                model.set_submodule(name, ExportAttention(layer).eval())
    target = MODELS / "ncnn" / cast(str, source.name).replace("safetensors", "ncnn")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)
        files = ["model.param", "model.bin"]
        if kind == "pp_ocrv6_small_rec":
            keys_name = "ppocr_keys.txt"
            export_keys(source, folder / keys_name, references[0].shape[-1])
            files.append(keys_name)
        torch.jit.trace(model, images[0]).save((folder / "model.pt").as_posix())
        command = [
            pnnx.EXEC_PATH,
            "model.pt",
            "fp16=0",
            "ncnnparam=model.param",
            "ncnnbin=model.bin",
            f"inputshape=[1,3,{first[0]},{first[1]}]",
            f"inputshape2=[1,3,{second[0]},{second[1]}]",
        ]
        run = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            run.check_returncode()
            # Match the blob names used by db_net.cpp and crnn_net.cpp.
            param = folder / "model.param"
            graph = re.sub(r"\bin0\b", "input", param.read_text(encoding="utf-8"))
            param.write_text(re.sub(r"\bout0\b", "output", graph), encoding="utf-8")
            verify(folder, references, images)
        except Exception:
            print(run.stdout.decode(errors="replace"), file=sys.stderr)
            raise
        target.mkdir(exist_ok=True)
        for name in files:
            # Create the file in the destination so it inherits the directory ACL on Windows.
            staged = target / f".{folder.name}.{name}"
            try:
                shutil.copyfile(folder / name, staged)
                staged.replace(target / name)
            finally:
                staged.unlink(missing_ok=True)
    print(f"Saved {target}")


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    sources = sorted({path.parent for path in (MODELS / "safetensors").glob("*/*.safetensors")})
    if not sources:
        sys.exit("No models found in models/safetensors")
    failed = []
    for source in sources:
        print(f"Converting {source.name}", flush=True)
        try:
            convert(source)
        except Exception as error:
            failed.append(source.name)
            print(f"{source.name}: {error}", file=sys.stderr)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
