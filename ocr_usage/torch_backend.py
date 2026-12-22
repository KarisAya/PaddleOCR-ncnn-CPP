from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoModelForTextRecognition

ROOT = Path(__file__).resolve().parent


class Detector:
    def __init__(self, confidence=0.45):
        self.confidence = confidence
        torch.set_num_threads(min(8, torch.get_num_threads()))
        model = ROOT / "models" / "PP-OCRv6_medium_det_safetensors"
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(model, local_files_only=True).eval()

    def detect(self, image):
        import torch

        with torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt")
            prediction = self.model(pixel_values=inputs.pixel_values)
            # 使用模型随附 inference.yml 中的 DB 后处理参数。
            result = self.processor.post_process_object_detection(
                prediction,
                target_sizes=inputs.target_sizes,
                threshold=0.2,
                box_threshold=self.confidence,
                unclip_ratio=1.4,
                max_candidates=3000,
            )[0]
        return [
            {"points": points, "score": round(score, 6)}
            for points, score in zip(result["boxes"].tolist(), result["scores"].tolist(), strict=True)
        ]


class Recognizer:
    def __init__(self):
        torch.set_num_threads(min(8, torch.get_num_threads()))
        model = ROOT / "models" / "PP-OCRv6_medium_rec_safetensors"
        self.processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
        self.model = AutoModelForTextRecognition.from_pretrained(model, local_files_only=True).eval()

    def read(self, crops):
        import torch

        with torch.inference_mode():
            for i in range(0, len(crops), 4):
                inputs = self.processor(images=crops[i : i + 4], return_tensors="pt")
                result = self.model(pixel_values=inputs.pixel_values)
                for row in self.processor.post_process_text_recognition(result):
                    # Keep the reference processor's decoding and timing intact.
                    yield {
                        "text": row["text"],
                        "score": round(row["score"], 6) if row["text"] else 0.0,
                        "tokens": None,
                    }
