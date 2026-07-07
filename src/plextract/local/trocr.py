"""
Local TrOCR wrapper for OCR on axis labels.
"""

from PIL import Image, ImageOps, ImageFilter
import re
import numpy as np
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ..utils import logger


class OCRModel:
    def __init__(self):
        """Initialize TrOCR model."""
        logger.info("Loading TrOCR model...")
        
        self.processor = TrOCRProcessor.from_pretrained(
            "microsoft/trocr-base-handwritten"
        )
        self.model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-handwritten"
        )
        try:
            from rapidocr_onnxruntime import RapidOCR

            self.printed_ocr = RapidOCR()
        except Exception as e:
            logger.warning(f"RapidOCR unavailable, falling back to TrOCR for titles: {e}")
            self.printed_ocr = None

        try:
            import torch
            from PIL import Image as PILImage

            if not hasattr(PILImage, "ANTIALIAS"):
                PILImage.ANTIALIAS = PILImage.Resampling.LANCZOS

            import easyocr

            self.easyocr_reader = easyocr.Reader(
                ["en"], gpu=torch.cuda.is_available()
            )
        except Exception as e:
            logger.warning(f"EasyOCR unavailable, falling back to RapidOCR/TrOCR: {e}")
            self.easyocr_reader = None
        
        logger.info("Successfully loaded TrOCR!")

    def _ocr_image(self, image: Image.Image) -> str:
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values, max_new_tokens=32)

        return self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

    def _preprocess_text_image(self, image: Image.Image, target_height: int = 64) -> Image.Image:
        image = image.convert("RGB")
        scale = max(1, min(8, round(target_height / max(1, image.height))))
        image = ImageOps.expand(image, border=4, fill="white")
        image = image.resize(
            (image.width * scale, image.height * scale),
            Image.Resampling.LANCZOS,
        )
        return image.filter(ImageFilter.SHARPEN)

    def _clean_ocr_text(self, text: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip()
        cleaned = re.sub(r"(?<=[A-Za-z0-9])[_|]+$", "", cleaned)
        cleaned = re.sub(r"^[_|]+(?=[A-Za-z0-9])", "", cleaned)
        return cleaned.strip()

    def _score_axis_title_text(self, text: str) -> tuple[int, int, int, int]:
        cleaned = text.strip()
        letters = len(re.findall(r"[A-Za-z]", cleaned))
        digits = len(re.findall(r"\d", cleaned))
        bad_short = int(cleaned.lower() in {"", "0 0", "0 2", "2 2", "2", "g.", "og", "us.", "."})
        repeated_parts = int(len(set(cleaned.split())) == 1 and len(cleaned.split()) > 1)
        return (bad_short * -10, letters * 3 - digits, len(cleaned), repeated_parts * -2)

    def _ocr_printed_image(self, image: Image.Image) -> tuple[str, float]:
        if self.printed_ocr is None:
            return "", 0.0

        result, _ = self.printed_ocr(np.array(image.convert("RGB")))
        if not result:
            return "", 0.0

        text = self._join_rapidocr_result(result)
        confidence = sum(item[2] for item in result) / len(result)
        return text, confidence

    def _ocr_easy_image(
        self, image: Image.Image, rotation_info: list[int] | None = None
    ) -> tuple[str, float]:
        if self.easyocr_reader is None:
            return "", 0.0

        kwargs = {}
        if rotation_info:
            kwargs["rotation_info"] = rotation_info

        result = self.easyocr_reader.readtext(
            np.array(image.convert("RGB")),
            detail=1,
            paragraph=False,
            **kwargs,
        )
        if not result:
            return "", 0.0

        parts = []
        for box, text, confidence in result:
            text = str(text).strip()
            if not text:
                continue
            xs = [point[0] for point in box]
            ys = [point[1] for point in box]
            parts.append(
                {
                    "text": text,
                    "confidence": float(confidence),
                    "x1": min(xs),
                    "x2": max(xs),
                    "y1": min(ys),
                    "y2": max(ys),
                }
            )
        if not parts:
            return "", 0.0

        parts = sorted(parts, key=lambda item: (item["y1"], item["x1"]))
        median_height = float(np.median([part["y2"] - part["y1"] for part in parts]))
        lines = []
        for part in parts:
            for line in lines:
                if abs(part["y1"] - line["y1"]) <= max(4.0, median_height * 0.65):
                    line["parts"].append(part)
                    line["y1"] = min(line["y1"], part["y1"])
                    break
            else:
                lines.append({"y1": part["y1"], "parts": [part]})

        text_lines = []
        confidences = []
        for line in sorted(lines, key=lambda item: item["y1"]):
            ordered_parts = sorted(line["parts"], key=lambda item: item["x1"])
            output = ""
            previous = None
            line_height = float(
                np.median([part["y2"] - part["y1"] for part in ordered_parts])
            )
            for part in ordered_parts:
                if previous is not None:
                    gap = part["x1"] - previous["x2"]
                    if gap > line_height * 0.35:
                        output += " "
                output += part["text"]
                confidences.append(part["confidence"])
                previous = part
            if output.strip():
                text_lines.append(output.strip())

        text = self._clean_ocr_text(" ".join(text_lines))
        confidence = sum(confidences) / max(1, len(confidences))
        return text, confidence

    def _join_rapidocr_result(self, result) -> str:
        if not result:
            return ""

        parts = []
        for box, text, confidence in result:
            xs = [point[0] for point in box]
            ys = [point[1] for point in box]
            parts.append(
                {
                    "text": str(text).strip(),
                    "confidence": confidence,
                    "x1": min(xs),
                    "x2": max(xs),
                    "y1": min(ys),
                    "y2": max(ys),
                }
            )

        filtered = []
        for part in sorted(parts, key=lambda item: item["confidence"], reverse=True):
            width = max(1, part["x2"] - part["x1"])
            height = max(1, part["y2"] - part["y1"])
            area = width * height
            keep = True
            for existing in filtered:
                ix1 = max(part["x1"], existing["x1"])
                iy1 = max(part["y1"], existing["y1"])
                ix2 = min(part["x2"], existing["x2"])
                iy2 = min(part["y2"], existing["y2"])
                overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if overlap / area > 0.65 and (
                    part["text"] in existing["text"]
                    or len(part["text"]) <= len(existing["text"])
                ):
                    keep = False
                    break
            if keep:
                filtered.append(part)

        filtered = sorted(filtered, key=lambda item: item["x1"])
        avg_height = sum(item["y2"] - item["y1"] for item in filtered) / max(1, len(filtered))

        output = ""
        previous = None
        for part in filtered:
            if previous is not None:
                gap = part["x1"] - previous["x2"]
                if gap > avg_height * 0.45:
                    output += " "
            output += part["text"]
            previous = part

        return self._clean_ocr_text(output)

    def _score_legend_text(self, text: str, confidence: float = 0.0) -> tuple[float, int, int]:
        cleaned = text.strip()
        ascii_chars = sum(1 for char in cleaned if ord(char) < 128)
        ascii_ratio = ascii_chars / max(1, len(cleaned))
        alnum = len(re.findall(r"[A-Za-z0-9]", cleaned))
        weird = len(re.findall(r"[^A-Za-z0-9 ._+/()\\-]", cleaned))
        duplicate_numeric_tail = int(
            cleaned.isdigit() and len(cleaned) >= 5 and cleaned[-1] == cleaned[-2]
        )
        return (
            ascii_ratio * 10 + confidence * 5 - weird * 4 - duplicate_numeric_tail * 4,
            alnum,
            len(cleaned),
        )

    def _ocr_legend_label(self, image: Image.Image) -> str:
        variants = [
            image.convert("RGB"),
            self._preprocess_text_image(image, target_height=48),
            self._preprocess_text_image(image, target_height=96),
        ]
        candidates = []
        easy_candidates = []

        for variant in variants:
            easy_text, easy_confidence = self._ocr_easy_image(variant)
            if easy_text:
                easy_candidates.append((easy_text, easy_confidence))
                candidates.append(
                    (
                        easy_text,
                        self._score_legend_text(easy_text, easy_confidence + 0.35),
                    )
                )

        if easy_candidates:
            best_easy = max(
                easy_candidates,
                key=lambda item: (
                    len(re.findall(r"[A-Za-z0-9]", item[0])),
                    item[1],
                    len(item[0]),
                ),
            )
            if best_easy[1] >= 0.45:
                return best_easy[0]

        for variant in variants:
            printed_text, printed_confidence = self._ocr_printed_image(variant)
            if printed_text:
                candidates.append(
                    (
                        printed_text,
                        self._score_legend_text(printed_text, printed_confidence),
                    )
                )

            trocr_text = self._ocr_image(variant)
            if trocr_text:
                candidates.append((trocr_text, self._score_legend_text(trocr_text, 0.5)))

        if not candidates:
            return ""

        return max(candidates, key=lambda item: item[1])[0]

    def _ocr_axis_title(self, image: Image.Image) -> str:
        variants = [
            image,
            image.rotate(90, expand=True),
            image.rotate(-90, expand=True),
            image.rotate(180, expand=True),
        ]
        candidates = []
        easy_candidates = []
        for variant in variants:
            easy_text, easy_confidence = self._ocr_easy_image(variant)
            if easy_text:
                easy_score = self._score_axis_title_text(easy_text)
                easy_candidates.append((easy_text, easy_confidence, easy_score))
                candidates.append(
                    (
                        easy_text,
                        (
                            int(easy_confidence >= 0.5),
                            *easy_score,
                            int(easy_confidence * 120),
                        ),
                    )
                )

        if easy_candidates:
            best_easy = max(
                easy_candidates,
                key=lambda item: (
                    len(re.findall(r"[A-Za-z0-9]", item[0])),
                    item[1],
                    len(item[0]),
                ),
            )
            if best_easy[1] >= 0.35:
                return best_easy[0]

        for variant in variants:

            printed_text, printed_confidence = self._ocr_printed_image(variant)
            if printed_text:
                printed_score = self._score_axis_title_text(printed_text)
                candidates.append(
                    (
                        printed_text,
                        (
                            int(printed_confidence >= 0.75),
                            *printed_score,
                            int(printed_confidence * 100),
                        ),
                    )
                )

            trocr_text = self._ocr_image(variant)
            candidates.append((trocr_text, (0, *self._score_axis_title_text(trocr_text), 0)))

        return max(candidates, key=lambda item: item[1])[0]

    def inference(self, path: str) -> tuple[str, str]:
        """
        Run OCR on a single image.
        
        Args:
            path: Path to the image file
            
        Returns:
            Tuple of (path, extracted_text)
        """
        image = Image.open(path)

        normalized_path = path.replace("\\", "/")
        if "legend_label" in normalized_path:
            generated_text = self._ocr_legend_label(image)
        elif any(kind in normalized_path for kind in ("y_title", "x_title", "chart_title")):
            generated_text = self._ocr_axis_title(image)
        else:
            generated_text = self._ocr_image(image)

        return path, generated_text

    def inference_batch(self, paths: list[str]) -> list[tuple[str, str]]:
        """
        Run OCR on multiple images.
        
        Args:
            paths: List of paths to image files
            
        Returns:
            List of tuples (path, extracted_text)
        """
        results = []
        for path in paths:
            try:
                result = self.inference(path)
                results.append(result)
            except Exception as e:
                logger.error(f"OCR failed for {path}: {e}")
                results.append((path, ""))
        return results
