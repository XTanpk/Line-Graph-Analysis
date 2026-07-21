"""Local PP-OCRv6 wrapper for chart text recognition."""

import json
import os
import re
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ..utils import logger


PADDLE_OCR_MODEL = "PP-OCRv6_medium_rec"
SCIENTIFIC_SYMBOLS = set("%°℃±µμΩαβγδεζηθικλνξοπρστυφχψω²³⁰⁻⁺×·/_().,[]{}:+−=")


def _select_ocr_device(configured_device: str, cuda_available: bool) -> str:
    if configured_device:
        return configured_device
    return "gpu:0" if cuda_available else "cpu"


class OCRModel:
    def __init__(self, predictor: Any | None = None):
        """Load PP-OCRv6 medium, or use an injected predictor in tests."""
        self.model_name = os.getenv("PLEXTRACT_OCR_MODEL", PADDLE_OCR_MODEL)
        if predictor is not None:
            self.predictor = predictor
            return

        logger.info(f"Loading PaddleOCR model {self.model_name}...")
        import paddle
        from paddleocr import TextRecognition

        kwargs: dict[str, Any] = {"model_name": self.model_name}
        device = _select_ocr_device(
            os.getenv("PLEXTRACT_OCR_DEVICE", "").strip(),
            cuda_available=paddle.device.is_compiled_with_cuda(),
        )
        engine = os.getenv("PLEXTRACT_OCR_ENGINE", "").strip()
        kwargs["device"] = device
        if engine:
            kwargs["engine"] = engine

        self.predictor = TextRecognition(**kwargs)
        logger.info(f"Successfully loaded PaddleOCR model {self.model_name}")

    def _preprocess_text_image(
        self, image: Image.Image, target_height: int = 64
    ) -> Image.Image:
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

    @staticmethod
    def _result_payload(result: Any) -> dict[str, Any]:
        data = getattr(result, "json", result)
        if callable(data):
            data = data()
        if isinstance(data, str):
            data = json.loads(data)
        if hasattr(data, "to_dict"):
            data = data.to_dict()
        if not isinstance(data, dict):
            try:
                data = dict(data)
            except (TypeError, ValueError):
                return {}
        payload = data.get("res", data)
        return payload if isinstance(payload, dict) else {}

    def _ocr_paddle_image(self, image: Image.Image) -> tuple[str, float]:
        rgb = np.asarray(image.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        results = self.predictor.predict(input=bgr, batch_size=1)
        result = next(iter(results), None)
        if result is None:
            return "", 0.0

        payload = self._result_payload(result)
        text = self._clean_ocr_text(str(payload.get("rec_text", "")))
        try:
            confidence = float(payload.get("rec_score", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        return text, confidence

    def _candidate_variants(
        self, image: Image.Image, target_heights: tuple[int, ...] = (64, 96)
    ) -> list[Image.Image]:
        return [image.convert("RGB")] + [
            self._preprocess_text_image(image, target_height=height)
            for height in target_heights
        ]

    def _read_candidates(
        self, variants: list[Image.Image]
    ) -> list[tuple[str, float]]:
        candidates: list[tuple[str, float]] = []
        seen: set[str] = set()
        for variant in variants:
            text, confidence = self._ocr_paddle_image(variant)
            if text and text not in seen:
                candidates.append((text, confidence))
                seen.add(text)
        return candidates

    def _unsupported_character_count(self, text: str) -> int:
        return sum(
            1
            for char in text
            if not (
                char.isalnum()
                or char.isspace()
                or "\u4e00" <= char <= "\u9fff"
                or "\u0370" <= char <= "\u03ff"
                or char in SCIENTIFIC_SYMBOLS
            )
        )

    def _score_axis_title_text(self, text: str) -> tuple[int, int, int, int]:
        cleaned = text.strip()
        letters = len(re.findall(r"[A-Za-z]", cleaned))
        cjk = len(re.findall(r"[\u4e00-\u9fff]", cleaned))
        greek = len(re.findall(r"[\u0370-\u03ff]", cleaned))
        digits = len(re.findall(r"\d", cleaned))
        symbols = sum(char in SCIENTIFIC_SYMBOLS for char in cleaned)
        unsupported = self._unsupported_character_count(cleaned)
        bad_short = int(
            cleaned.lower()
            in {"", "0 0", "0 2", "2 2", "2", "g.", "og", "us.", "."}
        )
        repeated_parts = int(
            len(set(cleaned.split())) == 1 and len(cleaned.split()) > 1
        )
        return (
            bad_short * -10,
            letters * 3
            + cjk * 5
            + greek * 3
            + min(digits, 4)
            + min(symbols, 3)
            - unsupported * 3,
            len(cleaned),
            repeated_parts * -2,
        )

    def _score_legend_text(
        self, text: str, confidence: float = 0.0
    ) -> tuple[float, int, int]:
        cleaned = text.strip()
        meaningful = len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff\u0370-\u03ff]", cleaned))
        unsupported = self._unsupported_character_count(cleaned)
        duplicate_numeric_tail = int(
            cleaned.isdigit() and len(cleaned) >= 5 and cleaned[-1] == cleaned[-2]
        )
        return (
            confidence * 10
            + meaningful
            + min(sum(char in SCIENTIFIC_SYMBOLS for char in cleaned), 3)
            - unsupported * 4
            - duplicate_numeric_tail * 4,
            meaningful,
            len(cleaned),
        )

    def _normalize_axis_title_text(self, text: str) -> str:
        compact = text.strip().replace(" ", "")
        if re.fullmatch(r"\d{6,8}", compact):
            return f"{compact[:-4]} {compact[-4:]}"

        def normalize_token(match: re.Match) -> str:
            token = match.group(0)
            if token.upper() == token or token.lower() == token:
                return token
            return token.lower()

        return re.sub(r"[A-Za-z]+", normalize_token, text).strip()

    def _ocr_image(self, image: Image.Image) -> str:
        candidates = self._read_candidates(self._candidate_variants(image))
        if not candidates:
            return ""
        return max(candidates, key=lambda item: (item[1], len(item[0])))[0]

    def _ocr_legend_label(self, image: Image.Image) -> str:
        candidates = self._read_candidates(
            self._candidate_variants(image, target_heights=(48, 96))
        )
        if not candidates:
            return ""
        return max(
            candidates,
            key=lambda item: self._score_legend_text(item[0], item[1]),
        )[0]

    def _ocr_tick_label(self, image: Image.Image) -> str:
        candidates = self._read_candidates(self._candidate_variants(image))
        if not candidates:
            return ""

        def score(candidate: tuple[str, float]) -> tuple[int, float, int, int]:
            text, confidence = candidate
            numeric = int(bool(re.search(r"\d", text)))
            valid_symbols = sum(char in "%°℃.,−-+" for char in text)
            return numeric, confidence, valid_symbols, len(text)

        return max(candidates, key=score)[0]

    def _ocr_axis_title(self, image: Image.Image, allow_rotations: bool = True) -> str:
        orientations = [image]
        if allow_rotations and image.height > image.width * 1.4:
            orientations = [image.rotate(-90, expand=True), image.rotate(90, expand=True)]

        variants: list[Image.Image] = []
        for oriented in orientations:
            variants.extend(
                self._candidate_variants(oriented, target_heights=(64, 96))
            )
        candidates = self._read_candidates(variants)
        if not candidates:
            return ""

        text = max(
            candidates,
            key=lambda item: (
                int(item[1] >= 0.5),
                *self._score_axis_title_text(item[0]),
                item[1],
            ),
        )[0]
        return self._normalize_axis_title_text(text)

    def inference(self, path: str) -> tuple[str, str]:
        """Run OCR on a single cropped chart text image."""
        image = Image.open(path)
        normalized_path = path.replace("\\", "/")
        if "legend_label" in normalized_path:
            generated_text = self._ocr_legend_label(image)
        elif "xlabels" in normalized_path or "ylabels" in normalized_path:
            generated_text = self._ocr_tick_label(image)
        elif "y_title" in normalized_path:
            generated_text = self._ocr_axis_title(image, allow_rotations=True)
        elif any(kind in normalized_path for kind in ("x_title", "chart_title")):
            generated_text = self._ocr_axis_title(image, allow_rotations=False)
        else:
            generated_text = self._ocr_image(image)
        return path, generated_text

    def inference_batch(self, paths: list[str]) -> list[tuple[str, str]]:
        """Run OCR on multiple cropped chart text images."""
        results = []
        for path in paths:
            try:
                results.append(self.inference(path))
            except Exception as error:
                logger.error(f"OCR failed for {path}: {error}")
                results.append((path, ""))
        return results
