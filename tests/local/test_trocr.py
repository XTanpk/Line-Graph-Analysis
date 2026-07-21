from types import SimpleNamespace

import numpy as np
from PIL import Image

from plextract.local.trocr import OCRModel, PADDLE_OCR_MODEL, _select_ocr_device


class FakePredictor:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def predict(self, input, batch_size=1):
        assert isinstance(input, np.ndarray)
        assert input.flags["C_CONTIGUOUS"]
        assert batch_size == 1
        return [SimpleNamespace(json={"res": next(self.outputs)})]


def blank_image():
    return Image.new("RGB", (80, 24), "white")


def test_default_model_name():
    model = OCRModel(predictor=FakePredictor([]))
    assert model.model_name == PADDLE_OCR_MODEL


def test_ocr_device_defaults_to_gpu_when_cuda_is_available():
    assert _select_ocr_device("", cuda_available=True) == "gpu:0"


def test_explicit_ocr_device_overrides_cuda_detection():
    assert _select_ocr_device("cpu", cuda_available=True) == "cpu"


def test_paddle_result_keeps_mixed_text_and_scientific_symbols():
    model = OCRModel(
        predictor=FakePredictor(
            [{"rec_text": "温度 Temperature (℃)", "rec_score": 0.96}]
        )
    )
    assert model._ocr_paddle_image(blank_image()) == (
        "温度 Temperature (℃)",
        0.96,
    )


def test_axis_candidate_does_not_penalize_scientific_units():
    model = OCRModel(predictor=FakePredictor([]))
    with_unit = model._score_axis_title_text("浓度 Concentration (μg/m³)")
    without_unit = model._score_axis_title_text("浓度 Concentration")
    assert with_unit[1] >= without_unit[1]


def test_tick_label_prefers_numeric_candidate():
    model = OCRModel(
        predictor=FakePredictor(
            [
                {"rec_text": "O%", "rec_score": 0.99},
                {"rec_text": "0%", "rec_score": 0.91},
                {"rec_text": "0%", "rec_score": 0.94},
            ]
        )
    )
    assert model._ocr_tick_label(blank_image()) == "0%"
