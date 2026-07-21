"""
Local LineFormer wrapper for extracting line data from charts.
"""

import os
import json
import cv2
from pathlib import Path
from huggingface_hub import snapshot_download

from ..utils import logger


def _mask_image_regions(image, regions: list[list[float]] | None):
    masked = image.copy()
    height, width = masked.shape[:2]
    for box in regions or []:
        x1 = max(0, int(box[0]) - 2)
        y1 = max(0, int(box[1]) - 2)
        x2 = min(width, int(box[2] + 0.999) + 2)
        y2 = min(height, int(box[3] + 0.999) + 2)
        masked[y1:y2, x1:x2] = 255
    return masked


class LineFormer:
    def __init__(self, device: str = "cuda:0"):
        """Initialize LineFormer model."""
        from lineformer import infer

        logger.info("Loading LineFormer model...")
        
        # Download model weights if not present
        model_dir = Path.home() / ".cache" / "plextract" / "lineformer"
        if not model_dir.exists():
            logger.info("Downloading LineFormer weights from HuggingFace...")
            snapshot_download("tdsone/lineformer", local_dir=str(model_dir))
        
        ckpt = str(model_dir / "iter_3000.pth")
        config = str(model_dir / "lineformer_swin_t_config.py")
        
        infer.load_model(config, ckpt, device)
        logger.info("Successfully loaded LineFormer!")

    def _inference_image(self, img, results_base_folder: Path) -> None:
        from lineformer import infer
        from lineformer import line_utils

        os.makedirs(results_base_folder, exist_ok=True)
        line_dataseries = infer.get_dataseries(img, to_clean=False)
        img_viz = line_utils.draw_lines(
            img, line_utils.points_to_array(line_dataseries)
        )
        cv2.imwrite(str(results_base_folder / "prediction.png"), img_viz)
        with open(results_base_folder / "coordinates.json", "w") as f:
            json.dump(line_dataseries, f)

    def inference(
        self,
        input_path: str,
        output_dir: str,
        mask_regions: list[list[float]] | None = None,
    ) -> None:
        """
        Extract line data from a chart image.
        
        Args:
            input_path: Path to the input image
            output_dir: Directory to save results (will create lineformer/ subdirectory)
        """
        img_name = Path(input_path).name
        results_base_folder = Path(output_dir) / img_name / "lineformer"
        
        try:
            img = cv2.imread(input_path)  # BGR format
            if img is None:
                raise ValueError(f"Could not read image: {input_path}")
            img = _mask_image_regions(img, mask_regions)
            self._inference_image(img, results_base_folder)

            logger.info(f"LineFormer: Processed {img_name}")

        except Exception as e:
            logger.error(f"Failed to make prediction for {input_path}: {e}")
            raise

    def inference_region(self, source_path: str, plot_root: str) -> None:
        try:
            image = cv2.imread(source_path)
            if image is None:
                raise ValueError(f"Could not read inset image: {source_path}")
            self._inference_image(image, Path(plot_root) / "lineformer")
            logger.info(f"LineFormer: Processed inset {Path(plot_root).name}")
        except Exception as e:
            logger.error(f"Failed to process inset {source_path}: {e}")
            raise
