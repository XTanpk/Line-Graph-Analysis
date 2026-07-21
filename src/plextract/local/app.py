"""
Local pipeline orchestration for chart data extraction.
"""

import os
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

from ..utils import logger, correct_coordinates
from ..utils.correct_coordinates import _best_text_for_kind, _best_y_title_for_side
from .lineformer import LineFormer
from .chartdete import ChartDete
from .trocr import OCRModel


def _axis_exponent(ticks: list[dict]) -> int | None:
    orders = sorted(
        math.floor(math.log10(abs(float(tick["value"]))))
        for tick in ticks
        if tick.get("value") not in {None, 0}
        and math.isfinite(float(tick["value"]))
    )
    return orders[len(orders) // 2] if orders else None


def _axis_typical_value(ticks: list[dict]) -> float | None:
    values = sorted(
        abs(float(tick["value"]))
        for tick in ticks
        if tick.get("value") not in {None, 0}
        and math.isfinite(float(tick["value"]))
    )
    return values[len(values) // 2] if values else None


def _title_similarity(first: str | None, second: str | None) -> float:
    def normalize(value: str | None) -> str:
        return re.sub(r"[^a-z0-9]", "", (value or "").lower())

    left = normalize(first)
    right = normalize(second)
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def _shared_axis_exponent_hints(
    main_data: dict, inset_x_title: str | None, inset_y_title: str | None
) -> dict[str, int]:
    hints = {}
    main_x_axis = main_data.get("x_axis", {})
    main_y_axis = main_data.get("y_axis", {})
    if _title_similarity(main_x_axis.get("label"), inset_x_title) >= 0.45:
        exponent = _axis_exponent(main_x_axis.get("ticks", []))
        if exponent is not None:
            hints["x"] = exponent
    if _title_similarity(main_y_axis.get("label"), inset_y_title) >= 0.45:
        exponent = _axis_exponent(main_y_axis.get("ticks", []))
        if exponent is not None:
            hints["y"] = exponent
    return hints


def _shared_axis_value_hints(
    main_data: dict, inset_x_title: str | None, inset_y_title: str | None
) -> dict[str, float]:
    hints = {}
    main_x_axis = main_data.get("x_axis", {})
    main_y_axis = main_data.get("y_axis", {})
    if _title_similarity(main_x_axis.get("label"), inset_x_title) >= 0.45:
        value = _axis_typical_value(main_x_axis.get("ticks", []))
        if value is not None:
            hints["x"] = value
    if _title_similarity(main_y_axis.get("label"), inset_y_title) >= 0.45:
        value = _axis_typical_value(main_y_axis.get("ticks", []))
        if value is not None:
            hints["y"] = value
    return hints


def _merge_plot_outputs(output_dir: str, img: str, regions: list[dict]) -> None:
    image_root = Path(output_dir) / img
    main_path = image_root / "converted_datapoints" / "data.json"
    if not main_path.exists():
        return

    with main_path.open("r", encoding="utf-8") as file:
        main_data = json.load(file)

    plot_outputs = []
    for region in regions:
        data_path = (
            main_path
            if region["id"] == "main"
            else image_root
            / "plots"
            / region["id"]
            / "converted_datapoints"
            / "data.json"
        )
        entry = {
            "id": region["id"],
            "role": region["role"],
            "bbox": region["bbox"],
        }
        if region.get("parent"):
            entry["parent"] = region["parent"]
        if region.get("source"):
            entry["source"] = region["source"]
        if region.get("scale"):
            entry["scale"] = region["scale"]
        if data_path.exists():
            with data_path.open("r", encoding="utf-8") as file:
                plot_data = json.load(file)
            plot_data.pop("plots", None)
            entry.update(plot_data)
        else:
            entry["status"] = "extraction_failed"
        plot_outputs.append(entry)

    main_data["plots"] = plot_outputs
    with main_path.open("w", encoding="utf-8") as file:
        json.dump(main_data, file, indent=4, ensure_ascii=False)


def run_pipeline(
    input_dir: str,
    output_dir: str,
    axis_mode: str = "auto",
    line_axis_overrides: dict[str, str] | None = None,
    inset_mode: str = "auto",
    inset_regions: dict | list | None = None,
) -> None:
    """
    Run the full chart data extraction pipeline locally.
    
    Args:
        input_dir: Directory containing input chart images
        output_dir: Directory to save all outputs
    """
    logger.info(f"Running local pipeline...")
    logger.info(f"  Input: {input_dir}")
    logger.info(f"  Output: {output_dir}")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    input_files = os.listdir(input_dir)
    logger.debug(f"Found input files: {input_files}")

    # Create output folders for each input file
    logger.info("Creating output folders...")
    for file in input_files:
        file_dir = Path(output_dir) / file
        os.makedirs(file_dir / "chartdete", exist_ok=True)
        os.makedirs(file_dir / "lineformer", exist_ok=True)

    # Step 1: Detect chart elements and discover nested plot regions.
    logger.info("Detecting chart elements using ChartDete...")
    chartdete = ChartDete()
    chartdete.inference(
        input_dir,
        output_dir,
        inset_mode=inset_mode,
        inset_regions=inset_regions,
    )

    # Step 2: Extract the main chart with inset areas masked, then process each
    # inset crop independently in its own coordinate system.
    logger.info("Extracting lines from images using LineFormer...")
    lineformer = LineFormer()
    for img in input_files:
        img_path = os.path.join(input_dir, img)
        image_root = Path(output_dir) / img
        regions_path = image_root / "plot_regions.json"
        regions = []
        if regions_path.exists():
            with regions_path.open("r", encoding="utf-8") as file:
                regions = json.load(file)
        inset_boxes = [
            region["bbox"] for region in regions if region["role"] == "inset"
        ]
        lineformer.inference(img_path, output_dir, mask_regions=inset_boxes)
        for region in regions:
            if region["role"] != "inset":
                continue
            plot_root = image_root / "plots" / region["id"]
            lineformer.inference_region(
                str(plot_root / "source.png"), str(plot_root)
            )

    # Step 3: OCR text from axis labels
    logger.info("Running OCR on axis labels...")
    chartdete_dirs = []
    axis_label_images = []
    for img in input_files:
        image_root = Path(output_dir) / img
        candidates = [image_root / "chartdete"]
        plots_root = image_root / "plots"
        if plots_root.exists():
            candidates.extend(
                path for path in plots_root.glob("*/chartdete") if path.is_dir()
            )
        for chartdete_dir in candidates:
            if not chartdete_dir.exists():
                continue
            chartdete_dirs.append(chartdete_dir)
            axis_label_images.extend(
                str(path)
                for path in chartdete_dir.iterdir()
                if path.name.startswith("cropped_")
                and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )

    ocr_model = OCRModel()
    label_texts = ocr_model.inference_batch(axis_label_images)

    # Save OCR results beside each main/inset chartdete directory.
    for chartdete_dir in chartdete_dirs:
        path = chartdete_dir.parent / "axis_label_texts.json"
        logger.info(f"Saving OCR results to {path}...")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    img_path: extracted_text
                    for img_path, extracted_text in label_texts
                    if Path(img_path).parent == chartdete_dir
                },
                f,
                ensure_ascii=False,
            )

    # Step 4: Correct coordinates (convert pixel coords to actual values)
    logger.info("Correcting coordinates...")
    for img in input_files:
        image_root = Path(output_dir) / img
        correct_coordinates(
            output_dir,
            img,
            input_dir=input_dir,
            axis_mode=axis_mode,
            line_axis_overrides=line_axis_overrides,
        )
        regions_path = image_root / "plot_regions.json"
        if not regions_path.exists():
            continue
        with regions_path.open("r", encoding="utf-8") as file:
            regions = json.load(file)
        main_data = {}
        main_data_path = image_root / "converted_datapoints" / "data.json"
        if main_data_path.exists():
            with main_data_path.open("r", encoding="utf-8") as file:
                main_data = json.load(file)
        for region in regions:
            if region["role"] != "inset":
                continue
            plot_root = image_root / "plots" / region["id"]
            exponent_hints = {}
            value_hints = {}
            inset_coordinates_path = plot_root / "chartdete" / "label_coordinates.json"
            inset_texts_path = plot_root / "axis_label_texts.json"
            if inset_coordinates_path.exists() and inset_texts_path.exists():
                with inset_coordinates_path.open("r", encoding="utf-8") as file:
                    inset_coordinates = json.load(file)
                with inset_texts_path.open("r", encoding="utf-8") as file:
                    inset_texts = json.load(file)
                inset_x_title = _best_text_for_kind(
                    inset_coordinates, inset_texts, "x_title"
                )
                inset_y_title = _best_y_title_for_side(
                    inset_coordinates, inset_texts, "left"
                )
                exponent_hints = _shared_axis_exponent_hints(
                    main_data, inset_x_title, inset_y_title
                )
                value_hints = _shared_axis_value_hints(
                    main_data, inset_x_title, inset_y_title
                )
            correct_coordinates(
                str(image_root / "plots"),
                region["id"],
                axis_mode=axis_mode,
                line_axis_overrides=line_axis_overrides,
                source_image_path=str(plot_root / "source.png"),
                scientific_exponent_hints=exponent_hints,
                scientific_value_hints=value_hints,
            )
        _merge_plot_outputs(output_dir, img, regions)

    logger.info("Local pipeline complete!")
