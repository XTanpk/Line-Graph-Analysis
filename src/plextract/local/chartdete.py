"""
Local ChartDete wrapper for detecting chart elements.
"""

import os
import json
import cv2
from pathlib import Path
from huggingface_hub import snapshot_download

from ..utils import logger


def _box_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _center_inside(box: list[float], area: list[float]) -> bool:
    center_x, center_y = _box_center(box)
    return area[0] <= center_x <= area[2] and area[1] <= center_y <= area[3]


def _label_patch_distance(
    label_box: list[float], patch_box: list[float]
) -> tuple[float, float] | None:
    label_center = _box_center(label_box)
    patch_center = _box_center(patch_box)
    label_height = max(1.0, label_box[3] - label_box[1])
    patch_height = max(1.0, patch_box[3] - patch_box[1])
    y_distance = abs(label_center[1] - patch_center[1])
    x_gap = label_box[0] - patch_box[2]
    if y_distance > max(label_height, patch_height) * 0.8:
        return None
    if not -10 <= x_gap <= max(90.0, (label_box[2] - label_box[0]) * 0.75):
        return None
    return y_distance, abs(x_gap)


def _filter_legend_label_boxes(bounding_boxes: dict) -> list[list[float]]:
    labels = [box for box in bounding_boxes.get("legend_label", []) if box[4] >= 0.05]
    legend_areas = [
        box for box in bounding_boxes.get("legend_area", []) if box[4] >= 0.25
    ]
    legend_patches = [
        box for box in bounding_boxes.get("legend_patch", []) if box[4] >= 0.2
    ]
    if not legend_areas and not legend_patches:
        return labels

    filtered = []
    for label_box in labels:
        inside_area = any(_center_inside(label_box, area) for area in legend_areas)
        beside_patch = any(
            _label_patch_distance(label_box, patch_box) is not None
            for patch_box in legend_patches
        )
        if inside_area or beside_patch:
            filtered.append(label_box)
    return filtered


def _right_axis_candidates(
    bounding_boxes: dict, plot_area: list[float]
) -> dict[str, list | None]:
    """Find a coherent right-side tick column without globally lowering thresholds."""
    plot_top, plot_right, plot_bottom = plot_area[1], plot_area[2], plot_area[3]
    candidates = [
        box
        for box in bounding_boxes.get("ylabel", [])
        if box[4] >= 0.025
        and _box_center(box)[0] >= plot_right + 3
        and plot_top - 8 <= _box_center(box)[1] <= plot_bottom + 8
    ]

    # Keep the densest vertically aligned label column. This rejects unrelated
    # text to the right of the chart while retaining low-confidence numeric ticks.
    aligned = []
    for anchor in candidates:
        anchor_x = _box_center(anchor)[0]
        group = [box for box in candidates if abs(_box_center(box)[0] - anchor_x) <= 14]
        if len(group) > len(aligned) or (
            len(group) == len(aligned)
            and sum(box[4] for box in group) > sum(box[4] for box in aligned)
        ):
            aligned = group

    kept = []
    for box in sorted(aligned, key=lambda item: item[4], reverse=True):
        x1, y1, x2, y2, _ = box
        area = max(1.0, (x2 - x1) * (y2 - y1))
        if any(
            max(0.0, min(x2, other[2]) - max(x1, other[0]))
            * max(0.0, min(y2, other[3]) - max(y1, other[1]))
            / min(area, max(1.0, (other[2] - other[0]) * (other[3] - other[1])))
            > 0.65
            for other in kept
        ):
            continue
        kept.append(box)
    kept.sort(key=lambda box: box[1])

    right_axis_areas = [
        box
        for box in bounding_boxes.get("y_axis_area", [])
        if box[4] >= 0.05
        and _box_center(box)[0] >= plot_right - 5
        and box[3] >= plot_top
        and box[1] <= plot_bottom
    ]
    if len(kept) < 3 or (not right_axis_areas and len(kept) < 4):
        return {"ylabels": [], "y_title": None}

    title_candidates = []
    for box in [
        *bounding_boxes.get("y_title", []),
        *bounding_boxes.get("x_title", []),
    ]:
        width = max(1.0, box[2] - box[0])
        height = max(1.0, box[3] - box[1])
        center_x, center_y = _box_center(box)
        if (
            box[4] >= 0.05
            and center_x >= plot_right + 5
            and plot_top <= center_y <= plot_bottom
            and height >= width * 1.2
        ):
            title_candidates.append(box)

    right_title = max(title_candidates, key=lambda box: box[4], default=None)
    return {"ylabels": kept, "y_title": right_title}


class ChartDete:
    def __init__(self, device: str = "cuda:0"):
        """Initialize ChartDete model."""
        from mmdet.apis import init_detector

        logger.info("Loading ChartDete model...")
        
        # Download model weights if not present
        model_dir = Path.home() / ".cache" / "plextract" / "chartdete"
        if not model_dir.exists():
            logger.info("Downloading ChartDete weights from HuggingFace...")
            snapshot_download("tdsone/chartdete", local_dir=str(model_dir))
        
        config_file = str(model_dir / "cascade_rcnn_swin-t_fpn_LGF_VCE_PCE_coco_focalsmoothloss.py")
        checkpoint_file = str(model_dir / "checkpoint.pth")
        
        self.model = init_detector(config_file, checkpoint_file, device=device)
        self.device = device
        logger.info("Successfully loaded ChartDete!")

    def inference(self, input_dir: str, output_dir: str) -> None:
        """
        Detect chart elements in all images in input_dir.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save results
        """
        from mmdet.apis import inference_detector

        logger.info("Running ChartDete...")

        inputs = os.listdir(input_dir)
        img_paths = [os.path.join(input_dir, img) for img in inputs]
        results_base_folders = [Path(output_dir) / img / "chartdete" for img in inputs]

        for img_path, results_base_folder in zip(img_paths, results_base_folders):
            try:
                predictions = inference_detector(self.model, img_path)

                result_path = str(results_base_folder / "predictions.jpg")

                self.model.show_result(
                    img_path,
                    predictions,
                    out_file=result_path,
                )

                results_labelled = {}
                labels = [
                    "x_title",
                    "y_title",
                    "plot_area",
                    "other",
                    "xlabel",
                    "ylabel",
                    "chart_title",
                    "x_tick",
                    "y_tick",
                    "legend_patch",
                    "legend_label",
                    "legend_title",
                    "legend_area",
                    "mark_label",
                    "value_label",
                    "y_axis_area",
                    "x_axis_area",
                    "tick_grouping",
                ]
                for res, label in zip(predictions, labels):
                    results_labelled[label] = res.tolist()

                # Save coordinates to json
                with open(results_base_folder / "bounding_boxes.json", "w") as f:
                    json.dump(results_labelled, f)

                # Load image for cropping
                image = cv2.imread(img_path)

                if image is None:
                    logger.error(f"Error loading image: {img_path}")
                    continue

                bounding_boxes = results_labelled
                confidence_threshold = 0.9
                label_coordinates = {}

                plot_areas = sorted(
                    bounding_boxes["plot_area"], key=lambda el: el[4], reverse=True
                )

                if plot_areas:
                    highest_conf_pa = plot_areas[0]
                    label_coordinates["plot_area"] = highest_conf_pa

                right_axis = (
                    _right_axis_candidates(bounding_boxes, plot_areas[0])
                    if plot_areas
                    else {"ylabels": [], "y_title": None}
                )

                # Function to crop bounding boxes
                def suppress_overlapping_boxes(boxes):
                    kept = []
                    for box in sorted(boxes, key=lambda item: item[4], reverse=True):
                        x1, y1, x2, y2, _ = box
                        area = max(1, (x2 - x1) * (y2 - y1))
                        overlaps_existing = False
                        for existing in kept:
                            ex1, ey1, ex2, ey2, _ = existing
                            existing_area = max(1, (ex2 - ex1) * (ey2 - ey1))
                            ix1 = max(x1, ex1)
                            iy1 = max(y1, ey1)
                            ix2 = min(x2, ex2)
                            iy2 = min(y2, ey2)
                            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            if overlap / min(area, existing_area) > 0.65:
                                overlaps_existing = True
                                break
                        if not overlaps_existing:
                            kept.append(box)
                    return kept

                def crop_bounding_boxes(image, boxes, threshold, suppress=False):
                    cropped_images = []
                    candidate_boxes = [box for box in boxes if box[4] >= threshold]
                    if suppress:
                        candidate_boxes = suppress_overlapping_boxes(candidate_boxes)
                    for box in candidate_boxes:
                        x1, y1, x2, y2, confidence = box
                        cropped_image = image[int(y1):int(y2), int(x1):int(x2)]
                        cropped_images.append((cropped_image, box))
                    return cropped_images

                # Crop bounding boxes from both 'xlabel' and 'ylabel'
                cropped_x_labels = crop_bounding_boxes(
                    image, bounding_boxes["xlabel"], confidence_threshold
                )
                cropped_y_labels = crop_bounding_boxes(
                    image,
                    [
                        box
                        for box in bounding_boxes["ylabel"]
                        if not plot_areas or _box_center(box)[0] <= plot_areas[0][2] + 2
                    ],
                    confidence_threshold,
                )

                # Save cropped images
                for i, (cropped_image, box) in enumerate(cropped_x_labels):
                    path = str(results_base_folder / f"cropped_xlabels_{i}.jpg")
                    cv2.imwrite(path, cropped_image)
                    label_coordinates[path] = box

                for i, (cropped_image, box) in enumerate(cropped_y_labels):
                    path = str(results_base_folder / f"cropped_ylabels_{i}.jpg")
                    cv2.imwrite(path, cropped_image)
                    label_coordinates[path] = box

                for i, box in enumerate(right_axis["ylabels"]):
                    x1, y1, x2, y2, _ = box
                    cropped_image = image[int(y1):int(y2), int(x1):int(x2)]
                    if cropped_image.size:
                        path = str(
                            results_base_folder / f"cropped_ylabels_right_{i}.jpg"
                        )
                        cv2.imwrite(path, cropped_image)
                        label_coordinates[path] = box

                semantic_labels = {
                    "chart_title": 0.5,
                    "x_title": 0.5,
                    "y_title": 0.5,
                    "legend_label": 0.05,
                }
                saved_semantic_counts = {}
                for label, threshold in semantic_labels.items():
                    boxes = (
                        _filter_legend_label_boxes(bounding_boxes)
                        if label == "legend_label"
                        else bounding_boxes[label]
                    )
                    if plot_areas and label == "x_title":
                        boxes = [
                            box
                            for box in boxes
                            if _box_center(box)[1] >= plot_areas[0][3] - 2
                        ]
                    elif plot_areas and label == "y_title":
                        boxes = [
                            box
                            for box in boxes
                            if _box_center(box)[0] <= plot_areas[0][0] + 5
                        ]
                    cropped_labels = crop_bounding_boxes(
                        image,
                        boxes,
                        threshold,
                        suppress=label in {"chart_title", "x_title", "y_title", "legend_label"},
                    )
                    saved_semantic_counts[label] = len(cropped_labels)
                    for i, (cropped_image, box) in enumerate(cropped_labels):
                        path = str(results_base_folder / f"cropped_{label}_{i}.jpg")
                        cv2.imwrite(path, cropped_image)
                        label_coordinates[path] = box

                right_title = right_axis["y_title"]
                if right_title is not None:
                    x1, y1, x2, y2, _ = right_title
                    cropped_image = image[int(y1):int(y2), int(x1):int(x2)]
                    if cropped_image.size:
                        path = str(
                            results_base_folder / "cropped_y_title_right_0.jpg"
                        )
                        cv2.imwrite(path, cropped_image)
                        label_coordinates[path] = right_title

                if saved_semantic_counts.get("x_title", 0) == 0 and plot_areas:
                    fallback_x_titles = [
                        box
                        for box in bounding_boxes["x_title"]
                        if box[4] >= 0.1 and box[1] >= plot_areas[0][3]
                    ]
                    if fallback_x_titles:
                        x1, y1, x2, y2, confidence = max(
                            fallback_x_titles,
                            key=lambda box: (box[4], box[2] - box[0]),
                        )
                        cropped_image = image[int(y1):int(y2), int(x1):int(x2)]
                        if cropped_image.size:
                            path = str(results_base_folder / "cropped_x_title_0.jpg")
                            cv2.imwrite(path, cropped_image)
                            label_coordinates[path] = [x1, y1, x2, y2, confidence]
                            saved_semantic_counts["x_title"] = 1

                if saved_semantic_counts.get("chart_title", 0) == 0:
                    height, width = image.shape[:2]
                    x1 = int(width * 0.15)
                    x2 = int(width * 0.85)
                    y1 = 0
                    plot_top = None
                    if "plot_area" in label_coordinates:
                        plot_top = int(label_coordinates["plot_area"][1])
                    y2 = plot_top if plot_top and plot_top > 12 else int(height * 0.18)
                    cropped_image = image[y1:y2, x1:x2]
                    minimum_title_height = max(20, int(round(height * 0.04)))
                    if y2 - y1 >= minimum_title_height and cropped_image.size:
                        path = str(results_base_folder / "cropped_chart_title_0.jpg")
                        cv2.imwrite(path, cropped_image)
                        label_coordinates[path] = [x1, y1, x2, y2, 0.01]

                with open(results_base_folder / "label_coordinates.json", "w") as f:
                    json.dump(label_coordinates, f)

                logger.info(f"ChartDete: Processed {Path(img_path).name}")

            except Exception as e:
                logger.error(f"ChartDete failed for {img_path}: {e}")
                raise
