"""
Local ChartDete wrapper for detecting chart elements.
"""

import os
import json
import math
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


def _box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection_area(first: list[float], second: list[float]) -> float:
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )


def _detect_plot_regions(
    plot_boxes: list[list[float]],
    image_shape: tuple[int, int],
    inset_mode: str = "auto",
    manual_regions: list[list[float]] | None = None,
) -> list[dict]:
    """Return one main plot and non-overlapping plot areas nested inside it."""
    if inset_mode not in {"auto", "none", "manual"}:
        raise ValueError("inset_mode must be 'auto', 'none', or 'manual'")

    height, width = image_shape[:2]
    credible = [box for box in plot_boxes if box[4] >= 0.2 and _box_area(box) > 0]
    if credible:
        main_box = max(credible, key=lambda box: (_box_area(box), box[4]))
    elif plot_boxes:
        main_box = max(plot_boxes, key=lambda box: box[4])
    else:
        main_box = [0.0, 0.0, float(width), float(height), 0.0]

    regions = [
        {
            "id": "main",
            "role": "main",
            "bbox": list(main_box),
            "source": "detected" if plot_boxes else "fallback",
        }
    ]
    if inset_mode == "none":
        return regions

    candidates = []
    if inset_mode == "manual":
        for box in manual_regions or []:
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[:4]
            candidate = [
                max(0.0, min(float(width), float(x1))),
                max(0.0, min(float(height), float(y1))),
                max(0.0, min(float(width), float(x2))),
                max(0.0, min(float(height), float(y2))),
                float(box[4]) if len(box) > 4 else 1.0,
            ]
            if _box_area(candidate) > 0:
                candidates.append((candidate, "manual"))
    else:
        main_area = max(1.0, _box_area(main_box))
        # Inset plot boxes are often less confident because labels and curves
        # occupy much of their small area. Keep this lower threshold scoped to
        # geometrically nested candidates; main-plot selection remains strict.
        nested_plot_candidates = [
            box
            for box in plot_boxes
            if box is not main_box and box[4] >= 0.08 and _box_area(box) > 0
        ]
        for box in nested_plot_candidates:
            if box is main_box:
                continue
            area = _box_area(box)
            area_ratio = area / main_area
            containment = _intersection_area(box, main_box) / max(1.0, area)
            if 0.025 <= area_ratio <= 0.7 and containment >= 0.9:
                candidates.append((list(box), "auto"))

    kept = []
    for box, source in sorted(
        candidates, key=lambda item: item[0][4], reverse=True
    ):
        duplicate = False
        for existing, _ in kept:
            intersection = _intersection_area(box, existing)
            union = _box_area(box) + _box_area(existing) - intersection
            if union > 0 and intersection / union >= 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append((box, source))

    kept.sort(key=lambda item: (item[0][1], item[0][0]))
    for index, (box, source) in enumerate(kept, start=1):
        regions.append(
            {
                "id": f"inset_{index}",
                "role": "inset",
                "parent": "main",
                "bbox": box,
                "source": source,
            }
        )
    return regions


def _translate_box(box: list[float], origin: tuple[float, float]) -> list[float]:
    return [
        box[0] - origin[0],
        box[1] - origin[1],
        box[2] - origin[0],
        box[3] - origin[1],
        box[4],
    ]


def _translate_and_scale_box(
    box: list[float], origin: tuple[float, float], scale: int
) -> list[float]:
    translated = _translate_box(box, origin)
    return [
        translated[0] * scale,
        translated[1] * scale,
        translated[2] * scale,
        translated[3] * scale,
        translated[4],
    ]


def _axis_box_belongs_to_region(
    box: list[float], region_box: list[float], kind: str
) -> bool:
    center_x, center_y = _box_center(box)
    width = max(1.0, region_box[2] - region_box[0])
    height = max(1.0, region_box[3] - region_box[1])
    if kind in {"xlabel", "x_title", "x_axis_area"}:
        return (
            region_box[0] - width * 0.05
            <= center_x
            <= region_box[2] + width * 0.05
            and region_box[3] - height * 0.03
            <= center_y
            <= region_box[3] + height * 0.28
        )
    if kind in {"ylabel", "y_title", "y_axis_area"}:
        return (
            region_box[1] - height * 0.05
            <= center_y
            <= region_box[3] + height * 0.05
            and region_box[0] - width * 0.4
            <= center_x
            <= region_box[0] + width * 0.03
        )
    return False


def _inside_any_child(box: list[float], child_regions: list[dict]) -> bool:
    return any(_center_inside(box, child["bbox"]) for child in child_regions)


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

    def inference(
        self,
        input_dir: str,
        output_dir: str,
        inset_mode: str = "auto",
        inset_regions: dict | list | None = None,
    ) -> None:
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

                manual_regions = None
                if isinstance(inset_regions, dict):
                    manual_regions = inset_regions.get(Path(img_path).name)
                    if manual_regions is None:
                        manual_regions = inset_regions.get(Path(img_path).stem)
                elif isinstance(inset_regions, list):
                    manual_regions = inset_regions

                regions = _detect_plot_regions(
                    plot_boxes=bounding_boxes["plot_area"],
                    image_shape=image.shape[:2],
                    inset_mode=inset_mode,
                    manual_regions=manual_regions,
                )
                image_height, image_width = image.shape[:2]
                for region in regions[1:]:
                    box = region["bbox"]
                    region["crop_bbox"] = [
                        max(0, int(box[0])),
                        max(0, int(box[1])),
                        min(image_width, int(box[2] + 0.999)),
                        min(image_height, int(box[3] + 0.999)),
                    ]
                    crop_width = max(1.0, box[2] - box[0])
                    crop_height = max(1.0, box[3] - box[1])
                    region["scale"] = min(
                        3,
                        max(1, math.ceil(320.0 / min(crop_width, crop_height))),
                    )
                plot_areas = [region["bbox"] for region in regions]
                child_regions = regions[1:]

                with open(results_base_folder.parent / "plot_regions.json", "w") as f:
                    json.dump(regions, f, indent=2)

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
                    image,
                    [
                        box
                        for box in bounding_boxes["xlabel"]
                        if _axis_box_belongs_to_region(
                            box, highest_conf_pa, "xlabel"
                        )
                        and not _inside_any_child(box, child_regions)
                    ],
                    0.5,
                    suppress=True,
                )
                cropped_y_labels = crop_bounding_boxes(
                    image,
                    [
                        box
                        for box in bounding_boxes["ylabel"]
                        if _axis_box_belongs_to_region(
                            box, highest_conf_pa, "ylabel"
                        )
                        and not _inside_any_child(box, child_regions)
                    ],
                    0.5,
                    suppress=True,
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
                            if _axis_box_belongs_to_region(
                                box, plot_areas[0], "x_title"
                            )
                            and not _inside_any_child(box, child_regions)
                        ]
                    elif plot_areas and label == "y_title":
                        boxes = [
                            box
                            for box in boxes
                            if _axis_box_belongs_to_region(
                                box, plot_areas[0], "y_title"
                            )
                            and not _inside_any_child(box, child_regions)
                        ]
                    elif label == "legend_label":
                        boxes = [
                            box
                            for box in boxes
                            if not _inside_any_child(box, child_regions)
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

                for region in child_regions:
                    inset_root = results_base_folder.parent / "plots" / region["id"]
                    inset_chartdete = inset_root / "chartdete"
                    inset_chartdete.mkdir(parents=True, exist_ok=True)
                    crop_x1, crop_y1, crop_x2, crop_y2 = region["crop_bbox"]
                    inset_source = image[crop_y1:crop_y2, crop_x1:crop_x2]
                    scale = region.get("scale", 1)
                    if scale > 1:
                        inset_source = cv2.resize(
                            inset_source,
                            None,
                            fx=scale,
                            fy=scale,
                            interpolation=cv2.INTER_CUBIC,
                        )
                    cv2.imwrite(str(inset_root / "source.png"), inset_source)
                    origin = (float(crop_x1), float(crop_y1))
                    region_box = region["bbox"]

                    selected_original = {}
                    for kind, boxes in bounding_boxes.items():
                        if kind == "plot_area":
                            selected_original[kind] = [region_box]
                        elif kind in {
                            "xlabel",
                            "x_title",
                            "x_axis_area",
                            "ylabel",
                            "y_title",
                            "y_axis_area",
                        }:
                            selected_original[kind] = [
                                box
                                for box in boxes
                                if _axis_box_belongs_to_region(box, region_box, kind)
                            ]
                        else:
                            selected_original[kind] = [
                                box for box in boxes if _center_inside(box, region_box)
                            ]

                    local_bounding_boxes = {
                        kind: [
                            _translate_and_scale_box(box, origin, scale)
                            for box in boxes
                        ]
                        for kind, boxes in selected_original.items()
                    }
                    with open(inset_chartdete / "bounding_boxes.json", "w") as f:
                        json.dump(local_bounding_boxes, f)

                    inset_coordinates = {
                        "plot_area": _translate_and_scale_box(
                            region_box, origin, scale
                        )
                    }

                    def save_inset_crops(
                        kind: str,
                        boxes: list[list[float]],
                        threshold: float,
                        filename_kind: str | None = None,
                    ) -> None:
                        candidates = suppress_overlapping_boxes(
                            [box for box in boxes if box[4] >= threshold]
                        )
                        for index, box in enumerate(candidates):
                            x1, y1, x2, y2, _ = box
                            pad_x = 8 if kind in {"xlabel", "ylabel"} else 2
                            pad_y = 2 if kind in {"xlabel", "ylabel"} else 1
                            crop = image[
                                max(0, int(y1) - pad_y) : min(
                                    image_height, int(y2 + 0.999) + pad_y
                                ),
                                max(0, int(x1) - pad_x) : min(
                                    image_width, int(x2 + 0.999) + pad_x
                                ),
                            ]
                            if crop.size == 0:
                                continue
                            if scale > 1:
                                crop = cv2.resize(
                                    crop,
                                    None,
                                    fx=scale,
                                    fy=scale,
                                    interpolation=cv2.INTER_CUBIC,
                                )
                            output_kind = filename_kind or kind
                            path = str(
                                inset_chartdete
                                / f"cropped_{output_kind}_{index}.jpg"
                            )
                            cv2.imwrite(path, crop)
                            inset_coordinates[path] = _translate_and_scale_box(
                                box, origin, scale
                            )

                    save_inset_crops(
                        "xlabel",
                        selected_original.get("xlabel", []),
                        0.12,
                        "xlabels",
                    )
                    save_inset_crops(
                        "ylabel",
                        selected_original.get("ylabel", []),
                        0.12,
                        "ylabels",
                    )
                    save_inset_crops(
                        "x_title", selected_original.get("x_title", []), 0.02
                    )
                    save_inset_crops(
                        "y_title", selected_original.get("y_title", []), 0.05
                    )

                    inset_legend_boxes = _filter_legend_label_boxes(
                        local_bounding_boxes
                    )
                    # Convert back to image coordinates for cropping.
                    inset_legend_boxes = [
                        [
                            box[0] / scale + origin[0],
                            box[1] / scale + origin[1],
                            box[2] / scale + origin[0],
                            box[3] / scale + origin[1],
                            box[4],
                        ]
                        for box in inset_legend_boxes
                    ]
                    save_inset_crops(
                        "legend_label", inset_legend_boxes, 0.05
                    )

                    inset_right_axis = _right_axis_candidates(
                        bounding_boxes, region_box
                    )
                    save_inset_crops(
                        "ylabel",
                        inset_right_axis["ylabels"],
                        0.025,
                        "ylabels_right",
                    )
                    if inset_right_axis["y_title"] is not None:
                        save_inset_crops(
                            "y_title",
                            [inset_right_axis["y_title"]],
                            0.05,
                            "y_title_right",
                        )

                    with open(inset_chartdete / "label_coordinates.json", "w") as f:
                        json.dump(inset_coordinates, f)

                with open(results_base_folder / "label_coordinates.json", "w") as f:
                    json.dump(label_coordinates, f)

                logger.info(f"ChartDete: Processed {Path(img_path).name}")

            except Exception as e:
                logger.error(f"ChartDete failed for {img_path}: {e}")
                raise
