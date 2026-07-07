"""
Create pix2val.json (stores, how many value units on a plot one pixel is worth)
{
    "00a0be8f-7654-1014-973d-d584c24ba1bd": {
        "x": 2, // e.g. this would mean that one pixel in x/horizontal direction is worth 2 value units
        "y": 4,
    }
}



Inputs:
- all axis labels coordinates for a figure
- all corresponding texts
"""

import json
import os
import re
from itertools import product

"""
coordinates.json
- coordinates of each annotated part on full figure image

meaning of array elements: x1, y1, x2, y2, confidence
----------------
{
    '<run_id>-<img_name>.jpeg':
        {
            'ylabel_0.jpeg': [
                91.9613265991211,
                120.58985900878906,
                111.07434844970703,
                145.89064025878906,
                0.9691145420074463
            ],
            'ylabel_1.jpeg': [
                93.3066177368164,
                214.49050903320312,
                110.21461486816406,
                239.9881591796875,
            ],
            ...
...
}

"""


"""
ocr.json 
- Text extracted from each image

{
    "00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1/xlabel_0.jpeg": "10",
    "00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1/xlabel_1.jpeg": "5",
    "00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1/xlabel_2.jpeg": "15",
    ...
}
"""


def sort_and_check_labels(
    label_coordinates: dict, axis_label_texts: dict, img_key: str
):
    """
    This function makes sure that we can use the OCRed values by sorting them twice (value and position) and comparing.

    label_coordinates:
    {
        "x_title": [
            [
                441.2204284667969, 505.3034362792969, 584.9779663085938,
                544.3689575195312, 0.9882757663726807
            ],
            ...
        ],
        "y_title": [
            [
                7.234010696411133, 196.8053741455078, 49.4166145324707, 313.7027893066406,
                0.9896954298019409
            ],
            ...
    ...
    }

    axis_label_texts:
    {
        "/data/40482601-23c3-43f8-86fd-49517b9e2a3e/output/input2.jpeg/chartdete/cropped_xlabels_0.jpg": "0.3",
        ...
    }
    """

    print("\tNow starting to sort and check labels...")

    def axis_value_candidates(key: str, value: str) -> list[tuple[float, float]]:
        text = str(value).strip().replace(",", ".")
        text = re.sub(r"[^0-9.+-]", "", text)
        if text in {"", ".", "-", "+", "-.", "+."}:
            raise ValueError(f"Could not parse axis value: {value}")

        candidates = []

        def add(candidate: float, penalty: float = 0.0) -> None:
            if not any(abs(candidate - existing) < 1e-9 for existing, _ in candidates):
                candidates.append((candidate, penalty))

        add(float(text), 0.0)

        unsigned = text.lstrip("+-")
        sign = -1.0 if text.startswith("-") else 1.0

        # EasyOCR sometimes prefixes a clean tick label with a stray "1", e.g. 60 -> 160.
        if re.fullmatch(r"1\d{2}\.?", unsigned):
            add(sign * (float(unsigned.rstrip(".")) - 100.0), 0.15)

        if "ylabel" in key:
            if re.fullmatch(r"\d{4}", unsigned):
                add(sign * float(f"{unsigned[:2]}.{unsigned[2:]}"), 0.3)
            elif re.fullmatch(r"\d{3}\.?", unsigned):
                clean = unsigned.rstrip(".")
                add(sign * float(f"{clean[:2]}.{clean[2]}"), 0.25)
            elif re.fullmatch(r"\d{2}\.\d{2}", unsigned):
                integer, decimal = unsigned.split(".")
                if decimal[0] == integer[0]:
                    add(sign * float(f"{integer}.{decimal[1]}"), 0.2)

        return candidates

    def choose_axis_values(items: list[tuple[str, list, list[tuple[float, float]]]]):
        if not items:
            return []

        best_combo = None
        best_score = None
        coords = [((item[1][0] + item[1][2]) / 2, (item[1][1] + item[1][3]) / 2) for item in items]
        axis_pixels = [coord[0] if "xlabel" in items[0][0] else -coord[1] for coord in coords]

        for combo in product(*[item[2] for item in items]):
            values = [value for value, _ in combo]
            if any(values[idx] >= values[idx + 1] for idx in range(len(values) - 1)):
                continue

            if len(values) >= 2:
                n = float(len(values))
                sx = sum(axis_pixels)
                sy = sum(values)
                sxx = sum(x * x for x in axis_pixels)
                sxy = sum(x * y for x, y in zip(axis_pixels, values))
                denom = n * sxx - sx * sx
                if abs(denom) < 1e-9:
                    residual = 0.0
                else:
                    slope = (n * sxy - sx * sy) / denom
                    intercept = (sy - slope * sx) / n
                    span = max(values) - min(values) or 1.0
                    residual = sum(
                        ((value - (slope * pixel + intercept)) / span) ** 2
                        for pixel, value in zip(axis_pixels, values)
                    )
            else:
                residual = 0.0

            penalty = sum(item[1] for item in combo)
            score = residual + penalty
            if best_score is None or score < best_score:
                best_score = score
                best_combo = values

        if best_combo is None:
            best_combo = [item[2][0][0] for item in items]

        return [
            (key, {"coord": coord, "val": value})
            for (key, coord, _), value in zip(items, best_combo)
        ]

    ocr_values = {
        k: axis_value_candidates(k, v)
        for k, v in axis_label_texts.items()
        if "xlabel" in k or "ylabel" in k
    }

    yvalues = {k: v for k, v in ocr_values.items() if "ylabel" in k}
    xvalues = {k: v for k, v in ocr_values.items() if "xlabel" in k}

    y_coords = {k: label_coordinates[k] for k, v in yvalues.items()}
    x_coords = {k: label_coordinates[k] for k, v in xvalues.items()}

    print("Sorting coordinates...")
    # Sort the y and x coordinates
    sorted_y_coords = sorted(
        y_coords.items(), key=lambda item: item[1][1], reverse=True
    )  # reverse=True as y direction is top to bottom
    sorted_x_coords = sorted(x_coords.items(), key=lambda item: item[1][0])

    sorted_x_items = [(key, coord, xvalues[key]) for key, coord in sorted_x_coords]
    sorted_y_items = [(key, coord, yvalues[key]) for key, coord in sorted_y_coords]

    xaggr = dict(choose_axis_values(sorted_x_items))
    yaggr = dict(choose_axis_values(sorted_y_items))

    return {"xs": xaggr, "ys": yaggr}


def calc_conversion(coord_val_map: dict):
    print("Calculating conversions now...")
    """
     coord_val_map
     {
        'xs': {
            '00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1/xlabel_3.jpeg': {
                'coord': [
                    199.7735137939453,
                    597.3622436523438,
                    220.34738159179688,
                    627.3770141601562,
                    0.9575890898704529
                ],
                'val': 0.0
            },
            ...
        'ys': {
            '00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1/ylabel_2.jpeg': {
                'coord': [
                    94.44598388671875,
                    490.62774658203125,
                    143.36465454101562,
                    520.423828125,
                    0.9801554083824158
                ],
            'val': 0.1
            ...
    }
    """
    from scipy.stats import linregress

    def get_best_fit(coord_map: dict, direction="x"):
        # Extract x coordinates and corresponding values
        points = [
            (v["coord"][0 if direction == "x" else 1], v["val"])
            for k, v in coord_map.items()
        ]

        # Perform linear regression to find the best fit line
        # Unpack list of tuples into two separate tuples
        x_coords, y_vals = zip(*points)
        slope, intercept, r_value, p_value, std_err = linregress(x_coords, y_vals)

        return {"slope": slope, "intercept": intercept}

    xpix2val = get_best_fit(coord_val_map["xs"])
    ypix2val = get_best_fit(coord_val_map["ys"], direction="y")

    return {"x": xpix2val, "y": ypix2val}


"""

Conversions
-----------

00098190-6c58-1014-8ce1-bb13c4d7fce9_486947v1_fig3_1.jpeg

{'x': {'slope': 0.018507530062525264, 'intercept': -3.7094232933948135},
 'y': {'slope': 3.275499693756956, 'intercept': -309.137453308719}}
"""


def _box_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _find_text_for_crop(axis_label_texts: dict, crop_path: str) -> str | None:
    crop_name = os.path.basename(crop_path).replace("\\", "/")
    for path, text in axis_label_texts.items():
        if os.path.basename(path.replace("\\", "/")) == crop_name:
            cleaned = str(text).strip()
            return cleaned or None
    return None


def _best_text_for_kind(
    label_coordinates: dict, axis_label_texts: dict, kind: str
) -> str | None:
    matches = [
        (path, box)
        for path, box in label_coordinates.items()
        if f"cropped_{kind}_" in path.replace("\\", "/")
    ]
    if not matches:
        return None

    path, _ = max(matches, key=lambda item: item[1][4])
    return _find_text_for_crop(axis_label_texts, path)


def _axis_ticks(coord_map: dict, axis_label_texts: dict) -> list[dict]:
    ticks = []
    for path, data in coord_map.items():
        ticks.append(
            {
                "text": _find_text_for_crop(axis_label_texts, path),
                "value": data["val"],
                "bbox": data["coord"],
            }
        )
    return ticks


def _legend_names(
    label_coordinates: dict, axis_label_texts: dict, count: int
) -> list[str]:
    labels = [
        (path, box)
        for path, box in label_coordinates.items()
        if "cropped_legend_label_" in path.replace("\\", "/")
    ]
    labels = sorted(labels, key=lambda item: (_box_center(item[1])[1], _box_center(item[1])[0]))

    names = []
    for path, _ in labels:
        text = _find_text_for_crop(axis_label_texts, path)
        if text:
            names.append(text)

    while len(names) < count:
        names.append(f"line_{len(names) + 1}")

    unique_names = []
    seen = {}
    for name in names[:count]:
        seen[name] = seen.get(name, 0) + 1
        unique_names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    return unique_names


def _sample_color_from_box(image, box: list[float]):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    pixels = image[y1:y2, x1:x2].reshape(-1, 3)
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mask = hsv[:, 1] > 20
    if mask.sum() == 0:
        return None
    return np.median(pixels[mask], axis=0)


def _sample_color_left_of_label(image, label_box: list[float]):
    height, width = image.shape[:2]
    x1, y1, _, y2 = [int(round(v)) for v in label_box[:4]]
    sample_box = [
        max(0, x1 - 70),
        max(0, y1 - 4),
        min(width, x1 - 8),
        min(height, y2 + 4),
        1.0,
    ]
    return _sample_color_from_box(image, sample_box)


def _sample_color_from_series(image, lineseries: list[dict]):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    colors = []
    step = max(1, len(lineseries) // 250)

    for point in lineseries[::step]:
        x = int(round(point["x"]))
        y = int(round(point["y"]))
        if not (1 <= x < width - 1 and 1 <= y < height - 1):
            continue

        pixels = image[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3)
        hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        mask = hsv[:, 1] > 20
        if mask.any():
            colors.extend(pixels[mask])

    if not colors:
        return None
    return np.median(np.array(colors), axis=0)


def _find_source_image(base_output_dir: str, img: str, input_dir: str | None):
    from pathlib import Path

    candidates = []
    if input_dir:
        candidates.append(Path(input_dir) / img)

    output_path = Path(base_output_dir)
    candidates.extend(
        [
            output_path.parent / "input" / img,
            output_path.parent / f"input_single_{Path(img).stem}" / img,
            output_path.parent / "examples" / "input" / img,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _legend_names_by_color(
    all_lineseries: list,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
    source_image_path: str | None,
) -> list[str] | None:
    if not source_image_path or not bounding_boxes:
        return None

    import cv2
    import numpy as np

    image = cv2.imread(source_image_path)
    if image is None:
        return None

    labels = [
        (path, box, _find_text_for_crop(axis_label_texts, path))
        for path, box in label_coordinates.items()
        if "cropped_legend_label_" in path.replace("\\", "/")
    ]
    labels = [label for label in labels if label[2]]
    if not labels:
        return None

    patches = [
        box for box in bounding_boxes.get("legend_patch", []) if box[4] >= 0.02
    ]
    if not patches:
        return None

    legend_entries = []
    for _, label_box, name in labels:
        color = _sample_color_left_of_label(image, label_box)
        if color is not None:
            legend_entries.append({"name": name, "color": color})
            continue

        label_center = _box_center(label_box)
        candidates = []
        for patch_box in patches:
            patch_center = _box_center(patch_box)
            if patch_center[0] > label_center[0]:
                continue
            y_distance = abs(patch_center[1] - label_center[1])
            x_gap = max(0, label_box[0] - patch_box[2])
            candidates.append((y_distance, x_gap, patch_box))

        if not candidates:
            continue

        _, _, patch_box = min(candidates, key=lambda item: (item[0], item[1]))
        color = _sample_color_from_box(image, patch_box)
        if color is not None:
            legend_entries.append({"name": name, "color": color})

    if not legend_entries:
        return None

    series_colors = [_sample_color_from_series(image, series) for series in all_lineseries]
    if any(color is None for color in series_colors):
        return None

    costs = np.array(
        [
            [float(np.linalg.norm(series_color - entry["color"])) for entry in legend_entries]
            for series_color in series_colors
        ]
    )

    try:
        from scipy.optimize import linear_sum_assignment

        row_indices, col_indices = linear_sum_assignment(costs)
        assigned = {row: col for row, col in zip(row_indices, col_indices)}
    except Exception:
        assigned = {}
        unused = set(range(len(legend_entries)))
        for row in range(len(series_colors)):
            col = min(unused, key=lambda idx: costs[row, idx])
            assigned[row] = col
            unused.remove(col)
            if not unused:
                break

    names = []
    fallback_names = _legend_names(label_coordinates, axis_label_texts, len(all_lineseries))
    for index in range(len(all_lineseries)):
        if index in assigned:
            names.append(legend_entries[assigned[index]]["name"])
        else:
            names.append(fallback_names[index])

    unique_names = []
    seen = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique_names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    return unique_names


def convert_data_points(
    conversions,
    base_output_dir: str,
    img: str,
    label_coordinates: dict,
    axis_label_texts: dict,
    coord_val_map: dict,
    bounding_boxes: dict | None = None,
    input_dir: str | None = None,
):
    print("Converting data points now...")
    # Load the coordinates and line series data

    with open(f"{base_output_dir}/{img}/lineformer/coordinates.json", "r", encoding="utf-8") as f:
        all_lineseries = json.load(f)

    def convertx(x):
        return x * conversions["x"]["slope"] + conversions["x"]["intercept"]

    def converty(y):
        return y * conversions["y"]["slope"] + conversions["y"]["intercept"]

    def sample_points(points: list[dict], max_points: int = 30) -> list[dict]:
        if len(points) <= max_points:
            return points

        last_index = len(points) - 1
        indexes = [
            round(index * last_index / (max_points - 1))
            for index in range(max_points)
        ]
        return [points[index] for index in indexes]

    source_image_path = _find_source_image(base_output_dir, img, input_dir)
    line_names = _legend_names_by_color(
        all_lineseries=all_lineseries,
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        bounding_boxes=bounding_boxes or {},
        source_image_path=source_image_path,
    ) or _legend_names(
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        count=len(all_lineseries),
    )
    lines = {}

    # Loop over all line series
    for series_index, lineseries in enumerate(all_lineseries):
        converted_points = [
            {"x": convertx(point["x"]), "y": converty(point["y"])}
            for point in lineseries
        ]
        converted_points = sorted(converted_points, key=lambda point: point["x"])

        lines[line_names[series_index]] = sample_points(converted_points)

    converted_data = {
        "title": _best_text_for_kind(
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            kind="chart_title",
        ),
        "x_axis": {
            "label": _best_text_for_kind(
                label_coordinates=label_coordinates,
                axis_label_texts=axis_label_texts,
                kind="x_title",
            ),
            "ticks": _axis_ticks(coord_val_map["xs"], axis_label_texts),
        },
        "y_axis": {
            "label": _best_text_for_kind(
                label_coordinates=label_coordinates,
                axis_label_texts=axis_label_texts,
                kind="y_title",
            ),
            "ticks": _axis_ticks(coord_val_map["ys"], axis_label_texts),
        },
        "lines": lines,
    }

    # Save the converted line series to a JSON file
    dest_folder = f"{base_output_dir}/{img}/converted_datapoints"

    os.makedirs(
        dest_folder,
        exist_ok=True,
    )
    json_filename = f"{dest_folder}/data.json"
    with open(json_filename, "w", encoding="utf-8") as json_file:
        json.dump(converted_data, json_file, indent=4, ensure_ascii=False)

    plot_filename = f"{dest_folder}/plot.png"
    if os.path.exists(plot_filename):
        os.remove(plot_filename)


def correct_coordinates(base_output_dir: str, img: str, input_dir: str | None = None):
    """
    Correct pixel coordinates to actual data values.
    
    Args:
        base_output_dir: Base output directory containing the image output folders.
                        For local: this is the output_dir directly
                        For modal: this is /data/{run_id}/output
        img: Image filename
    """
    print("\tCorrecting coordinates for:", base_output_dir, img)

    with open(
        f"{base_output_dir}/{img}/chartdete/label_coordinates.json", "r", encoding="utf-8"
    ) as f:
        label_coordinates = json.load(f)

    with open(f"{base_output_dir}/{img}/axis_label_texts.json", "r", encoding="utf-8") as f:
        axis_label_texts = json.load(f)

    bounding_boxes = {}
    bounding_boxes_path = f"{base_output_dir}/{img}/chartdete/bounding_boxes.json"
    if os.path.exists(bounding_boxes_path):
        with open(bounding_boxes_path, "r", encoding="utf-8") as f:
            bounding_boxes = json.load(f)

    try:
        coord_val_map = sort_and_check_labels(
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            img_key=img,
        )

        conversions = calc_conversion(coord_val_map)
        convert_data_points(
            conversions=conversions,
            base_output_dir=base_output_dir,
            img=img,
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            coord_val_map=coord_val_map,
            bounding_boxes=bounding_boxes,
            input_dir=input_dir,
        )
    except Exception as e:
        print(f"\tCorrecting coordinates of {img} did not work!")
        print(e)
