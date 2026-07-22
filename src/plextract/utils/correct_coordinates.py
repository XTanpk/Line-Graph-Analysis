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
import math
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
    label_coordinates: dict,
    axis_label_texts: dict,
    img_key: str,
    axis_mode: str = "auto",
    scientific_exponent_hints: dict[str, int] | None = None,
    scientific_value_hints: dict[str, float] | None = None,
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
    if axis_mode not in {"auto", "single", "dual"}:
        raise ValueError("axis_mode must be 'auto', 'single', or 'dual'")

    def scientific_components(value: str):
        normalized = (
            str(value)
            .strip()
            .replace(",", ".")
            .replace("×", "x")
            .replace("X", "x")
            .replace("−", "-")
        )
        match = re.search(
            r"([+-]?\d+(?:\.\d+)?)\s*[x*]\s*10\s*(?:\^\s*)?\{?\s*([+-]?\d+)?",
            normalized,
        )
        if not match:
            return None
        exponent_text = match.group(2)
        exponent = int(exponent_text) if exponent_text else None
        return float(match.group(1)), exponent, exponent_text

    def infer_scientific_anchor(kind: str) -> int | None:
        hint_key = "x" if kind == "xlabel" else "y"
        if scientific_exponent_hints and hint_key in scientific_exponent_hints:
            return int(scientific_exponent_hints[hint_key])
        exponents = []
        for key, value in axis_label_texts.items():
            if kind not in key:
                continue
            components = scientific_components(value)
            if components and components[1] is not None:
                exponent = components[1]
                digit_count = len(str(abs(exponent)))
                exponents.append((exponent, digit_count))
        if not exponents:
            return None
        counts = {}
        for exponent, digit_count in exponents:
            counts[(exponent, digit_count)] = counts.get((exponent, digit_count), 0) + 1
        exponent, _ = max(
            counts,
            key=lambda item: (item[1], counts[item], abs(item[0])),
        )
        return exponent

    scientific_anchors = {
        "xlabel": infer_scientific_anchor("xlabel"),
        "ylabel": infer_scientific_anchor("ylabel"),
    }

    def axis_value_candidates(key: str, value: str) -> list[tuple[float, float]]:
        text = str(value).strip().replace(",", ".")
        axis_kind = "xlabel" if "xlabel" in key else "ylabel"
        scientific = scientific_components(text)
        if scientific:
            mantissa, exponent, _ = scientific
            candidates = []

            def add_scientific(candidate: float, penalty: float) -> None:
                if not any(
                    abs(candidate - existing) <= max(1e-300, abs(candidate) * 1e-12)
                    for existing, _ in candidates
                ):
                    candidates.append((candidate, penalty))

            anchor = scientific_anchors[axis_kind]
            if exponent is not None:
                mismatch_penalty = 0.0 if anchor is None or exponent == anchor else 0.4
                add_scientific(mantissa * (10.0**exponent), mismatch_penalty)
            if anchor is not None:
                anchor_penalty = 0.05 if exponent is not None else 0.08
                add_scientific(mantissa * (10.0**anchor), anchor_penalty)
                if abs(mantissa) >= 2.0:
                    add_scientific(mantissa * (10.0 ** (anchor - 1)), 0.08)
                if abs(mantissa) < 2.0:
                    add_scientific(mantissa * (10.0 ** (anchor + 1)), 0.08)
            if not candidates:
                add_scientific(mantissa, 0.3)
            return candidates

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

        # Percent signs are often read as 9/90 on chart ticks: 40% -> 409 or 4090.
        if "xlabel" in key:
            percent_like = False
            if re.fullmatch(r"\d{4}", unsigned) and unsigned.endswith("90"):
                percent_like = True
                add(sign * float(unsigned[:-2]), 0.05)
            elif re.fullmatch(r"\d{3}", unsigned) and unsigned.endswith("9"):
                percent_like = True
                add(sign * float(unsigned[:-1]), 0.05)
            elif re.fullmatch(r"0?90", unsigned):
                percent_like = True
                add(sign * 10.0, 0.05)
            if percent_like:
                raw_value = float(text)
                candidates = [
                    (candidate, max(penalty, 0.5) if abs(candidate - raw_value) < 1e-9 else penalty)
                    for candidate, penalty in candidates
                ]

        if "ylabel" in key:
            if unsigned == "0":
                for decimal_candidate in range(1, 10):
                    add(sign * (decimal_candidate / 10.0), 0.2)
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
            hint_key = "x" if "xlabel" in items[0][0] else "y"
            value_hint = (scientific_value_hints or {}).get(hint_key)
            if value_hint and value_hint > 0:
                nonzero_values = sorted(abs(value) for value in values if value != 0)
                if nonzero_values:
                    median_value = nonzero_values[len(nonzero_values) // 2]
                    penalty += abs(math.log10(median_value / value_hint))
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

    ocr_values = {}
    for key, value in axis_label_texts.items():
        if ("xlabel" not in key and "ylabel" not in key) or key not in label_coordinates:
            continue
        try:
            ocr_values[key] = axis_value_candidates(key, value)
        except (TypeError, ValueError):
            continue

    yvalues = {k: v for k, v in ocr_values.items() if "ylabel" in k}
    xvalues = {k: v for k, v in ocr_values.items() if "xlabel" in k}

    x_coords = {k: label_coordinates[k] for k, v in xvalues.items()}

    plot_area = label_coordinates.get("plot_area")
    left_yvalues = {}
    right_yvalues = {}
    middle_yvalues = {}
    for key, candidates in yvalues.items():
        box = label_coordinates[key]
        center_x = (box[0] + box[2]) / 2
        if "ylabels_right" in key.replace("\\", "/"):
            right_yvalues[key] = candidates
        elif plot_area and center_x > plot_area[2] + 2:
            right_yvalues[key] = candidates
        elif plot_area and center_x < plot_area[0] + 2:
            left_yvalues[key] = candidates
        else:
            middle_yvalues[key] = candidates

    if len(left_yvalues) < 2:
        left_yvalues.update(middle_yvalues)
    detected_dual = len(left_yvalues) >= 3 and len(right_yvalues) >= 3
    effective_axis_mode = "dual" if axis_mode == "dual" or (
        axis_mode == "auto" and detected_dual
    ) else "single"
    if effective_axis_mode == "dual" and (
        len(left_yvalues) < 2 or len(right_yvalues) < 2
    ):
        raise ValueError(
            f"Dual-axis mode needs at least two readable ticks per side for {img_key}"
        )

    selected_left_yvalues = left_yvalues
    if effective_axis_mode == "single" and len(selected_left_yvalues) < 2:
        selected_left_yvalues = yvalues

    print("Sorting coordinates...")
    # Sort the y and x coordinates
    sorted_left_y_coords = sorted(
        ((key, label_coordinates[key]) for key in selected_left_yvalues),
        key=lambda item: item[1][1],
        reverse=True,
    )  # reverse=True as y direction is top to bottom
    sorted_right_y_coords = sorted(
        ((key, label_coordinates[key]) for key in right_yvalues),
        key=lambda item: item[1][1],
        reverse=True,
    )
    sorted_x_coords = sorted(x_coords.items(), key=lambda item: item[1][0])

    sorted_x_items = [(key, coord, xvalues[key]) for key, coord in sorted_x_coords]
    sorted_left_y_items = [
        (key, coord, selected_left_yvalues[key])
        for key, coord in sorted_left_y_coords
    ]
    sorted_right_y_items = [
        (key, coord, right_yvalues[key]) for key, coord in sorted_right_y_coords
    ]

    xaggr = dict(choose_axis_values(sorted_x_items))
    left_yaggr = dict(choose_axis_values(sorted_left_y_items))

    result = {
        "axis_mode": effective_axis_mode,
        "xs": xaggr,
        "ys": left_yaggr,
        "ys_left": left_yaggr,
    }
    if effective_axis_mode == "dual":
        result["ys_right"] = dict(choose_axis_values(sorted_right_y_items))
    return result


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
    ypix2val = get_best_fit(
        coord_val_map.get("ys_left", coord_val_map["ys"]), direction="y"
    )

    result = {
        "axis_mode": coord_val_map.get("axis_mode", "single"),
        "x": xpix2val,
        "y": ypix2val,
    }
    if "ys_right" in coord_val_map:
        result["axis_mode"] = "dual"
        result["y_right"] = get_best_fit(coord_val_map["ys_right"], direction="y")
    return result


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

    path, box = max(matches, key=lambda item: item[1][4])
    text = _find_text_for_crop(axis_label_texts, path)
    if kind == "chart_title" and text and box[4] < 0.1:
        meaningful = re.findall(r"[A-Za-z\u4e00-\u9fff]", text)
        if len(meaningful) < 3:
            return None
    return text


def _best_y_title_for_side(
    label_coordinates: dict,
    axis_label_texts: dict,
    side: str,
) -> str | None:
    plot_area = label_coordinates.get("plot_area")
    matches = []
    for path, box in label_coordinates.items():
        normalized = path.replace("\\", "/")
        if "cropped_y_title_" not in normalized:
            continue
        explicit_right = "cropped_y_title_right_" in normalized
        center_x = _box_center(box)[0]
        geometrically_right = bool(plot_area and center_x > plot_area[2] + 2)
        is_right = explicit_right or geometrically_right
        if (side == "right") == is_right:
            matches.append((path, box))

    if not matches:
        return None
    path, _ = max(matches, key=lambda item: item[1][4])
    return _find_text_for_crop(axis_label_texts, path)


def _normalize_tick_text(path: str, text: str | None, value: float) -> str | None:
    if text is None:
        return None

    if "xlabel" in path:
        raw = str(text).strip().replace(" ", "")
        numeric = re.sub(r"[^0-9.+-]", "", raw.replace(",", "."))
        looks_like_percent = "%" in raw or (
            numeric.isdigit()
            and (
                (len(numeric) == 4 and numeric.endswith("90"))
                or (len(numeric) == 3 and numeric.endswith("9"))
                or re.fullmatch(r"0?90", numeric)
            )
        )
        if looks_like_percent and 0 <= value <= 100:
            display_value = int(value) if float(value).is_integer() else value
            return f"{display_value}%"

    if "ylabel" in path:
        raw = str(text).strip()
        if raw in {"0", "O", "o"} and value != 0:
            return f"{value:g}"

    return text


def _axis_ticks(coord_map: dict, axis_label_texts: dict) -> list[dict]:
    ticks = []
    for path, data in coord_map.items():
        text = _find_text_for_crop(axis_label_texts, path)
        ticks.append(
            {
                "text": _normalize_tick_text(path, text, data["val"]),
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
            text = _normalize_legend_name(text)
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


def _actual_legend_name_count(label_coordinates: dict, axis_label_texts: dict) -> int:
    count = 0
    for path in label_coordinates:
        if "cropped_legend_label_" not in path.replace("\\", "/"):
            continue
        text = _find_text_for_crop(axis_label_texts, path)
        if text and _normalize_legend_name(text):
            count += 1
    return count


def _dedupe_names(names: list[str]) -> list[str]:
    unique_names = []
    seen = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique_names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return unique_names


def _normalize_legend_name(name: str) -> str | None:
    cleaned = str(name).strip()
    if cleaned in {"组别", "类别", "图例", "Legend", "legend"}:
        return None

    cleaned = re.sub(r"\b([A-Z]{2,})([a-z]{2,})\b", r"\1 \2", cleaned)
    return cleaned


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
        mask = hsv[:, 2] < 245
    if mask.sum() == 0:
        return None
    return np.median(pixels[mask], axis=0)


def _sample_marker_color_from_box(image, box: list[float]):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    half_width = max(2, int(round((x2 - x1) * 0.16)))
    half_height = max(2, int(round((y2 - y1) * 0.25)))
    crop = image[
        max(y1, center_y - half_height) : min(y2, center_y + half_height + 1),
        max(x1, center_x - half_width) : min(x2, center_x + half_width + 1),
    ]
    if crop.size == 0:
        return None

    pixels = crop.reshape(-1, 3)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    non_background = hsv[:, 2] < 248
    if non_background.any():
        pixels = pixels[non_background]
    if len(pixels) == 0:
        return None
    return np.median(pixels, axis=0)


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
        if not mask.any():
            mask = hsv[:, 2] < 245
        if mask.any():
            colors.extend(pixels[mask])

    if not colors:
        return None
    return np.median(np.array(colors), axis=0)


def _sample_axis_color(
    image,
    label_coordinates: dict,
    side: str,
):
    import numpy as np

    plot_area = label_coordinates.get("plot_area")
    colors = []
    for path, box in label_coordinates.items():
        normalized = path.replace("\\", "/")
        if "cropped_ylabels_" not in normalized:
            continue
        explicit_right = "cropped_ylabels_right_" in normalized
        geometrically_right = bool(plot_area and _box_center(box)[0] > plot_area[2] + 2)
        is_right = explicit_right or geometrically_right
        if (side == "right") != is_right:
            continue
        color = _sample_color_from_box(image, box)
        if color is not None:
            colors.append(color)
    if not colors:
        return None
    return np.median(np.asarray(colors), axis=0)


def _assign_series_y_axes(
    all_lineseries: list,
    line_names: list[str],
    label_coordinates: dict,
    source_image_path: str | None,
    axis_mode: str,
    line_axis_overrides: dict[str, str] | None,
) -> tuple[list[str], list[dict]]:
    if axis_mode != "dual":
        return ["left"] * len(all_lineseries), []

    overrides = line_axis_overrides or {}
    invalid = {name: side for name, side in overrides.items() if side not in {"left", "right"}}
    if invalid:
        raise ValueError("line_axis_overrides values must be 'left' or 'right'")

    assignments = [overrides.get(name) for name in line_names]
    warnings = []
    unresolved = [index for index, side in enumerate(assignments) if side is None]
    if not unresolved:
        return assignments, warnings

    image = None
    if source_image_path:
        import cv2

        image = cv2.imread(source_image_path)
    if image is not None:
        import numpy as np

        left_color = _sample_axis_color(image, label_coordinates, "left")
        right_color = _sample_axis_color(image, label_coordinates, "right")
        if left_color is not None and right_color is not None:
            axis_color_distance = float(np.linalg.norm(left_color - right_color))
            for index in unresolved:
                series_color = _sample_color_from_series(image, all_lineseries[index])
                if series_color is None or axis_color_distance < 20.0:
                    continue
                left_distance = float(np.linalg.norm(series_color - left_color))
                right_distance = float(np.linalg.norm(series_color - right_color))
                if abs(left_distance - right_distance) >= 10.0:
                    assignments[index] = (
                        "left" if left_distance < right_distance else "right"
                    )

    for index, side in enumerate(assignments):
        if side is None:
            assignments[index] = "left"
            warnings.append(
                {
                    "type": "ambiguous_y_axis_assignment",
                    "line": line_names[index],
                    "defaulted_to": "left",
                }
            )

    unknown_overrides = sorted(set(overrides) - set(line_names))
    if unknown_overrides:
        warnings.append(
            {"type": "unused_line_axis_overrides", "lines": unknown_overrides}
        )
    return assignments, warnings


def _marker_evidence_costs(
    image,
    all_lineseries: list,
    legend_entries: list[dict],
    bounding_boxes: dict,
):
    import cv2
    import numpy as np

    if not all_lineseries or not legend_entries:
        return None
    marker_colors = [entry.get("marker_color") for entry in legend_entries]
    if any(color is None for color in marker_colors):
        return None

    height, width = image.shape[:2]
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype("float32")
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    thickness = max(7, min(17, int(round(min(height, width) * 0.025))))
    legend_areas = [
        box for box in bounding_boxes.get("legend_area", []) if box[4] >= 0.25
    ]

    series_masks = []
    for series in all_lineseries:
        if len(series) < 2:
            return None
        points = np.array(
            [[int(round(point["x"])), int(round(point["y"]))] for point in series],
            dtype=np.int32,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.polylines(mask, [points], False, 255, thickness)
        for area in legend_areas:
            x1, y1, x2, y2 = [int(round(value)) for value in area[:4]]
            mask[max(0, y1) : min(height, y2 + 1), max(0, x1) : min(width, x2 + 1)] = 0
        series_masks.append(mask > 0)

    scores = np.zeros((len(all_lineseries), len(legend_entries)), dtype=float)
    non_background = hsv_image[:, :, 2] < 250
    for legend_index, marker_color in enumerate(marker_colors):
        target_lab = cv2.cvtColor(
            np.uint8([[marker_color]]), cv2.COLOR_BGR2LAB
        ).astype("float32")[0, 0]
        distance = np.linalg.norm(lab_image - target_lab, axis=2)
        color_match = (distance < 16.0) & non_background
        for series_index, series_mask in enumerate(series_masks):
            scores[series_index, legend_index] = np.count_nonzero(
                series_mask & color_match
            )

    try:
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(-scores)
    except Exception:
        return None
    matched_scores = scores[rows, columns]
    if len(matched_scores) == 0 or np.min(matched_scores) < 3:
        return None
    return -scores


def _legend_entries_from_image(
    image,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
) -> list[dict]:
    labels = [
        (path, box, _find_text_for_crop(axis_label_texts, path))
        for path, box in label_coordinates.items()
        if "cropped_legend_label_" in path.replace("\\", "/")
    ]
    labels = [label for label in labels if label[2]]
    if not labels:
        return []

    legend_areas = [
        box for box in bounding_boxes.get("legend_area", []) if box[4] >= 0.25
    ]
    patches = [
        box for box in bounding_boxes.get("legend_patch", []) if box[4] >= 0.2
    ]
    has_legend_structure = bool(legend_areas or patches)
    unused_patches = set(range(len(patches)))
    legend_entries = []
    for _, label_box, name in labels:
        name = _normalize_legend_name(name)
        if not name:
            continue

        label_center = _box_center(label_box)
        inside_area = any(
            area[0] <= label_center[0] <= area[2]
            and area[1] <= label_center[1] <= area[3]
            for area in legend_areas
        )
        candidates = []
        for patch_index in unused_patches:
            patch_box = patches[patch_index]
            patch_center = _box_center(patch_box)
            label_height = max(1.0, label_box[3] - label_box[1])
            patch_height = max(1.0, patch_box[3] - patch_box[1])
            y_distance = abs(patch_center[1] - label_center[1])
            x_gap = label_box[0] - patch_box[2]
            if y_distance > max(label_height, patch_height) * 0.8:
                continue
            if not -10 <= x_gap <= max(90.0, (label_box[2] - label_box[0]) * 0.75):
                continue
            candidates.append((y_distance, abs(x_gap), patch_index))

        if has_legend_structure and not inside_area and not candidates:
            continue

        color = None
        marker_color = None
        patch_box = None
        if candidates:
            _, _, patch_index = min(candidates, key=lambda item: (item[0], item[1]))
            unused_patches.remove(patch_index)
            patch_box = patches[patch_index]
            color = _sample_color_from_box(image, patch_box)
            marker_color = _sample_marker_color_from_box(image, patch_box)
        if color is None and inside_area:
            color = _sample_color_left_of_label(image, label_box)
        if color is None and not has_legend_structure:
            color = _sample_color_left_of_label(image, label_box)

        if color is not None:
            legend_entries.append({
                "name": name,
                "color": color,
                "marker_color": marker_color if marker_color is not None else color,
                "box": label_box,
                "patch_box": patch_box,
            })

    return legend_entries


def _legend_marker_template(image, patch_box: list[float]):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(value)) for value in patch_box[:4]]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    patch = image[y1:y2, x1:x2]
    if patch.size == 0 or min(patch.shape[:2]) < 8:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    nonwhite = hsv[:, :, 2] < 245
    if nonwhite.any() and float(np.percentile(hsv[:, :, 1][nonwhite], 95)) > 40:
        return None

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    patch_height, patch_width = gray.shape
    window_width = min(patch_height | 1, patch_width)
    half_width = window_width // 2
    if patch_width <= window_width:
        center_x = patch_width // 2
    else:
        center_x = max(
            range(half_width, patch_width - half_width),
            key=lambda x: int(
                dark[:, x - half_width : x + half_width + 1].sum()
            ),
        )
    template_size = max(7, int(round(patch_height * 0.8)))
    if template_size % 2 == 0:
        template_size += 1
    template_half = template_size // 2
    center_y = patch_height // 2
    left = max(0, center_x - template_half)
    right = min(patch_width, center_x + template_half + 1)
    top = max(0, center_y - template_half)
    bottom = min(patch_height, center_y + template_half + 1)
    template = gray[top:bottom, left:right]
    template_dark = dark[top:bottom, left:right]
    if template.size == 0:
        return None

    center_y1 = max(0, int(round(template.shape[0] * 0.25)))
    center_y2 = min(template.shape[0], int(round(template.shape[0] * 0.75)))
    center_x1 = max(0, int(round(template.shape[1] * 0.25)))
    center_x2 = min(template.shape[1], int(round(template.shape[1] * 0.75)))
    interior = template_dark[center_y1:center_y2, center_x1:center_x2]
    fill_ratio = float(np.mean(interior > 0)) if interior.size else 0.0
    return {
        "image": template,
        "fill_ratio": fill_ratio,
        "size": max(template.shape),
    }


def _marker_template_candidates(
    gray_image,
    plot_area: list[float],
    template,
    excluded_areas: list[list[float]],
    threshold: float = 0.65,
) -> list[dict]:
    import cv2

    image_height, image_width = gray_image.shape[:2]
    plot_x1, plot_y1, plot_x2, plot_y2 = [
        int(round(value)) for value in plot_area[:4]
    ]
    plot_x1, plot_x2 = max(0, plot_x1), min(image_width, plot_x2)
    plot_y1, plot_y2 = max(0, plot_y1), min(image_height, plot_y2)
    plot = gray_image[plot_y1:plot_y2, plot_x1:plot_x2]
    candidates = []

    for scale in (0.9, 1.0, 1.1):
        if scale == 1.0:
            scaled_template = template
        else:
            scaled_template = cv2.resize(
                template,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
        template_height, template_width = scaled_template.shape[:2]
        if (
            template_height >= plot.shape[0]
            or template_width >= plot.shape[1]
            or min(template_height, template_width) < 6
        ):
            continue

        scores = cv2.matchTemplate(
            plot, scaled_template, cv2.TM_CCOEFF_NORMED
        )
        suppression_radius = max(template_height, template_width)
        for _ in range(80):
            _, max_score, _, location = cv2.minMaxLoc(scores)
            if max_score < threshold:
                break
            local_x, local_y = location
            center_x = plot_x1 + local_x + template_width / 2
            center_y = plot_y1 + local_y + template_height / 2
            scores[
                max(0, local_y - suppression_radius) : min(
                    scores.shape[0], local_y + suppression_radius + 1
                ),
                max(0, local_x - suppression_radius) : min(
                    scores.shape[1], local_x + suppression_radius + 1
                ),
            ] = -1

            margin = max(template_height, template_width) * 0.45
            if not (
                plot_x1 + margin <= center_x <= plot_x2 - margin
                and plot_y1 + margin <= center_y <= plot_y2 - margin
            ):
                continue
            if any(
                area[0] - margin <= center_x <= area[2] + margin
                and area[1] - margin <= center_y <= area[3] + margin
                for area in excluded_areas
            ):
                continue
            candidates.append(
                {"x": center_x, "y": center_y, "score": float(max_score)}
            )
    return candidates


def _marker_driven_monochrome_series(
    image,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
):
    import cv2

    plot_area = label_coordinates.get("plot_area")
    if not plot_area:
        return None
    entries = _legend_entries_from_image(
        image=image,
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        bounding_boxes=bounding_boxes,
    )
    if len(entries) < 2 or any(entry.get("patch_box") is None for entry in entries):
        return None

    templates = [
        _legend_marker_template(image, entry["patch_box"]) for entry in entries
    ]
    if any(template is None for template in templates):
        return None
    fill_ratios = [template["fill_ratio"] for template in templates]
    if max(fill_ratios) - min(fill_ratios) < 0.18:
        return None

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    excluded_areas = [
        area for area in bounding_boxes.get("legend_area", []) if area[4] >= 0.25
    ]
    all_candidates = []
    for template_index, template in enumerate(templates):
        for candidate in _marker_template_candidates(
            gray_image=gray_image,
            plot_area=plot_area,
            template=template["image"],
            excluded_areas=excluded_areas,
        ):
            candidate["template_index"] = template_index
            candidate["marker_size"] = template["size"]
            all_candidates.append(candidate)

    accepted = []
    for candidate in sorted(
        all_candidates, key=lambda item: item["score"], reverse=True
    ):
        if any(
            (candidate["x"] - existing["x"]) ** 2
            + (candidate["y"] - existing["y"]) ** 2
            <= (max(candidate["marker_size"], existing["marker_size"]) * 1.15)
            ** 2
            for existing in accepted
        ):
            continue
        accepted.append(candidate)

    series = []
    for template_index in range(len(templates)):
        points = sorted(
            [
                {"x": candidate["x"], "y": candidate["y"]}
                for candidate in accepted
                if candidate["template_index"] == template_index
            ],
            key=lambda point: point["x"],
        )
        deduplicated = []
        minimum_x_gap = templates[template_index]["size"] * 0.65
        for point in points:
            if deduplicated and point["x"] - deduplicated[-1]["x"] < minimum_x_gap:
                continue
            deduplicated.append(point)
        if len(deduplicated) < 2:
            return None
        series.append(deduplicated)

    names = _dedupe_names([entry["name"] for entry in entries])
    return (
        series,
        names,
        {
            "type": "marker_driven_monochrome_extraction",
            "observed_point_counts": {
                name: len(points) for name, points in zip(names, series)
            },
        },
    )


def _trace_series_by_color(image, plot_area: list[float], color) -> list[dict] | None:
    import cv2
    import numpy as np

    x1, y1, x2, y2 = [int(round(value)) for value in plot_area[:4]]
    height, width = image.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype("float32")
    target = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2LAB).astype("float32")[0, 0]
    distance = np.linalg.norm(lab - target, axis=2)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    target_hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2HSV)[0, 0]
    # Colored lines can use a looser Lab threshold; gray/black lines need a tighter
    # threshold to avoid swallowing gridlines and axes.
    threshold = 34.0 if target_hsv[1] >= 35 else 22.0
    mask = distance <= threshold

    if target_hsv[1] >= 35:
        mask &= hsv[:, :, 1] >= max(25, int(target_hsv[1]) // 3)
    else:
        mask &= hsv[:, :, 2] <= 245

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask.astype("uint8") * 255, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    points = []
    for local_x in range(mask.shape[1]):
        ys = np.where(mask[:, local_x] > 0)[0]
        if len(ys) == 0:
            continue
        # Median is robust to antialiasing thickness and markers.
        local_y = int(round(float(np.median(ys))))
        points.append({"x": x1 + local_x, "y": y1 + local_y})

    plot_width = x2 - x1
    if len(points) < max(30, int(plot_width * 0.45)):
        return None

    local_xs = [point["x"] - x1 for point in points]
    gaps = [
        right - left
        for left, right in zip(local_xs, local_xs[1:])
    ]
    if gaps and max(gaps) > max(35, int(plot_width * 0.18)):
        return None

    return points


def _looks_like_existing_series(candidate: list[dict], existing_series: list) -> bool:
    import numpy as np

    if not candidate:
        return False

    candidate_points = sorted(candidate, key=lambda point: point["x"])
    candidate_x = np.array([point["x"] for point in candidate_points], dtype=float)
    candidate_y = np.array([point["y"] for point in candidate_points], dtype=float)
    if len(candidate_x) < 2:
        return False

    for series in existing_series:
        if len(series) < 2:
            continue
        series_points = sorted(series, key=lambda point: point["x"])
        series_x = np.array([point["x"] for point in series_points], dtype=float)
        series_y = np.array([point["y"] for point in series_points], dtype=float)
        overlap_left = max(candidate_x[0], series_x[0])
        overlap_right = min(candidate_x[-1], series_x[-1])
        if overlap_right <= overlap_left:
            continue

        mask = (candidate_x >= overlap_left) & (candidate_x <= overlap_right)
        if mask.sum() < max(20, len(candidate_x) * 0.25):
            continue

        interpolated_y = np.interp(candidate_x[mask], series_x, series_y)
        median_distance = float(np.median(np.abs(candidate_y[mask] - interpolated_y)))
        if median_distance <= 8.0:
            return True

    return False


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


def _legend_assignments_by_color(
    all_lineseries: list,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
    source_image_path: str | None,
) -> list[tuple[int, str]] | None:
    if not source_image_path or not bounding_boxes:
        return None

    import cv2
    import numpy as np

    image = cv2.imread(source_image_path)
    if image is None:
        return None

    legend_entries = _legend_entries_from_image(
        image=image,
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        bounding_boxes=bounding_boxes,
    )
    if not legend_entries:
        return None

    series_colors = [_sample_color_from_series(image, series) for series in all_lineseries]
    if any(color is None for color in series_colors):
        return None

    costs = _marker_evidence_costs(
        image=image,
        all_lineseries=all_lineseries,
        legend_entries=legend_entries,
        bounding_boxes=bounding_boxes,
    )
    if costs is None:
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

    assignments = [
        (index, legend_entries[assigned[index]]["name"])
        for index in sorted(assigned)
        if index in assigned
    ]
    if not assignments:
        return None

    unique_names = []
    seen = {}
    for _, name in assignments:
        seen[name] = seen.get(name, 0) + 1
        unique_names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    return [
        (series_index, name)
        for (series_index, _), name in zip(assignments, unique_names)
    ]


def _legend_names_by_color(
    all_lineseries: list,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
    source_image_path: str | None,
) -> list[str] | None:
    assignments = _legend_assignments_by_color(
        all_lineseries=all_lineseries,
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        bounding_boxes=bounding_boxes,
        source_image_path=source_image_path,
    )
    if assignments is None:
        return None
    names_by_index = {index: name for index, name in assignments}
    fallback_names = _legend_names(label_coordinates, axis_label_texts, len(all_lineseries))
    return _dedupe_names([
        names_by_index.get(index, fallback_names[index])
        for index in range(len(all_lineseries))
    ])


def _coordinate_lines_with_legends(
    all_lineseries: list,
    label_coordinates: dict,
    axis_label_texts: dict,
    bounding_boxes: dict,
    source_image_path: str | None,
) -> tuple[list, list[str], list[dict]]:
    fallback_names = _legend_names(label_coordinates, axis_label_texts, len(all_lineseries))
    warnings = []
    if not source_image_path or not bounding_boxes:
        if _actual_legend_name_count(label_coordinates, axis_label_texts) > len(all_lineseries):
            warnings.append({
                "type": "color_matching_unavailable",
                "reason": "source image or bounding boxes unavailable",
            })
        return all_lineseries, fallback_names, warnings

    import cv2
    import numpy as np

    image = cv2.imread(source_image_path)
    if image is None:
        if _actual_legend_name_count(label_coordinates, axis_label_texts) > len(all_lineseries):
            warnings.append({
                "type": "color_matching_unavailable",
                "reason": "source image unreadable",
            })
        return all_lineseries, fallback_names, warnings

    legend_entries = _legend_entries_from_image(
        image=image,
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        bounding_boxes=bounding_boxes,
    )
    if not legend_entries:
        return all_lineseries, fallback_names, warnings

    series_colors = [_sample_color_from_series(image, series) for series in all_lineseries]
    if any(color is None for color in series_colors):
        warnings.append({
            "type": "color_matching_unavailable",
            "reason": "some line colors could not be sampled",
            "legend_count": len(legend_entries),
            "line_count": len(all_lineseries),
        })
        return all_lineseries, fallback_names, warnings

    costs = _marker_evidence_costs(
        image=image,
        all_lineseries=all_lineseries,
        legend_entries=legend_entries,
        bounding_boxes=bounding_boxes,
    )
    if costs is None:
        costs = np.array(
            [
                [float(np.linalg.norm(series_color - entry["color"])) for entry in legend_entries]
                for series_color in series_colors
            ]
        )

    try:
        from scipy.optimize import linear_sum_assignment

        row_indices, col_indices = linear_sum_assignment(costs)
        assignments = list(zip(row_indices.tolist(), col_indices.tolist()))
    except Exception:
        assignments = []
        unused = set(range(len(legend_entries)))
        for row in range(len(series_colors)):
            if not unused:
                break
            col = min(unused, key=lambda idx: costs[row, idx])
            assignments.append((row, col))
            unused.remove(col)

    matched_series = {row for row, _ in assignments}
    matched_legends = {col for _, col in assignments}
    legend_count = len(legend_entries)
    series_count = len(all_lineseries)

    # If LineFormer produced more series than there are real legend entries, keep
    # only the best one-to-one matches. This removes obvious over-segmentation.
    if series_count > legend_count and len(assignments) == legend_count:
        ordered = sorted(assignments, key=lambda item: item[1])
        warnings.append({
            "type": "filtered_extra_lineformer_series",
            "before": series_count,
            "after": legend_count,
        })
        return (
            [all_lineseries[row] for row, _ in ordered],
            _dedupe_names([legend_entries[col]["name"] for _, col in ordered]),
            warnings,
        )

    # If LineFormer missed series, reconstruct the missing legend-colored lines
    # from the plot area. This is deliberately conservative: it only runs when
    # there are more legend entries than detected series and a plot area exists.
    if legend_count > series_count and "plot_area" in label_coordinates:
        warnings.append({
            "type": "legend_count_gt_line_count",
            "legend_count": legend_count,
            "line_count": series_count,
        })
        output_series = list(all_lineseries)
        names_by_index = {row: legend_entries[col]["name"] for row, col in assignments}
        output_names = [
            names_by_index.get(index, fallback_names[index])
            for index in range(len(all_lineseries))
        ]
        recovered_names = []
        for legend_index, entry in enumerate(legend_entries):
            if legend_index in matched_legends:
                continue
            if series_colors:
                closest_existing = min(
                    float(np.linalg.norm(series_color - entry["color"]))
                    for series_color in series_colors
                )
                if closest_existing < 35.0:
                    continue
            traced = _trace_series_by_color(
                image=image,
                plot_area=label_coordinates["plot_area"],
                color=entry["color"],
            )
            if traced and not _looks_like_existing_series(traced, output_series):
                output_series.append(traced)
                output_names.append(entry["name"])
                recovered_names.append(entry["name"])
        if recovered_names:
            warnings.append({
                "type": "recovered_missing_legend_lines",
                "count": len(recovered_names),
                "names": recovered_names,
            })
        if len(output_series) < legend_count:
            warnings.append({
                "type": "missing_legend_lines_unrecovered",
                "expected": legend_count,
                "actual": len(output_series),
            })
        return output_series, _dedupe_names(output_names), warnings

    names_by_index = {row: legend_entries[col]["name"] for row, col in assignments}
    return (
        all_lineseries,
        _dedupe_names(
            [
                names_by_index.get(index, fallback_names[index])
                for index in range(len(all_lineseries))
            ]
        ),
        warnings,
    )


def convert_data_points(
    conversions,
    base_output_dir: str,
    img: str,
    label_coordinates: dict,
    axis_label_texts: dict,
    coord_val_map: dict,
    bounding_boxes: dict | None = None,
    input_dir: str | None = None,
    axis_mode: str = "auto",
    line_axis_overrides: dict[str, str] | None = None,
    source_image_path: str | None = None,
):
    print("Converting data points now...")
    # Load the coordinates and line series data

    with open(f"{base_output_dir}/{img}/lineformer/coordinates.json", "r", encoding="utf-8") as f:
        all_lineseries = json.load(f)

    def convertx(x):
        return x * conversions["x"]["slope"] + conversions["x"]["intercept"]

    if axis_mode not in {"auto", "single", "dual"}:
        raise ValueError("axis_mode must be 'auto', 'single', or 'dual'")
    effective_axis_mode = conversions.get(
        "axis_mode", coord_val_map.get("axis_mode", "single")
    )
    if axis_mode in {"single", "dual"}:
        effective_axis_mode = axis_mode
    if effective_axis_mode == "dual" and "y_right" not in conversions:
        raise ValueError("Dual-axis conversion is missing the right y-axis mapping")

    def converty(y, side="left"):
        conversion = conversions["y_right"] if side == "right" else conversions["y"]
        return y * conversion["slope"] + conversion["intercept"]

    def sample_points(points: list[dict], max_points: int = 30) -> list[dict]:
        if len(points) <= max_points:
            return points

        last_index = len(points) - 1
        indexes = [
            round(index * last_index / (max_points - 1))
            for index in range(max_points)
        ]
        return [points[index] for index in indexes]

    source_image_path = source_image_path or _find_source_image(
        base_output_dir, img, input_dir
    )
    marker_result = None
    if source_image_path and bounding_boxes:
        import cv2

        source_image = cv2.imread(source_image_path)
        if source_image is not None:
            marker_result = _marker_driven_monochrome_series(
                image=source_image,
                label_coordinates=label_coordinates,
                axis_label_texts=axis_label_texts,
                bounding_boxes=bounding_boxes,
            )
    if marker_result is not None:
        all_lineseries, line_names, marker_warning = marker_result
        warnings = [marker_warning]
    else:
        all_lineseries, line_names, warnings = _coordinate_lines_with_legends(
            all_lineseries=all_lineseries,
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            bounding_boxes=bounding_boxes or {},
            source_image_path=source_image_path,
        )
    line_y_axes, axis_warnings = _assign_series_y_axes(
        all_lineseries=all_lineseries,
        line_names=line_names,
        label_coordinates=label_coordinates,
        source_image_path=source_image_path,
        axis_mode=effective_axis_mode,
        line_axis_overrides=line_axis_overrides,
    )
    warnings.extend(axis_warnings)
    lines = {}

    # Loop over all line series
    for series_index, lineseries in enumerate(all_lineseries):
        side = line_y_axes[series_index]
        converted_points = [
            {"x": convertx(point["x"]), "y": converty(point["y"], side)}
            for point in lineseries
        ]
        converted_points = sorted(converted_points, key=lambda point: point["x"])

        lines[line_names[series_index]] = sample_points(converted_points)

    chart_title = _best_text_for_kind(
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        kind="chart_title",
    )

    left_y_axis = {
        "label": _best_y_title_for_side(
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            side="left",
        ),
        "ticks": _axis_ticks(
            coord_val_map.get("ys_left", coord_val_map["ys"]), axis_label_texts
        ),
    }
    converted_data = {
        "chart_title": chart_title,
        "title": chart_title,
        "axis_mode": effective_axis_mode,
        "x_axis": {
            "label": _best_text_for_kind(
                label_coordinates=label_coordinates,
                axis_label_texts=axis_label_texts,
                kind="x_title",
            ),
            "ticks": _axis_ticks(coord_val_map["xs"], axis_label_texts),
        },
        "y_axis": left_y_axis,
        "lines": lines,
        "line_y_axes": {
            name: side for name, side in zip(line_names, line_y_axes)
        },
        "warnings": warnings,
    }
    if effective_axis_mode == "dual":
        converted_data["y_axes"] = {
            "left": left_y_axis,
            "right": {
                "label": _best_y_title_for_side(
                    label_coordinates=label_coordinates,
                    axis_label_texts=axis_label_texts,
                    side="right",
                ),
                "ticks": _axis_ticks(coord_val_map["ys_right"], axis_label_texts),
            },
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


def correct_coordinates(
    base_output_dir: str,
    img: str,
    input_dir: str | None = None,
    axis_mode: str = "auto",
    line_axis_overrides: dict[str, str] | None = None,
    source_image_path: str | None = None,
    scientific_exponent_hints: dict[str, int] | None = None,
    scientific_value_hints: dict[str, float] | None = None,
):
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
            axis_mode=axis_mode,
            scientific_exponent_hints=scientific_exponent_hints,
            scientific_value_hints=scientific_value_hints,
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
            axis_mode=axis_mode,
            line_axis_overrides=line_axis_overrides,
            source_image_path=source_image_path,
        )
    except Exception as e:
        print(f"\tCorrecting coordinates of {img} did not work!")
        print(e)
