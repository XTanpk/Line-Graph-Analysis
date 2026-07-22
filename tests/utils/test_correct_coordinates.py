import json

import numpy as np
import pytest


def test_low_confidence_numeric_fallback_is_not_used_as_chart_title():
    from plextract.utils.correct_coordinates import _best_text_for_kind

    path = "sample/cropped_chart_title_0.jpg"
    assert (
        _best_text_for_kind(
            {path: [10.0, 0.0, 100.0, 18.0, 0.01]},
            {path: "2"},
            "chart_title",
        )
        is None
    )


def test_low_confidence_text_fallback_can_be_used_as_chart_title():
    from plextract.utils.correct_coordinates import _best_text_for_kind

    path = "sample/cropped_chart_title_0.jpg"
    assert _best_text_for_kind(
        {path: [10.0, 0.0, 200.0, 28.0, 0.01]},
        {path: "Heat treatment"},
        "chart_title",
    ) == "Heat treatment"


def test_legend_entries_reject_caption_without_patch_or_legend_area():
    from plextract.utils.correct_coordinates import _legend_entries_from_image

    image = np.full((160, 240, 3), 255, dtype=np.uint8)
    image[20:32, 15:35] = [20, 20, 220]
    real_path = "sample/cropped_legend_label_0.jpg"
    caption_path = "sample/cropped_legend_label_1.jpg"
    entries = _legend_entries_from_image(
        image=image,
        label_coordinates={
            real_path: [40.0, 18.0, 140.0, 34.0, 0.8],
            caption_path: [20.0, 110.0, 220.0, 132.0, 0.15],
        },
        axis_label_texts={
            real_path: "Real curve",
            caption_path: "Figure caption",
        },
        bounding_boxes={
            "legend_area": [[10.0, 10.0, 150.0, 42.0, 0.95]],
            "legend_patch": [[15.0, 20.0, 35.0, 32.0, 0.9]],
        },
    )

    assert [entry["name"] for entry in entries] == ["Real curve"]


def test_marker_evidence_distinguishes_series_with_gray_connecting_lines():
    from plextract.utils.correct_coordinates import _marker_evidence_costs

    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    image[39:42, 20:141] = [180, 180, 180]
    image[79:82, 20:141] = [180, 180, 180]
    for x in (35, 85, 130):
        image[36:45, x - 4 : x + 5] = [20, 20, 220]
        image[76:85, x - 4 : x + 5] = [220, 20, 20]

    series = [
        [{"x": x, "y": 40} for x in range(20, 141)],
        [{"x": x, "y": 80} for x in range(20, 141)],
    ]
    entries = [
        {"name": "red", "marker_color": np.array([20, 20, 220])},
        {"name": "blue", "marker_color": np.array([220, 20, 20])},
    ]

    costs = _marker_evidence_costs(
        image=image,
        all_lineseries=series,
        legend_entries=entries,
        bounding_boxes={},
    )

    assert costs is not None
    assert costs[0, 0] < costs[0, 1]
    assert costs[1, 1] < costs[1, 0]


def test_marker_driven_monochrome_series_separates_filled_and_hollow_markers():
    import cv2

    from plextract.utils.correct_coordinates import (
        _marker_driven_monochrome_series,
    )

    image = np.full((220, 320, 3), 255, dtype=np.uint8)
    solid_points = [(80, 125), (180, 115), (275, 70)]
    hollow_points = [(60, 175), (230, 160)]

    cv2.polylines(image, [np.array(solid_points)], False, (0, 0, 0), 2)
    cv2.polylines(image, [np.array(hollow_points)], False, (0, 0, 0), 2)
    for x, y in solid_points:
        cv2.line(image, (x, y - 14), (x, y + 14), (0, 0, 0), 2)
        cv2.line(image, (x - 6, y - 14), (x + 6, y - 14), (0, 0, 0), 2)
        cv2.line(image, (x - 6, y + 14), (x + 6, y + 14), (0, 0, 0), 2)
        cv2.rectangle(image, (x - 6, y - 6), (x + 6, y + 6), (0, 0, 0), -1)
    for x, y in hollow_points:
        cv2.line(image, (x, y - 14), (x, y + 14), (0, 0, 0), 2)
        cv2.line(image, (x - 6, y - 14), (x + 6, y - 14), (0, 0, 0), 2)
        cv2.line(image, (x - 6, y + 14), (x + 6, y + 14), (0, 0, 0), 2)
        cv2.rectangle(image, (x - 6, y - 6), (x + 6, y + 6), (0, 0, 0), 2)

    solid_patch = [30.0, 48.0, 100.0, 68.0, 0.95]
    hollow_patch = [30.0, 76.0, 100.0, 96.0, 0.95]
    cv2.line(image, (32, 58), (98, 58), (0, 0, 0), 2)
    cv2.rectangle(image, (59, 52), (71, 64), (0, 0, 0), -1)
    cv2.line(image, (32, 86), (98, 86), (0, 0, 0), 2)
    cv2.rectangle(image, (59, 80), (71, 92), (0, 0, 0), 2)

    solid_label = "chart/cropped_legend_label_0.jpg"
    hollow_label = "chart/cropped_legend_label_1.jpg"
    result = _marker_driven_monochrome_series(
        image=image,
        label_coordinates={
            "plot_area": [20.0, 40.0, 300.0, 200.0, 1.0],
            solid_label: [105.0, 48.0, 170.0, 68.0, 0.99],
            hollow_label: [105.0, 76.0, 185.0, 96.0, 0.99],
        },
        axis_label_texts={solid_label: "Filled", hollow_label: "Hollow"},
        bounding_boxes={
            "legend_area": [[25.0, 44.0, 190.0, 100.0, 0.99]],
            "legend_patch": [solid_patch, hollow_patch],
        },
    )

    assert result is not None
    series, names, warning = result
    assert names == ["Filled", "Hollow"]
    assert warning["type"] == "marker_driven_monochrome_extraction"
    assert [len(points) for points in series] == [3, 2]
    for detected, expected in zip(series[0], solid_points):
        assert detected["x"] == pytest.approx(expected[0], abs=5)
        assert detected["y"] == pytest.approx(expected[1], abs=3)
    for detected, expected in zip(series[1], hollow_points):
        assert detected["x"] == pytest.approx(expected[0], abs=5)
        assert detected["y"] == pytest.approx(expected[1], abs=3)


def test_legend_marker_template_rejects_colored_patches():
    import cv2

    from plextract.utils.correct_coordinates import _legend_marker_template

    image = np.full((40, 90, 3), 255, dtype=np.uint8)
    cv2.line(image, (5, 20), (85, 20), (0, 0, 220), 2)
    cv2.rectangle(image, (39, 14), (51, 26), (0, 0, 220), -1)

    assert _legend_marker_template(image, [3.0, 8.0, 87.0, 32.0, 1.0]) is None


def test_sort_and_check_labels_returns_sorted_mapping():
    from plextract.utils.correct_coordinates import sort_and_check_labels

    label_coordinates = {
        "sample/xlabel_0.jpeg": [10.0, 50.0, 15.0, 55.0, 0.9],
        "sample/xlabel_1.jpeg": [30.0, 50.0, 35.0, 55.0, 0.9],
        "sample/ylabel_0.jpeg": [5.0, 90.0, 10.0, 95.0, 0.9],
        "sample/ylabel_1.jpeg": [5.0, 10.0, 10.0, 15.0, 0.9],
    }
    axis_label_texts = {
        "sample/xlabel_0.jpeg": "0",
        "sample/xlabel_1.jpeg": "5",
        "sample/ylabel_0.jpeg": "0",
        "sample/ylabel_1.jpeg": "10",
    }

    result = sort_and_check_labels(
        label_coordinates=label_coordinates,
        axis_label_texts=axis_label_texts,
        img_key="sample_image",
    )

    assert list(result["xs"].keys()) == [
        "sample/xlabel_0.jpeg",
        "sample/xlabel_1.jpeg",
    ]
    assert list(result["ys"].keys()) == [
        "sample/ylabel_0.jpeg",
        "sample/ylabel_1.jpeg",
    ]
    assert result["xs"]["sample/xlabel_0.jpeg"]["val"] == 0.0
    assert result["ys"]["sample/ylabel_1.jpeg"]["coord"][1] == pytest.approx(10.0)


def test_calc_conversion_returns_linear_relationship():
    from plextract.utils.correct_coordinates import calc_conversion

    coord_val_map = {
        "xs": {
            "sample/xlabel_0.jpeg": {
                "coord": [10.0, 50.0, 15.0, 55.0, 0.9],
                "val": 0.0,
            },
            "sample/xlabel_1.jpeg": {
                "coord": [30.0, 50.0, 35.0, 55.0, 0.9],
                "val": 5.0,
            },
        },
        "ys": {
            "sample/ylabel_0.jpeg": {
                "coord": [5.0, 90.0, 10.0, 95.0, 0.9],
                "val": 0.0,
            },
            "sample/ylabel_1.jpeg": {
                "coord": [5.0, 10.0, 10.0, 15.0, 0.9],
                "val": 10.0,
            },
        },
    }

    conversions = calc_conversion(coord_val_map)

    assert conversions["x"]["slope"] == pytest.approx(0.25)
    assert conversions["x"]["intercept"] == pytest.approx(-2.5)
    assert conversions["y"]["slope"] == pytest.approx(-0.125)
    assert conversions["y"]["intercept"] == pytest.approx(11.25)


def test_sort_and_check_labels_detects_dual_y_axes():
    from plextract.utils.correct_coordinates import sort_and_check_labels

    label_coordinates = {
        "plot_area": [20.0, 0.0, 100.0, 100.0, 1.0],
        "sample/cropped_xlabels_0.jpg": [18.0, 105.0, 24.0, 112.0, 0.9],
        "sample/cropped_xlabels_1.jpg": [96.0, 105.0, 102.0, 112.0, 0.9],
        "sample/cropped_ylabels_0.jpg": [2.0, 94.0, 16.0, 100.0, 0.9],
        "sample/cropped_ylabels_1.jpg": [2.0, 47.0, 16.0, 53.0, 0.9],
        "sample/cropped_ylabels_2.jpg": [2.0, 0.0, 16.0, 6.0, 0.9],
        "sample/cropped_ylabels_right_0.jpg": [104.0, 94.0, 120.0, 100.0, 0.1],
        "sample/cropped_ylabels_right_1.jpg": [104.0, 47.0, 120.0, 53.0, 0.1],
        "sample/cropped_ylabels_right_2.jpg": [104.0, 0.0, 120.0, 6.0, 0.1],
    }
    axis_label_texts = {
        "sample/cropped_xlabels_0.jpg": "0",
        "sample/cropped_xlabels_1.jpg": "1",
        "sample/cropped_ylabels_0.jpg": "0",
        "sample/cropped_ylabels_1.jpg": "5",
        "sample/cropped_ylabels_2.jpg": "10",
        "sample/cropped_ylabels_right_0.jpg": "100",
        "sample/cropped_ylabels_right_1.jpg": "200",
        "sample/cropped_ylabels_right_2.jpg": "300",
    }

    dual = sort_and_check_labels(
        label_coordinates, axis_label_texts, "sample", axis_mode="auto"
    )
    single = sort_and_check_labels(
        label_coordinates, axis_label_texts, "sample", axis_mode="single"
    )

    assert dual["axis_mode"] == "dual"
    assert list(dual["ys_left"].values())[0]["val"] == 0.0
    assert list(dual["ys_right"].values())[-1]["val"] == 300.0
    assert dual["ys"] == dual["ys_left"]
    assert single["axis_mode"] == "single"
    assert "ys_right" not in single


def test_sort_and_check_labels_parses_scientific_notation_with_missing_exponents():
    from plextract.utils.correct_coordinates import sort_and_check_labels

    label_coordinates = {
        "xlabel0": [0.0, 100.0, 5.0, 106.0, 1.0],
        "xlabel1": [50.0, 100.0, 55.0, 106.0, 1.0],
        "xlabel2": [100.0, 100.0, 105.0, 106.0, 1.0],
        "ylabel0": [0.0, 100.0, 10.0, 106.0, 1.0],
        "ylabel1": [0.0, 80.0, 10.0, 86.0, 1.0],
        "ylabel2": [0.0, 60.0, 10.0, 66.0, 1.0],
        "ylabel3": [0.0, 40.0, 10.0, 46.0, 1.0],
        "ylabel4": [0.0, 20.0, 10.0, 26.0, 1.0],
        "ylabel5": [0.0, 0.0, 10.0, 6.0, 1.0],
    }
    texts = {
        "xlabel0": "0",
        "xlabel1": "1",
        "xlabel2": "2",
        "ylabel0": "0.0",
        "ylabel1": "2.0x10^",
        "ylabel2": "4.0x10^",
        "ylabel3": "6.0x10^",
        "ylabel4": "8.0x10^",
        "ylabel5": "1.0x10^7",
    }

    result = sort_and_check_labels(label_coordinates, texts, "scientific")
    values = [item["val"] for item in result["ys"].values()]

    assert values == pytest.approx([0, 2e6, 4e6, 6e6, 8e6, 1e7])


def test_calc_conversion_supports_right_y_axis():
    from plextract.utils.correct_coordinates import calc_conversion

    coord_val_map = {
        "axis_mode": "dual",
        "xs": {
            "x0": {"coord": [0.0, 100.0, 4.0, 106.0, 1.0], "val": 0.0},
            "x1": {"coord": [100.0, 100.0, 104.0, 106.0, 1.0], "val": 10.0},
        },
        "ys": {
            "yl0": {"coord": [0.0, 100.0, 10.0, 104.0, 1.0], "val": 0.0},
            "yl1": {"coord": [0.0, 0.0, 10.0, 4.0, 1.0], "val": 10.0},
        },
        "ys_left": {
            "yl0": {"coord": [0.0, 100.0, 10.0, 104.0, 1.0], "val": 0.0},
            "yl1": {"coord": [0.0, 0.0, 10.0, 4.0, 1.0], "val": 10.0},
        },
        "ys_right": {
            "yr0": {"coord": [104.0, 100.0, 114.0, 104.0, 1.0], "val": 100.0},
            "yr1": {"coord": [104.0, 0.0, 114.0, 4.0, 1.0], "val": 300.0},
        },
    }

    conversions = calc_conversion(coord_val_map)

    assert conversions["axis_mode"] == "dual"
    assert conversions["y_right"]["slope"] == pytest.approx(-2.0)
    assert conversions["y_right"]["intercept"] == pytest.approx(300.0)


def test_convert_data_points_writes_semantic_data(tmp_path):
    from plextract.utils.correct_coordinates import convert_data_points

    base_dir = tmp_path / "output"
    img_name = "figure"
    lineformer_dir = base_dir / img_name / "lineformer"
    lineformer_dir.mkdir(parents=True)

    coordinates_path = lineformer_dir / "coordinates.json"
    with coordinates_path.open("w") as f:
        json.dump([[{"x": 10, "y": 20}, {"x": 50, "y": 80}]], f)

    label_coordinates = {
        "plot_area": [0.0, 0.0, 100.0, 100.0, 1.0],
    }

    conversions = {
        "x": {"slope": 2.0, "intercept": 5.0},
        "y": {"slope": -1.0, "intercept": 100.0},
    }

    convert_data_points(
        conversions=conversions,
        base_output_dir=str(base_dir),
        img=img_name,
        label_coordinates=label_coordinates,
        axis_label_texts={},
        coord_val_map={"xs": {}, "ys": {}},
    )

    output_path = base_dir / img_name / "converted_datapoints" / "data.json"
    assert output_path.exists()

    with output_path.open() as f:
        converted = json.load(f)

    assert "series_0" not in converted
    assert converted["lines"]["line_1"] == [
        {"x": 25.0, "y": 80.0},
        {"x": 105.0, "y": 20.0},
    ]

    plot_path = base_dir / img_name / "converted_datapoints" / "plot.png"
    assert not plot_path.exists()


def test_convert_data_points_samples_each_line_to_thirty_points(tmp_path):
    from plextract.utils.correct_coordinates import convert_data_points

    base_dir = tmp_path / "output"
    img_name = "figure"
    lineformer_dir = base_dir / img_name / "lineformer"
    lineformer_dir.mkdir(parents=True)

    source_points = [{"x": index, "y": index * 2} for index in range(61)]
    with (lineformer_dir / "coordinates.json").open("w") as f:
        json.dump([source_points], f)

    convert_data_points(
        conversions={
            "x": {"slope": 1.0, "intercept": 0.0},
            "y": {"slope": 1.0, "intercept": 0.0},
        },
        base_output_dir=str(base_dir),
        img=img_name,
        label_coordinates={"plot_area": [0.0, 0.0, 100.0, 100.0, 1.0]},
        axis_label_texts={},
        coord_val_map={"xs": {}, "ys": {}},
    )

    with (base_dir / img_name / "converted_datapoints" / "data.json").open() as f:
        converted = json.load(f)

    points = converted["lines"]["line_1"]
    assert len(points) == 30
    assert points[0] == {"x": 0.0, "y": 0.0}
    assert points[-1] == {"x": 60.0, "y": 120.0}


def test_convert_data_points_applies_right_axis_override(tmp_path):
    from plextract.utils.correct_coordinates import convert_data_points

    base_dir = tmp_path / "output"
    img_name = "dual.png"
    lineformer_dir = base_dir / img_name / "lineformer"
    lineformer_dir.mkdir(parents=True)
    with (lineformer_dir / "coordinates.json").open("w") as f:
        json.dump(
            [
                [{"x": 0, "y": 10}, {"x": 20, "y": 20}],
                [{"x": 0, "y": 10}, {"x": 20, "y": 20}],
            ],
            f,
        )

    convert_data_points(
        conversions={
            "axis_mode": "dual",
            "x": {"slope": 1.0, "intercept": 0.0},
            "y": {"slope": -1.0, "intercept": 100.0},
            "y_right": {"slope": -10.0, "intercept": 1000.0},
        },
        base_output_dir=str(base_dir),
        img=img_name,
        label_coordinates={"plot_area": [0.0, 0.0, 100.0, 100.0, 1.0]},
        axis_label_texts={},
        coord_val_map={
            "axis_mode": "dual",
            "xs": {},
            "ys": {},
            "ys_left": {},
            "ys_right": {},
        },
        axis_mode="dual",
        line_axis_overrides={"line_2": "right"},
    )

    with (base_dir / img_name / "converted_datapoints" / "data.json").open() as f:
        converted = json.load(f)

    assert converted["axis_mode"] == "dual"
    assert converted["line_y_axes"] == {"line_1": "left", "line_2": "right"}
    assert converted["lines"]["line_1"][0]["y"] == 90.0
    assert converted["lines"]["line_2"][0]["y"] == 900.0
    assert set(converted["y_axes"]) == {"left", "right"}
