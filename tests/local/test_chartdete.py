from plextract.local.chartdete import (
    _detect_plot_regions,
    _filter_legend_label_boxes,
    _right_axis_candidates,
)


def test_legend_filter_rejects_caption_below_plot():
    real_labels = [
        [100.0, 25.0, 230.0, 38.0, 0.79],
        [100.0, 48.0, 150.0, 59.0, 0.39],
    ]
    caption_labels = [
        [49.0, 312.0, 381.0, 330.0, 0.14],
        [81.0, 331.0, 313.0, 351.0, 0.11],
    ]
    boxes = {
        "legend_label": real_labels + caption_labels,
        "legend_area": [[82.0, 24.0, 246.0, 92.0, 0.97]],
        "legend_patch": [
            [83.0, 29.0, 99.0, 38.0, 0.80],
            [83.0, 49.0, 100.0, 59.0, 0.79],
        ],
    }

    assert _filter_legend_label_boxes(boxes) == real_labels


def test_legend_filter_keeps_external_label_paired_with_patch():
    label = [300.0, 100.0, 420.0, 114.0, 0.08]
    boxes = {
        "legend_label": [label],
        "legend_area": [],
        "legend_patch": [[275.0, 101.0, 292.0, 112.0, 0.75]],
    }

    assert _filter_legend_label_boxes(boxes) == [label]


def test_legend_filter_preserves_legacy_fallback_without_structure():
    label = [300.0, 100.0, 420.0, 114.0, 0.08]
    boxes = {
        "legend_label": [label],
        "legend_area": [],
        "legend_patch": [],
    }

    assert _filter_legend_label_boxes(boxes) == [label]


def test_right_axis_candidates_keep_coherent_low_confidence_ticks_and_title():
    right_ticks = [
        [368.0, 8.0, 390.0, 18.0, 0.04],
        [368.0, 52.0, 390.0, 62.0, 0.07],
        [368.0, 96.0, 390.0, 106.0, 0.11],
        [368.0, 140.0, 390.0, 150.0, 0.08],
    ]
    right_title = [398.0, 104.0, 410.0, 136.0, 0.68]
    candidates = _right_axis_candidates(
        {
            "ylabel": [[18.0, 8.0, 40.0, 18.0, 0.95], *right_ticks],
            "x_title": [right_title],
            "y_title": [[0.0, 104.0, 12.0, 136.0, 0.94]],
            "y_axis_area": [[355.0, 0.0, 410.0, 240.0, 0.15]],
        },
        plot_area=[48.0, 1.0, 359.0, 248.0, 0.99],
    )

    assert candidates["ylabels"] == right_ticks
    assert candidates["y_title"] == right_title


def test_detect_plot_regions_keeps_nested_inset_and_rejects_duplicate():
    regions = _detect_plot_regions(
        plot_boxes=[
            [70.0, 5.0, 390.0, 275.0, 0.98],
            [250.0, 55.0, 380.0, 182.0, 0.77],
            [252.0, 57.0, 379.0, 181.0, 0.35],
            [10.0, 290.0, 80.0, 350.0, 0.8],
        ],
        image_shape=(360, 420),
        inset_mode="auto",
    )

    assert regions[0]["id"] == "main"
    assert regions[0]["bbox"][:4] == [70.0, 5.0, 390.0, 275.0]
    assert len(regions) == 2
    assert regions[1]["id"] == "inset_1"
    assert regions[1]["bbox"][:4] == [250.0, 55.0, 380.0, 182.0]
    assert regions[1]["source"] == "auto"


def test_detect_plot_regions_keeps_geometrically_valid_low_confidence_inset():
    regions = _detect_plot_regions(
        plot_boxes=[
            [150.0, 18.0, 1020.0, 747.0, 0.98],
            [722.0, 387.0, 1010.0, 599.0, 0.113],
            [300.0, 100.0, 500.0, 250.0, 0.05],
        ],
        image_shape=(800, 1100),
        inset_mode="auto",
    )

    assert [region["id"] for region in regions] == ["main", "inset_1"]
    assert regions[1]["bbox"][:4] == [722.0, 387.0, 1010.0, 599.0]


def test_detect_plot_regions_supports_manual_override():
    regions = _detect_plot_regions(
        plot_boxes=[[20.0, 10.0, 300.0, 240.0, 0.95]],
        image_shape=(260, 330),
        inset_mode="manual",
        manual_regions=[[180.0, 25.0, 290.0, 115.0]],
    )

    assert [region["id"] for region in regions] == ["main", "inset_1"]
    assert regions[1]["source"] == "manual"
    assert regions[1]["bbox"] == [180.0, 25.0, 290.0, 115.0, 1.0]
