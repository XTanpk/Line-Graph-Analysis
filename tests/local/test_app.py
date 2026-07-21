import json


def test_shared_axis_exponent_hints_require_similar_titles():
    from plextract.local.app import _shared_axis_exponent_hints

    main_data = {
        "x_axis": {
            "label": "1/omega^2 (Hz^-2)",
            "ticks": [{"value": 1.75e-31}, {"value": 2.5e-31}],
        },
        "y_axis": {
            "label": "conductivity (W/mK)",
            "ticks": [{"value": 2e6}, {"value": 8e6}, {"value": 1e7}],
        },
    }

    hints = _shared_axis_exponent_hints(
        main_data,
        inset_x_title="1/alpha^2 (Hz^-2)",
        inset_y_title="unrelated pressure (Pa)",
    )

    assert hints == {"x": -31}


def test_merge_plot_outputs_preserves_main_fields_and_adds_inset(tmp_path):
    from plextract.local.app import _merge_plot_outputs

    image_root = tmp_path / "figure.png"
    main_dir = image_root / "converted_datapoints"
    inset_dir = image_root / "plots" / "inset_1" / "converted_datapoints"
    main_dir.mkdir(parents=True)
    inset_dir.mkdir(parents=True)

    main_data = {
        "axis_mode": "single",
        "x_axis": {"label": "time"},
        "y_axis": {"label": "value"},
        "lines": {"main curve": [{"x": 0, "y": 1}]},
        "warnings": [],
    }
    inset_data = {
        "axis_mode": "single",
        "x_axis": {"label": "frequency"},
        "y_axis": {"label": "response"},
        "lines": {"inset curve": [{"x": 2, "y": 3}]},
        "warnings": [],
    }
    (main_dir / "data.json").write_text(json.dumps(main_data), encoding="utf-8")
    (inset_dir / "data.json").write_text(json.dumps(inset_data), encoding="utf-8")

    _merge_plot_outputs(
        output_dir=str(tmp_path),
        img="figure.png",
        regions=[
            {"id": "main", "role": "main", "bbox": [0, 0, 100, 100, 1]},
            {
                "id": "inset_1",
                "role": "inset",
                "parent": "main",
                "bbox": [50, 10, 95, 50, 0.8],
            },
        ],
    )

    merged = json.loads((main_dir / "data.json").read_text(encoding="utf-8"))
    assert merged["lines"] == main_data["lines"]
    assert [plot["id"] for plot in merged["plots"]] == ["main", "inset_1"]
    assert merged["plots"][1]["lines"] == inset_data["lines"]
    assert merged["plots"][1]["parent"] == "main"
    assert "plots" not in merged["plots"][0]
