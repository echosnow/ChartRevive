from __future__ import annotations

import json
from pathlib import Path

import pytest

from chartrevive.backends.manual import (
    ManualDataError,
    load_manual_series,
    load_wpd_csv,
    load_wpd_json,
    spec_from_manual,
)


def test_load_wpd_json_dataset_coll(tmp_path: Path) -> None:
    path = tmp_path / "wpd.json"
    path.write_text(
        json.dumps(
            {
                "datasetColl": [
                    {
                        "name": "A",
                        "color": "#ff0000",
                        "data": [{"x": 1, "y": 2}, {"x": 2, "y": 4}],
                    },
                    {
                        "name": "B",
                        "data": [{"x": 1, "y": 5}, {"x": 3, "y": 6}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    series = load_wpd_json(path)
    assert [s.name for s in series] == ["A", "B"]
    assert [p.x for p in series[0].points] == [1.0, 2.0]
    assert all(p.status == "confirmed" for p in series[0].points)


def test_load_wpd_csv_multi_dataset(tmp_path: Path) -> None:
    path = tmp_path / "wpd.csv"
    path.write_text(
        "Dataset 1 x,Dataset 1 y,Dataset 2 x,Dataset 2 y\n"
        "1,10,1,100\n"
        "2,20,2,200\n",
        encoding="utf-8",
    )
    series = load_wpd_csv(path)
    assert len(series) == 2
    assert series[0].name == "Dataset 1"
    assert [p.y for p in series[1].points] == [100.0, 200.0]


def test_spec_from_manual_marks_identity_calibration(tmp_path: Path) -> None:
    path = tmp_path / "manual.csv"
    path.write_text("x,y\n0,1\n1,3\n", encoding="utf-8")
    spec = spec_from_manual(path, chart_type="line", title="demo")
    assert spec.title == "demo"
    assert len(spec.series) == 1
    assert spec.series[0].points[0].x == 0.0
    assert spec.axes["x"].calibrated and spec.axes["y"].calibrated
    assert spec.axes["x"].a == 1.0 and spec.axes["x"].b == 0.0
    assert spec.structure["backend"] == "manual"
    assert spec.source.caption.startswith("manual digitisation")


def test_load_manual_series_roundtrip(tmp_path: Path) -> None:
    source = tmp_path / "one.csv"
    source.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    spec = spec_from_manual(source)
    spec_path = tmp_path / "spec.json"
    spec.to_json(spec_path)
    series = load_manual_series(spec_path)
    assert len(series) == 1
    assert [p.y for p in series[0].points] == [2.0, 4.0]


def test_invalid_manual_data_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ManualDataError):
        load_manual_series(path)
