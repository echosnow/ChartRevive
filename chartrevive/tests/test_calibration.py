import pytest

from chartrevive.calibration import (
    axis_r2,
    fit_axis,
    parse_log_label,
    parse_number,
    suggest_scale,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("10^-2", 0.01),
        ("10-2", 0.01),
        ("10-1", 0.1),
        ("10^0", 1.0),
        ("10'", 1.0),
        ("10’", 1.0),
        ("100", 1.0),
        ("10³", 1000.0),
        ("abc", None),
    ],
)
def test_parse_log_label(text, expected):
    assert parse_log_label(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("1,000", 1000.0),
        ("10^3", 1000.0),
        ("10³", 1000.0),
        ("1.2×10^3", 1200.0),
        ("1.2e3", 1200.0),
        ("−0.5", -0.5),
        ("50%", 50.0),
        ("0.4", 0.4),
        ("(a)", None),
        ("Figure 3", None),
    ],
)
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_fit_axis_linear():
    axis = fit_axis([(0, 0), (100, 10), (200, 20)], "linear")
    assert axis.calibrated
    assert axis.pixel_to_value(50) == pytest.approx(5.0)
    assert axis.value_to_pixel(15) == pytest.approx(150.0)
    assert axis_r2(axis) == pytest.approx(1.0)


def test_fit_axis_log():
    axis = fit_axis([(0, 1), (100, 10), (200, 100)], "log")
    assert axis.calibrated
    assert axis.pixel_to_value(100) == pytest.approx(10.0)
    assert axis.pixel_to_value(200) == pytest.approx(100.0)
    assert axis.value_to_pixel(10) == pytest.approx(100.0)


def test_fit_axis_rejects_log_nonpositive():
    axis = fit_axis([(0, 0), (100, 10)], "log")
    assert not axis.calibrated or 0 not in [v for _, v in axis.ticks]


def test_suggest_scale():
    assert suggest_scale([(0, 1), (100, 10), (200, 100)]) == "log"
    assert suggest_scale([(0, 0), (100, 10), (200, 20)]) == "linear"
