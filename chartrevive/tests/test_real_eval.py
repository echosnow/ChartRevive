from pathlib import Path

import pandas as pd

from chartrevive.eval.real_eval import evaluate_real
from chartrevive.eval.synth import SynthConfig, generate_one


def test_real_eval_harness(tmp_path: Path):
    data_dir = tmp_path / "real"
    data_dir.mkdir()
    generate_one(
        data_dir,
        SynthConfig(chart_type="line", n_series=1, n_points=10, seed=4),
    )
    out_dir = tmp_path / "out"
    result = evaluate_real(data_dir, out_dir)
    assert result["n_figures"] == 1
    report = Path(result["report"])
    assert report.exists()
    df = pd.read_csv(report)
    assert len(df) == 1
    assert df.iloc[0]["nrmse"] < 0.05
    assert (out_dir / "chart_0000" / "overlay.png").exists()
