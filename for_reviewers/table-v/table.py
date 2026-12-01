"""Summarize and verify the equal-household, equal-seed DAE comparison."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

work = Path(os.environ["TABLE_V_OUTPUT"]) / "field-v1"
scores = pd.read_csv(work / "house-seed.csv", dtype={"home": str})
dae = scores[scores.model == "dae"]
arms = dae.groupby(["home", "arm"]).mae.mean().unstack()
result = arms[["resampled", "hlst"]].copy()
result["change"] = result.hlst - result.resampled
real = dae[dae.arm == "real"].copy()
real["always_off"] = real.real_kWh * 60000 / real.n
result["always_off"] = real.groupby("home").always_off.mean()
result.loc["Mean"] = result.mean()
reference = pd.read_csv(Path(__file__).with_name("expected.csv"), index_col=0)
np.testing.assert_array_equal(result.index, reference.index)
np.testing.assert_allclose(result, reference.to_numpy(), rtol=0, atol=0.005)
reduction = -100 * result.loc["Mean","change"] / result.loc["Mean","resampled"]
result.to_csv(work / "table-v.csv")
print(result.round(2))
print(f"Relative reduction: {reduction:.4f}%")
