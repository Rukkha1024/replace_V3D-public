from pathlib import Path
import sys

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from replace_v3d.io.export_schema import add_dominance_alias_columns


def test_pandas_dominance_aliases_use_the_english_source_column() -> None:
    frame = pd.DataFrame(
        {
            "dominant_side": ["right", "L"],
            "Hip_L_X_deg_abs": [1.0, 2.0],
            "Hip_R_X_deg_abs": [10.0, 20.0],
        }
    )

    result = add_dominance_alias_columns(frame)

    assert result["dominant_side"].tolist() == ["R", "L"]
    assert result["non_dominant_side"].tolist() == ["L", "R"]
    assert result["Hip_dominant_X_deg_abs"].tolist() == [10.0, 2.0]
    assert result["Hip_non_dominant_X_deg_abs"].tolist() == [1.0, 20.0]


def test_polars_dominance_aliases_use_the_english_source_column() -> None:
    frame = pl.DataFrame(
        {
            "dominant_side": ["RIGHT", "left"],
            "Hip_L_X_deg_abs": [1.0, 2.0],
            "Hip_R_X_deg_abs": [10.0, 20.0],
        }
    )

    result = add_dominance_alias_columns(frame)

    assert result["dominant_side"].to_list() == ["R", "L"]
    assert result["non_dominant_side"].to_list() == ["L", "R"]
    assert result["Hip_dominant_X_deg_abs"].to_list() == [10.0, 2.0]
    assert result["Hip_non_dominant_X_deg_abs"].to_list() == [1.0, 20.0]
