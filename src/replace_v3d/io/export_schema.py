"""Export schema finalization helpers.

Keep CSV contract handling explicit even when the current schema is pass-through.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl


_DOMINANT_SOURCE_COL = "주손 or 주발"
_DOMINANCE_META_COLS = ["dominant_side", "non_dominant_side"]
_LOWER_LIMB_SEGMENTS = ("Hip", "Knee", "Ankle")
_UPPER_BODY_JOINTS = ("Trunk", "Neck")
_ANGULAR_KINEMATIC_SUFFIXES = ("deg_s", "deg_s2", "deg_s3")
_ANGULAR_KINEMATIC_RESOLUTIONS = ("ref", "mov")


def _bilateral_alias_pairs() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []

    for segment in _LOWER_LIMB_SEGMENTS:
        for axis in ("X", "Y", "Z"):
            pairs.append(
                (
                    f"{segment}_{{side}}_{axis}_deg_abs",
                    f"{segment}_dominant_{axis}_deg_abs",
                    f"{segment}_non_dominant_{axis}_deg_abs",
                )
            )

        for resolution in ("ref", "mov"):
            for suffix in ("deg_s", "deg_s2", "deg_s3"):
                for axis in ("X", "Y", "Z"):
                    pairs.append(
                        (
                            f"{segment}_{{side}}_{resolution}_{axis}_{suffix}",
                            f"{segment}_dominant_{resolution}_{axis}_{suffix}",
                            f"{segment}_non_dominant_{resolution}_{axis}_{suffix}",
                        )
                    )

        for axis in ("X", "Y", "Z"):
            pairs.append(
                (
                    f"{segment}_{{side}}_ref_{axis}_Nm",
                    f"{segment}_dominant_ref_{axis}_Nm",
                    f"{segment}_non_dominant_ref_{axis}_Nm",
                )
            )

    return pairs


_BILATERAL_ALIAS_PAIRS = _bilateral_alias_pairs()


def align_public_cop_ap_x_to_marker(*, cop_x_m: Any, platform_disp_x_m: Any) -> np.ndarray:
    """Return public COP X aligned so +X means anterior like marker AP.

    The internal forceplate path builds absolute COP by adding platform X
    translation. Public marker-derived AP variables are platform-corrected, so
    public COP X removes that X translation to share the marker AP convention.
    """

    cop = np.asarray(cop_x_m, dtype=float)
    platform_disp = np.asarray(platform_disp_x_m, dtype=float)
    return cop - platform_disp


def finalize_export_df(df: Any, *, export_kind: str | None = None) -> Any:
    """Finalize an export DataFrame.

    Parameters
    ----------
    df:
        Either a `polars.DataFrame` or `pandas.DataFrame`.
    export_kind:
        Optional label to help future debugging/logging. Currently unused.

    Returns
    -------
    df_out:
        Same type as input `df` (currently pass-through).
    """

    _ = export_kind  # reserved for future use

    try:
        _ = list(df.columns)
    except Exception as exc:  # pragma: no cover
        raise TypeError(f"Unsupported export DF type (missing .columns): {type(df)!r}") from exc
    return df


def _lower_limb_public_sign_multiplier(segment: str, side: str, axis: str) -> int:
    if segment not in _LOWER_LIMB_SEGMENTS or side not in {"L", "R"}:
        return 1
    if axis == "X" and segment in {"Hip", "Knee"}:
        return -1
    if side == "L" and axis in {"Y", "Z"}:
        return -1
    return 1


def _upper_body_public_sign_multiplier(joint: str, axis: str) -> int:
    if joint in _UPPER_BODY_JOINTS and axis == "X":
        return -1
    return 1


def _public_joint_sign_multiplier(column: str) -> int:
    if column.endswith("_deg_abs"):
        stem = column[: -len("_deg_abs")]
        parts = stem.split("_")
        if len(parts) == 3:
            segment, side, axis = parts
            return _lower_limb_public_sign_multiplier(segment, side, axis)
        if len(parts) == 2:
            joint, axis = parts
            return _upper_body_public_sign_multiplier(joint, axis)
        return 1

    for suffix in _ANGULAR_KINEMATIC_SUFFIXES:
        ending = f"_{suffix}"
        if not column.endswith(ending):
            continue
        stem = column[: -len(ending)]
        parts = stem.split("_")
        if len(parts) == 4:
            segment, side, resolution, axis = parts
            if resolution in _ANGULAR_KINEMATIC_RESOLUTIONS:
                return _lower_limb_public_sign_multiplier(segment, side, axis)
        if len(parts) == 3:
            joint, resolution, axis = parts
            if resolution in _ANGULAR_KINEMATIC_RESOLUTIONS:
                return _upper_body_public_sign_multiplier(joint, axis)
        return 1

    return 1


def _public_joint_sign_flip_columns(columns: Iterable[str]) -> list[str]:
    return [column for column in columns if _public_joint_sign_multiplier(column) == -1]


def apply_public_joint_sign_convention(df: Any) -> Any:
    """Apply final public joint angle/kinematic signs before CSV export.

    The raw geometry and dynamics paths keep their native math. This helper is
    the presentation layer for public `*_deg_abs`, `*_deg_s`, `*_deg_s2`, and
    `*_deg_s3` columns; joint moments and non-joint columns are left unchanged.
    """

    if isinstance(df, pd.DataFrame):
        out = df.copy()
        for column in _public_joint_sign_flip_columns(out.columns):
            out[column] = -out[column]
        return out

    if isinstance(df, pl.DataFrame):
        flip_columns = _public_joint_sign_flip_columns(df.columns)
        if not flip_columns:
            return df
        return df.with_columns([(-pl.col(column)).alias(column) for column in flip_columns])

    raise TypeError(f"Unsupported export DF type for public joint sign convention: {type(df)!r}")


def dominance_export_columns(existing_columns: Iterable[str] | None = None) -> list[str]:
    """Return dominance metadata and alias columns used by CSV exports."""

    cols = list(_DOMINANCE_META_COLS)
    alias_cols: list[str] = []
    source_filter: set[str] | None = set(existing_columns) if existing_columns is not None else None
    for source_pattern, dominant_col, non_dominant_col in _BILATERAL_ALIAS_PAIRS:
        left_col = source_pattern.format(side="L")
        right_col = source_pattern.format(side="R")
        if source_filter is None or left_col in source_filter or right_col in source_filter:
            alias_cols.extend([dominant_col, non_dominant_col])
    return cols + alias_cols


def _normalize_dominant_side_value(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in {"R", "RIGHT", "오른쪽", "오른발", "우"}:
        return "R"
    if text in {"L", "LEFT", "왼쪽", "왼발", "좌"}:
        return "L"
    if text in {"", "NAN", "NONE", "NULL"}:
        return None
    return text


def _validate_dominant_sides(values: Iterable[object]) -> None:
    value_list = list(values)
    missing_count = sum(value is None for value in value_list)
    invalid = sorted({str(value) for value in value_list if value not in {"L", "R", None}})
    if missing_count:
        raise ValueError(
            "Dominant side must be present for dominant/non-dominant exports. "
            f"Missing value count: {missing_count}"
        )
    if invalid:
        raise ValueError(
            "Dominant side must normalize to 'L' or 'R' for dominant/non-dominant exports. "
            f"Invalid value(s): {invalid}"
        )


def _add_pandas_dominance_aliases(df: pd.DataFrame) -> pd.DataFrame:
    if _DOMINANT_SOURCE_COL not in df.columns:
        return df

    out = df.copy()
    dominant_side = out[_DOMINANT_SOURCE_COL].map(_normalize_dominant_side_value)
    _validate_dominant_sides(dominant_side.tolist())
    out["dominant_side"] = dominant_side
    out["non_dominant_side"] = dominant_side.map({"R": "L", "L": "R"})

    alias_columns: dict[str, pd.Series] = {}
    for source_pattern, dominant_col, non_dominant_col in _BILATERAL_ALIAS_PAIRS:
        left_col = source_pattern.format(side="L")
        right_col = source_pattern.format(side="R")
        if left_col not in out.columns or right_col not in out.columns:
            continue
        alias_columns[dominant_col] = out[right_col].where(out["dominant_side"] == "R", out[left_col])
        alias_columns[non_dominant_col] = out[left_col].where(out["dominant_side"] == "R", out[right_col])
    if alias_columns:
        out = pd.concat([out, pd.DataFrame(alias_columns, index=out.index)], axis=1)
    return out


def _add_polars_dominance_aliases(df: pl.DataFrame) -> pl.DataFrame:
    if _DOMINANT_SOURCE_COL not in df.columns:
        return df

    out = df.with_columns(
        pl.col(_DOMINANT_SOURCE_COL)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.to_uppercase()
        .replace(
            {
                "RIGHT": "R",
                "LEFT": "L",
                "오른쪽": "R",
                "오른발": "R",
                "우": "R",
                "왼쪽": "L",
                "왼발": "L",
                "좌": "L",
            }
        )
        .alias("dominant_side")
    ).with_columns(
        pl.when(pl.col("dominant_side") == "R")
        .then(pl.lit("L"))
        .when(pl.col("dominant_side") == "L")
        .then(pl.lit("R"))
        .otherwise(pl.lit(None).cast(pl.Utf8))
        .alias("non_dominant_side")
    )

    invalid = (
        out.filter(pl.col("dominant_side").is_null() | ~pl.col("dominant_side").is_in(["L", "R"]))
        .select("dominant_side")
        .unique()
        .to_series()
        .to_list()
    )
    if invalid:
        raise ValueError(
            "Dominant side must normalize to 'L' or 'R' for dominant/non-dominant exports. "
            f"Invalid value(s): {sorted(str(value) for value in invalid)}"
        )

    expressions: list[pl.Expr] = []
    for source_pattern, dominant_col, non_dominant_col in _BILATERAL_ALIAS_PAIRS:
        left_col = source_pattern.format(side="L")
        right_col = source_pattern.format(side="R")
        if left_col not in out.columns or right_col not in out.columns:
            continue
        expressions.append(
            pl.when(pl.col("dominant_side") == "R")
            .then(pl.col(right_col))
            .when(pl.col("dominant_side") == "L")
            .then(pl.col(left_col))
            .otherwise(pl.lit(None).cast(out.schema[left_col]))
            .alias(dominant_col)
        )
        expressions.append(
            pl.when(pl.col("dominant_side") == "R")
            .then(pl.col(left_col))
            .when(pl.col("dominant_side") == "L")
            .then(pl.col(right_col))
            .otherwise(pl.lit(None).cast(out.schema[right_col]))
            .alias(non_dominant_col)
        )
    if expressions:
        out = out.with_columns(expressions)
    return out


def add_dominance_alias_columns(df: Any) -> Any:
    """Add dominant/non-dominant metadata and lower-limb alias columns."""

    if isinstance(df, pd.DataFrame):
        return _add_pandas_dominance_aliases(df)
    if isinstance(df, pl.DataFrame):
        return _add_polars_dominance_aliases(df)
    raise TypeError(f"Unsupported export DF type for dominance aliases: {type(df)!r}")


def drop_dominance_export_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Drop stale dominance aliases before refreshing workbook metadata."""

    return df.drop(dominance_export_columns(), strict=False)


def ensure_absolute_com_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Return the DataFrame unchanged under the current canonical COM contract.

    The public CSV now exposes platform-corrected COM/vCOM/xCOM directly as
    `COM_X/Y`, `vCOM_X/Y`, and `xCOM_X/Y`, so analysis consumers no longer
    reconstruct alternate COM views here.
    """

    _ = pl  # keep the dependency explicit for call sites and future schema hooks
    return df
