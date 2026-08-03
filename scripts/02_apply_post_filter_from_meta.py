"""Apply workbook-managed post-batch filtering to a batch CSV.

Refreshes trial metadata from the workbook and keeps only rows whose
trial keys map to `filter_pass == True` in the `platform` sheet.
The workbook is the single source of truth for the filtering rules.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import polars as pl
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from replace_v3d.io.export_schema import add_dominance_alias_columns, drop_dominance_export_columns

_TRIAL_KEYS = ["subject", "velocity", "trial"]


def _default_event_xlsm_from_config(config_path: Path) -> Path:
    """Read the default event workbook from pipeline config."""
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = (_REPO_ROOT / cfg_path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig")) or {}
    motion = ((raw.get("forceplate") or {}).get("platform_motion") or {})
    value = motion.get("event_xlsm_source")
    if not value:
        return (_REPO_ROOT / "data" / "perturb_inform.xlsm").resolve()
    event_path = Path(str(value))
    if not event_path.is_absolute():
        event_path = (_REPO_ROOT / event_path).resolve()
    return event_path


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply workbook-managed filter_pass metadata to a batch timeseries CSV."
        )
    )
    parser.add_argument(
        "--in_csv",
        default=str(_REPO_ROOT / "output" / "all_trials_timeseries.csv"),
        help="Input CSV path.",
    )
    parser.add_argument(
        "--event_xlsm",
        default=None,
        help="Event/meta workbook path (default: config.yaml forceplate.platform_motion.event_xlsm_source).",
    )
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config.yaml"),
        help="Config YAML path used when --event_xlsm is omitted.",
    )
    parser.add_argument(
        "--out_csv",
        default=str(_REPO_ROOT / "output" / "all_trials_timeseries.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Output text encoding (default: utf-8-sig).",
    )
    return parser


def _load_meta_with_age_group(event_xlsm: Path) -> pl.DataFrame:
    meta_wide = pl.read_excel(str(event_xlsm), sheet_name="meta")
    if "subject" not in meta_wide.columns:
        raise ValueError("meta sheet is missing required column: subject")

    items = [name if name is not None else f"unknown_{i}" for i, name in enumerate(meta_wide["subject"].to_list())]
    subject_cols = [c for c in meta_wide.columns if c != "subject"]
    if not subject_cols:
        raise ValueError("meta sheet has no subject columns.")

    transposed = meta_wide.select(subject_cols).transpose(include_header=False)
    transposed.columns = items
    if "age" not in transposed.columns or "dominant_side" not in transposed.columns:
        raise ValueError("meta transpose is missing one of required columns: age, dominant_side")

    meta = (
        transposed.with_columns(pl.Series("subject", subject_cols))
        .with_columns(
            pl.col("subject").cast(pl.Utf8).str.strip_chars(),
            pl.col("age").cast(pl.Int32, strict=False).alias("age"),
            pl.col("dominant_side").cast(pl.Utf8, strict=False).str.strip_chars().str.to_uppercase().alias("dominant_side"),
        )
        .with_columns(
            pl.when(pl.col("age") < 30)
            .then(pl.lit("young"))
            .otherwise(pl.lit("old"))
            .alias("age_group")
        )
        .select(["subject", "age_group", "dominant_side"])
    )
    return add_dominance_alias_columns(meta)


def _load_platform_trial_meta(event_xlsm: Path) -> pl.DataFrame:
    platform = pl.read_excel(str(event_xlsm), sheet_name="platform")
    required = {"subject", "velocity", "trial", "step_TF", "state", "filter_pass"}
    missing = [c for c in required if c not in platform.columns]
    if missing:
        raise ValueError(f"platform sheet missing required columns: {missing}")

    return (
        platform.select(["subject", "velocity", "trial", "step_TF", "state", "filter_pass"])
        .with_columns(
            pl.col("subject").cast(pl.Utf8).str.strip_chars(),
            pl.col("velocity").cast(pl.Float64, strict=False),
            pl.col("trial").cast(pl.Int64, strict=False),
            pl.col("step_TF").cast(pl.Utf8, strict=False).str.strip_chars(),
            pl.col("state").cast(pl.Utf8, strict=False).str.strip_chars(),
            _normalize_filter_pass_expr("filter_pass").alias("filter_pass"),
        )
    )


def _load_input_csv(in_csv: Path) -> pl.DataFrame:
    df = pl.read_csv(str(in_csv))
    required = {"subject", "velocity", "trial"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"input csv missing required key columns: {missing}")
    return (
        df.with_columns(
            pl.col("subject").cast(pl.Utf8).str.strip_chars(),
            pl.col("velocity").cast(pl.Float64, strict=False),
            pl.col("trial").cast(pl.Int64, strict=False),
        )
    )


def _normalize_filter_pass_expr(column: str) -> pl.Expr:
    text = pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars().str.to_lowercase()
    return (
        pl.when(text.is_in(["true", "1", "yes", "y"]))
        .then(pl.lit(True))
        .when(text.is_in(["false", "0", "no", "n"]))
        .then(pl.lit(False))
        .otherwise(pl.lit(None).cast(pl.Boolean))
    )

def _refresh_trial_metadata(
    base: pl.DataFrame,
    meta: pl.DataFrame,
    platform: pl.DataFrame,
) -> pl.DataFrame:
    base_clean = drop_dominance_export_columns(base).drop(
        ["age_group", "dominant_side", "step_TF", "state", "filter_pass", "mixed"],
        strict=False,
    )
    merged = base_clean.join(meta, on="subject", how="left").join(
        platform,
        on=_TRIAL_KEYS,
        how="left",
    )

    return merged


def _count_unmatched_trials(df: pl.DataFrame) -> int:
    return (
        df.filter(pl.col("filter_pass").is_null())
        .select(_TRIAL_KEYS)
        .unique()
        .height
    )


def _apply_filter(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("filter_pass") == True)


def _write_csv(df: pl.DataFrame, out_csv: Path, encoding: str) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(f"{out_csv.name}.tmp")
    csv_text = df.write_csv()
    with tmp.open("w", encoding=encoding, newline="") as f:
        f.write(csv_text)
    tmp.replace(out_csv)


def main() -> None:
    args = _make_parser().parse_args()
    in_csv = Path(args.in_csv)
    event_xlsm = Path(args.event_xlsm) if args.event_xlsm else _default_event_xlsm_from_config(Path(args.config))
    out_csv = Path(args.out_csv)

    if not in_csv.exists():
        raise FileNotFoundError(f"input csv not found: {in_csv}")
    if not event_xlsm.exists():
        raise FileNotFoundError(f"event_xlsm not found: {event_xlsm}")

    base = _load_input_csv(in_csv)
    meta = _load_meta_with_age_group(event_xlsm)
    platform = _load_platform_trial_meta(event_xlsm)
    merged = _refresh_trial_metadata(base, meta, platform)
    unmatched_trials = _count_unmatched_trials(merged)

    filtered = add_dominance_alias_columns(_apply_filter(merged))
    _write_csv(filtered, out_csv, args.encoding)
    output_subjects = filtered.select(pl.col("subject").n_unique()).item()

    if unmatched_trials:
        print(f"[WARN] apply_post_filter_from_meta unmatched_trials={unmatched_trials}")
    print(
        "[OK] apply_post_filter_from_meta "
        f"input_rows={base.height}, output_rows={filtered.height}, "
        f"output_subjects={output_subjects}, output={out_csv}"
    )


if __name__ == "__main__":
    main()
