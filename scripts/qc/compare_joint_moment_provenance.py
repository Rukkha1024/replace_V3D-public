"""Summarize provenance-related CSV differences for joint-moment QC.

Compares a before/after batch export on shared row keys, reports row-key
stability, family-level mismatch counts, and writes a flat CSV summary.
Use this for provenance checks where whole-file MD5 may be too strict.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import polars as pl


KEYS = ["subject", "velocity", "trial", "MocapFrame"]
JOINT_MOMENT_PATTERN = re.compile(r"_ref_[XYZ]_Nm$")


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_joint_moment_col(name: str) -> bool:
    return bool(JOINT_MOMENT_PATTERN.search(str(name)))


def _is_forceplate_family_col(name: str) -> bool:
    prefixes = (
        "FP",
        "GRF_",
        "GRM_",
        "COP_",
        "AnkleTorque",
        "FP_origin_",
        "L_ankleJC_",
        "R_ankleJC_",
        "AnkleMid_",
        "inverse_dynamics_",
        "platform_motion_",
        "PlatformDisp_",
        "PlatformVel_",
        "PlatformAcc_",
        "time_from_platform_onset_s",
    )
    return str(name).startswith(prefixes)


def _numeric_dtype(dtype: pl.DataType) -> bool:
    return dtype in {
        pl.Float32,
        pl.Float64,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    }


def _mismatch_expr(before_col: str, after_col: str, *, dtype: pl.DataType, abs_tol: float) -> pl.Expr:
    if _numeric_dtype(dtype):
        before_f = pl.col(before_col).cast(pl.Float64)
        after_f = pl.col(after_col).cast(pl.Float64)
        return (
            pl.when(before_f.is_null() & after_f.is_null())
            .then(pl.lit(False))
            .when(before_f.is_null() != after_f.is_null())
            .then(pl.lit(True))
            .when(before_f.is_nan() & after_f.is_nan())
            .then(pl.lit(False))
            .otherwise((after_f - before_f).abs() > float(abs_tol))
        )
    return (
        pl.when(pl.col(before_col).is_null() & pl.col(after_col).is_null())
        .then(pl.lit(False))
        .when(pl.col(before_col).is_null() != pl.col(after_col).is_null())
        .then(pl.lit(True))
        .otherwise(pl.col(before_col) != pl.col(after_col))
    )


def _summarize_family(
    joined: pl.DataFrame,
    before: pl.DataFrame,
    *,
    before_columns: list[str],
    after_columns: list[str],
    family_name: str,
    abs_tol: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    total_mismatches = 0
    changed_columns = 0
    before_set = set(before_columns)
    after_set = set(after_columns)
    common_columns = sorted(before_set & after_set)

    for col in sorted(before_set - after_set):
        changed_columns += 1
        rows.append(
            {
                "section": family_name,
                "metric": "missing_in_after",
                "name": col,
                "value": 1,
                "note": "",
            }
        )

    for col in sorted(after_set - before_set):
        changed_columns += 1
        rows.append(
            {
                "section": family_name,
                "metric": "missing_in_before",
                "name": col,
                "value": 1,
                "note": "",
            }
        )

    for col in common_columns:
        after_col = f"{col}_after"
        if after_col not in joined.columns:
            continue
        mismatch_n = int(
            joined.select(
                _mismatch_expr(col, after_col, dtype=before.schema[col], abs_tol=abs_tol)
                .cast(pl.Int64)
                .fill_null(0)
                .sum()
            ).item()
        )
        if mismatch_n > 0:
            changed_columns += 1
            total_mismatches += mismatch_n
        rows.append(
            {
                "section": family_name,
                "metric": "column_mismatch_n",
                "name": col,
                "value": mismatch_n,
                "note": "",
            }
        )

    rows.append(
        {
            "section": family_name,
            "metric": "changed_columns",
            "name": "__family__",
            "value": changed_columns,
            "note": "",
        }
    )
    rows.append(
        {
            "section": family_name,
            "metric": "total_mismatches",
            "name": "__family__",
            "value": total_mismatches,
            "note": "",
        }
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before_csv", required=True)
    parser.add_argument("--after_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--abs_tol", type=float, default=1e-12)
    parser.add_argument("--encoding", default="utf-8-sig")
    args = parser.parse_args()

    before_path = Path(args.before_csv)
    after_path = Path(args.after_csv)
    out_csv = Path(args.out_csv)
    include_bom = str(args.encoding).lower().replace("_", "-") == "utf-8-sig"

    if not before_path.exists():
        raise FileNotFoundError(f"before_csv not found: {before_path}")
    if not after_path.exists():
        raise FileNotFoundError(f"after_csv not found: {after_path}")

    before = pl.read_csv(before_path)
    after = pl.read_csv(after_path)
    for key in KEYS:
        if key not in before.columns or key not in after.columns:
            raise ValueError(f"Key column missing in before/after CSV: {key}")

    before_keys = before.select(KEYS)
    after_keys = after.select(KEYS)
    before_only_n = int(before_keys.join(after_keys, on=KEYS, how="anti").height)
    after_only_n = int(after_keys.join(before_keys, on=KEYS, how="anti").height)
    joined = before.join(after, on=KEYS, how="inner", suffix="_after")
    if joined.is_empty():
        raise RuntimeError("No overlapping rows between before/after CSVs.")

    before_non_keys = [col for col in before.columns if col not in KEYS]
    after_non_keys = [col for col in after.columns if col not in KEYS]
    before_joint_moment_cols = [col for col in before_non_keys if _is_joint_moment_col(col)]
    after_joint_moment_cols = [col for col in after_non_keys if _is_joint_moment_col(col)]
    before_forceplate_cols = [col for col in before_non_keys if _is_forceplate_family_col(col)]
    after_forceplate_cols = [col for col in after_non_keys if _is_forceplate_family_col(col)]
    before_unrelated_cols = [
        col for col in before_non_keys if col not in set(before_joint_moment_cols) and col not in set(before_forceplate_cols)
    ]
    after_unrelated_cols = [
        col for col in after_non_keys if col not in set(after_joint_moment_cols) and col not in set(after_forceplate_cols)
    ]

    rows: list[dict[str, object]] = [
        {
            "section": "meta",
            "metric": "before_rows",
            "name": "__rows__",
            "value": int(before.height),
            "note": str(before_path),
        },
        {
            "section": "meta",
            "metric": "after_rows",
            "name": "__rows__",
            "value": int(after.height),
            "note": str(after_path),
        },
        {
            "section": "row_keys",
            "metric": "inner_rows",
            "name": "__rows__",
            "value": int(joined.height),
            "note": "",
        },
        {
            "section": "row_keys",
            "metric": "before_only_rows",
            "name": "__rows__",
            "value": before_only_n,
            "note": "",
        },
        {
            "section": "row_keys",
            "metric": "after_only_rows",
            "name": "__rows__",
            "value": after_only_n,
            "note": "",
        },
        {
            "section": "md5",
            "metric": "before_md5",
            "name": before_path.name,
            "value": _md5_of_file(before_path),
            "note": "",
        },
        {
            "section": "md5",
            "metric": "after_md5",
            "name": after_path.name,
            "value": _md5_of_file(after_path),
            "note": "",
        },
    ]

    rows.extend(
        _summarize_family(
            joined,
            before,
            before_columns=before_joint_moment_cols,
            after_columns=after_joint_moment_cols,
            family_name="joint_moment",
            abs_tol=float(args.abs_tol),
        )
    )
    rows.extend(
        _summarize_family(
            joined,
            before,
            before_columns=before_forceplate_cols,
            after_columns=after_forceplate_cols,
            family_name="forceplate_related",
            abs_tol=float(args.abs_tol),
        )
    )
    rows.extend(
        _summarize_family(
            joined,
            before,
            before_columns=before_unrelated_cols,
            after_columns=after_unrelated_cols,
            family_name="unrelated",
            abs_tol=float(args.abs_tol),
        )
    )

    family_summary: dict[str, dict[str, int]] = {}
    for row in rows:
        if str(row["section"]) in {"joint_moment", "forceplate_related", "unrelated"} and str(row["metric"]) in {
            "changed_columns",
            "total_mismatches",
        }:
            family_summary.setdefault(str(row["section"]), {})[str(row["metric"])] = int(row["value"])

    verdict_note = (
        "Static/runtime audit says joint moments consume the corrected forceplate "
        "bundle (grf_lab, grm_lab_at_fp_origin, cop_x_m, cop_y_m). Public "
        "platform-corrected COM/xCOM exports are adjacent outputs, not direct "
        "joint-moment inputs. This row reports whether the before/after compare "
        "also supports that claim without row-key drift or family-level changes."
    )
    verdict_value = (
        "supported_by_compare"
        if (
            before_only_n == 0
            and after_only_n == 0
            and family_summary.get("joint_moment", {}).get("changed_columns", 0) == 0
            and family_summary.get("joint_moment", {}).get("total_mismatches", 0) == 0
            and family_summary.get("forceplate_related", {}).get("changed_columns", 0) == 0
            and family_summary.get("forceplate_related", {}).get("total_mismatches", 0) == 0
        )
        else "needs_manual_review"
    )
    rows.append(
        {
            "section": "verdict",
            "metric": "provenance",
            "name": "joint_moment_input_boundary",
            "value": verdict_value,
            "note": verdict_note,
        }
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out_csv, include_bom=include_bom)

    print("[OK] joint moment provenance comparison complete")
    print(f"     before_rows: {before.height}")
    print(f"     after_rows:  {after.height}")
    print(f"     inner_rows:  {joined.height}")
    print(f"     out_csv:     {out_csv}")


if __name__ == "__main__":
    main()
