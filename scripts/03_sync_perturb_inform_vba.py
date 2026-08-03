from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from typing import Iterable

import xlwings as xw
import yaml


ERROR_TOKENS = {"#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!", "#REF!", "#VALUE!"}
MODULE_SOURCES = {
    "Module1": "vba_filter_pass.bas",
    "Module21": "vba_report_generator.bas",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_event_xlsm_from_config(config_path: Path) -> Path:
    """Read the default workbook path from pipeline config."""
    root = repo_root()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig")) or {}
    motion = ((raw.get("forceplate") or {}).get("platform_motion") or {})
    value = motion.get("event_xlsm_source")
    if not value:
        return (root / "data" / "perturb_inform.xlsm").resolve()
    workbook = Path(str(value))
    if not workbook.is_absolute():
        workbook = (root / workbook).resolve()
    return workbook


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Sync VBA modules into perturb_inform.xlsm and run macros.")
    parser.add_argument(
        "--workbook",
        type=Path,
        default=None,
        help="Target workbook path (default: config.yaml forceplate.platform_motion.event_xlsm_source).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "config.yaml",
        help="Config YAML path used when --workbook is omitted.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=root / "data" / "perturb_inform - copy.xlsm",
        help="Reference workbook for MD5 comparison.",
    )
    parser.add_argument(
        "--run-macros",
        action="store_true",
        help="Run UpdateFilterPass and RunIntegratedAnalysis after syncing modules.",
    )
    args = parser.parse_args()
    if args.workbook is None:
        args.workbook = default_event_xlsm_from_config(args.config)
    return args


def short_path(path: Path) -> str:
    path = path.resolve()
    buffer_len = 260
    while True:
        buffer = ctypes.create_unicode_buffer(buffer_len)
        result = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, buffer_len)
        if result == 0:
            return str(path)
        if result < buffer_len:
            return buffer.value
        buffer_len = result + 1


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_vba_module_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    cleaned: list[str] = []
    for line in text.splitlines():
        if line.startswith("Attribute VB_Name"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip() + "\n"


def sync_module(component, source_path: Path) -> None:
    code_module = component.CodeModule
    source_text = load_vba_module_text(source_path)
    current_text = code_module.Lines(1, code_module.CountOfLines) if code_module.CountOfLines else ""
    if current_text == source_text:
        return
    if code_module.CountOfLines:
        code_module.DeleteLines(1, code_module.CountOfLines)
    code_module.AddFromString(source_text)


def boolish(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().upper() in {"TRUE", "1", "Y", "YES"}
    return False


def first_blank_cells(values: list[list[object]], required_cells: Iterable[tuple[int, int]]) -> list[str]:
    blanks: list[str] = []
    for row_idx, col_idx in required_cells:
        try:
            value = values[row_idx][col_idx]
        except IndexError:
            blanks.append(f"r{row_idx + 1}c{col_idx + 1}: out-of-range")
            continue
        if value is None or (isinstance(value, str) and value.strip() == ""):
            blanks.append(f"r{row_idx + 1}c{col_idx + 1}")
    return blanks


def scan_error_tokens(values: list[list[object]]) -> list[str]:
    errors: list[str] = []
    for row_idx, row in enumerate(values, start=1):
        for col_idx, value in enumerate(row, start=1):
            if isinstance(value, str) and value in ERROR_TOKENS:
                errors.append(f"r{row_idx}c{col_idx}:{value}")
    return errors


def summarize_subject(platform_values: list[list[object]], subject_name: str) -> dict[str, object]:
    headers = platform_values[0]
    idx = {str(name).strip(): pos for pos, name in enumerate(headers)}
    subject_idx = idx["subject"]
    velocity_idx = idx["velocity"]
    trial_idx = idx["trial"]
    state_idx = idx["state"]
    step_idx = idx["step_TF"]
    filter_idx = idx["filter_pass"]

    per_velocity: dict[float, dict[str, object]] = {}
    total_true = 0
    for row in platform_values[1:]:
        if not isinstance(row, list) or len(row) <= filter_idx:
            continue
        subject = str(row[subject_idx]).strip() if row[subject_idx] is not None else ""
        if subject != subject_name:
            continue

        velocity = float(row[velocity_idx])
        summary = per_velocity.setdefault(
            velocity,
            {
                "velocity": velocity,
                "step": 0,
                "nonstep": 0,
                "true_rows": 0,
                "rows": [],
            },
        )

        step_tf = str(row[step_idx]).strip() if row[step_idx] is not None else ""
        if step_tf == "step":
            summary["step"] = int(summary["step"]) + 1
        elif step_tf == "nonstep":
            summary["nonstep"] = int(summary["nonstep"]) + 1

        passed = boolish(row[filter_idx])
        if passed:
            summary["true_rows"] = int(summary["true_rows"]) + 1
            total_true += 1

        summary["rows"].append(
            {
                "trial": row[trial_idx],
                "state": row[state_idx],
                "step_TF": step_tf,
                "filter_pass": passed,
            }
        )

    return {
        "subject": subject_name,
        "true_rows": total_true,
        "per_velocity": [per_velocity[key] for key in sorted(per_velocity)],
    }


def validate_workbook(book: xw.Book) -> dict:
    platform = book.sheets["platform"]
    report = book.sheets["report_meta_inform_mixed"]
    full_report = book.sheets["report_meta_inform"]

    platform_values = platform.used_range.value
    if not isinstance(platform_values, list) or not platform_values:
        raise RuntimeError("The platform sheet is empty.")
    headers = platform_values[0]
    filter_idx = headers.index("filter_pass")
    subject_idx = headers.index("subject")
    true_rows = 0
    true_subjects: set[str] = set()
    false_rows = 0
    for row in platform_values[1:]:
        if not isinstance(row, list) or len(row) <= filter_idx:
            continue
        subject = str(row[subject_idx]).strip() if row[subject_idx] is not None else ""
        if boolish(row[filter_idx]):
            true_rows += 1
            if subject:
                true_subjects.add(subject)
        else:
            false_rows += 1

    report_values = report.range("A1:T25").value
    report_values = report_values if isinstance(report_values, list) else [[report_values]]
    report_errors = scan_error_tokens(report_values)
    report_blanks = first_blank_cells(report_values, [(0, 0), (0, 1), (1, 0), (1, 1)])

    total_n = report.range("B2").value
    young_n = report.range("B3").value
    old_n = report.range("B4").value
    if total_n is None:
        raise RuntimeError("report_meta_inform_mixed!B2 is empty.")
    if young_n is None or old_n is None:
        raise RuntimeError("The demographic N value in report_meta_inform_mixed is empty.")
    if float(total_n) != float(young_n) + float(old_n):
        raise RuntimeError(
            f"report_meta_inform_mixed N mismatch: total={total_n}, young={young_n}, old={old_n}"
        )

    summary = {
        "filter_pass_true_rows": true_rows,
        "filter_pass_false_rows": false_rows,
        "filter_pass_true_subjects": sorted(true_subjects),
        "filter_pass_true_subject_count": len(true_subjects),
        "sample_subject": summarize_subject(platform_values, "S001"),
        "report_total_n": total_n,
        "report_young_n": young_n,
        "report_old_n": old_n,
        "report_trials_mean": report.range("B12").value,
        "report_step_mean": report.range("B13").value,
        "report_nonstep_mean": report.range("B14").value,
        "report_velocity_mean": report.range("B15").value,
        "report_errors": report_errors,
        "report_required_blanks": report_blanks,
        "report_preview": report.range("A1:D4").value,
        "full_report_trials_mean": full_report.range("B12").value,
        "full_report_step_mean": full_report.range("B13").value,
        "full_report_nonstep_mean": full_report.range("B14").value,
        "full_report_velocity_mean": full_report.range("B15").value,
    }
    return summary


def main() -> None:
    args = parse_args()
    root = repo_root()
    workbook_path = args.workbook.resolve()
    reference_path = args.reference.resolve()

    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    before_md5 = md5(workbook_path)
    reference_md5 = md5(reference_path) if reference_path.exists() else None

    app = xw.App(visible=False, add_book=False)
    app.display_alerts = False
    app.screen_updating = False
    try:
        book = app.books.open(short_path(workbook_path))
        try:
            vbproject = book.api.VBProject
            for component_name, source_name in MODULE_SOURCES.items():
                component = vbproject.VBComponents(component_name)
                sync_module(component, root / "scripts" / source_name)

            if args.run_macros:
                book.macro("UpdateFilterPassSilent")()
                book.macro("RunIntegratedAnalysisSilent")()

            book.save()
        finally:
            book.close()

        reopened = app.books.open(short_path(workbook_path))
        try:
            summary = validate_workbook(reopened)
        finally:
            reopened.close()
    finally:
        app.quit()

    after_md5 = md5(workbook_path)
    result = {
        "workbook": str(workbook_path),
        "reference": str(reference_path) if reference_path.exists() else None,
        "before_md5": before_md5,
        "after_md5": after_md5,
        "reference_md5": reference_md5,
        "changed_vs_before": before_md5 != after_md5,
        "same_as_reference": reference_md5 == after_md5 if reference_md5 else None,
        "validation": summary,
    }
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
