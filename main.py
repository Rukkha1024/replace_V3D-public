"""Run the batch export entrypoint with compact console logs.

This wrapper validates key inputs, runs the batch script,
prints short status updates, and emits a one-line MD5 summary
when a reference directory is provided.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

# Allow running package imports without installation.
_REPO_ROOT = Path(__file__).resolve().parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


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


def _print_status(tag: str, message: str) -> None:
    print(f"[{tag:<5}] {message}")


def _print_detail(key: str, value: object) -> None:
    print(f"  {key}: {value}")


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_failure_reason(output_text: str) -> tuple[str, str | None, str | None]:
    if "Output already exists:" in output_text:
        return "output file already exists", "rerun with --overwrite", None
    if "required package 'fastexcel' not found" in output_text:
        return "missing Python dependency: fastexcel", "pip install fastexcel", None

    lines = [line.strip() for line in output_text.splitlines() if line.strip()]
    if lines:
        tail = " | ".join(lines[-3:])
        return lines[-1], None, tail
    return "command failed", None, None


def _extract_success_summary(output_text: str) -> str | None:
    processed = None
    skipped = None
    for line in output_text.splitlines():
        text = line.strip()
        if "Processed files:" in text:
            processed = text.split("Processed files:", 1)[1].strip()
        elif "Skipped files:" in text:
            skipped = text.split("Skipped files:", 1)[1].strip()

    parts: list[str] = []
    if processed is not None:
        parts.append(f"processed={processed}")
    if skipped is not None:
        parts.append(f"skipped={skipped}")
    if parts:
        return ", ".join(parts)
    return None


def _extract_warning_summary(output_text: str) -> str | None:
    warning_lines = [
        line.strip()
        for line in output_text.splitlines()
        if "WARNING" in line or line.strip().startswith("Warning:")
    ]
    if not warning_lines:
        return None

    last_warning = warning_lines[-1]
    if ": " in last_warning:
        last_warning = last_warning.split(": ", 1)[1].strip()
    if len(warning_lines) == 1:
        return last_warning
    return f"{len(warning_lines)} warnings; last: {last_warning}"


def _run_command(cmd: list[str], *, step_name: str, on_error: str) -> tuple[bool, str]:
    try:
        _print_status("RUN", f"Launching {step_name}")
        result = subprocess.run(cmd, check=True, text=True, capture_output=True)
        output_text = "\n".join(
            part.strip()
            for part in (result.stdout, result.stderr)
            if isinstance(part, str) and part.strip()
        )
        return True, output_text
    except subprocess.CalledProcessError as exc:
        _print_status("FAIL", f"{step_name} failed")
        _print_detail("exit_code", exc.returncode)
        output_text = "\n".join(
            part.strip()
            for part in (exc.stdout, exc.stderr, exc.output)
            if isinstance(part, str) and part.strip()
        )
        reason, action, detail = _extract_failure_reason(output_text)
        _print_detail("reason", reason)
        if action:
            _print_detail("action", action)
        if detail and detail != reason:
            _print_detail("detail", detail)
        if on_error == "abort":
            raise RuntimeError(f"{step_name} failed") from exc
        return False, output_text


def _relative_reference_path(path: Path, output_root: Path) -> Path:
    try:
        return path.relative_to(output_root)
    except ValueError:
        return path.name


def _compare_md5(outputs: list[Path], reference_dir: Path, output_root: Path) -> bool:
    if not outputs:
        _print_status("MD5", "skipped")
        return False
    if not reference_dir.exists():
        _print_status("MD5", f"skipped (reference directory not found: {reference_dir})")
        return False

    ok = 0
    mismatch = 0
    missing = 0

    for out in outputs:
        output_hash = _md5_of_file(out)
        rel = _relative_reference_path(out, output_root)
        ref = reference_dir / rel
        if not ref.exists():
            alt = reference_dir / out.name
            ref = alt
        if not ref.exists():
            missing += 1
            continue
        ref_hash = _md5_of_file(ref)
        if output_hash == ref_hash:
            ok += 1
        else:
            mismatch += 1

    _print_status("MD5", f"ok={ok} mismatch={mismatch} missing_ref={missing}")
    return mismatch == 0 and missing == 0


def _prepare_output_path(path: Path, *, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.name}.bak_{timestamp}")
    path.replace(backup_path)
    _print_status("BACK", f"Existing output backed up: {backup_path}")


def _build_stage_raw_csv_path(out_csv: Path) -> Path:
    return out_csv.with_name(f".{out_csv.stem}.stage_raw{out_csv.suffix}")


def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Batch export unified time series CSV (MOS/COM/xCOM/BOS + joint angles + forceplate raw + joint moments)."
    )
    p.add_argument("--c3d_dir", default=str(_REPO_ROOT / "data" / "all_data"))
    p.add_argument(
        "--event_xlsm",
        default=None,
        help="Event workbook path (default: config.yaml forceplate.platform_motion.event_xlsm_source).",
    )
    p.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config.yaml"),
        help="Config YAML path (forceplate/plot options).",
    )
    p.add_argument("--out_dir", default=str(_REPO_ROOT / "output"))
    p.add_argument(
        "--out_csv",
        default=str(_REPO_ROOT / "output" / "all_trials_timeseries.csv"),
        help="Batch output CSV path (default: output/all_trials_timeseries.csv).",
    )
    p.add_argument("--pre_frames", type=int, default=100)
    p.add_argument("--encoding", default="utf-8-sig")
    p.add_argument("--overwrite", action="store_true", help="Overwrite batch timeseries CSV.")
    p.add_argument("--skip_unmatched", action="store_true", help="Pass unmatched cases in batch export.")
    p.add_argument(
        "--meta_prefilter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run post-batch metadata filtering after raw export "
            "(default: enabled)."
        ),
    )
    p.add_argument("--on_error", choices=["continue", "abort"], default="continue")
    p.add_argument("--md5_reference_dir", default=None, help="Optional reference directory for MD5 compare.")
    p.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Limit number of C3D files for batch export (for quick checks).",
    )
    return p


def main() -> None:
    args = _make_parser().parse_args()

    c3d_dir = Path(args.c3d_dir)
    config_path = Path(args.config)
    event_xlsm = Path(args.event_xlsm) if args.event_xlsm else _default_event_xlsm_from_config(config_path)
    out_dir = Path(args.out_dir)
    out_csv = Path(args.out_csv)
    md5_reference_dir: Optional[Path] = Path(args.md5_reference_dir) if args.md5_reference_dir else None

    if not event_xlsm.exists():
        raise FileNotFoundError(f"event_xlsm not found: {event_xlsm}")

    out_dir.mkdir(parents=True, exist_ok=True)
    scripts_root = _REPO_ROOT / "scripts"
    produced: list[Path] = []

    if not c3d_dir.exists():
        raise FileNotFoundError(f"C3D directory not found: {c3d_dir}")

    _print_status("START", "replace_V3D batch export")
    stage_raw_csv = _build_stage_raw_csv_path(out_csv) if args.meta_prefilter else out_csv
    if args.meta_prefilter and out_csv.exists() and (not args.overwrite):
        raise FileExistsError(f"Output already exists: {out_csv}. Use --overwrite to replace it.")
    if stage_raw_csv.exists():
        stage_raw_csv.unlink()

    batch_cmd = [
        sys.executable,
        str(scripts_root / "01_run_batch_all_timeseries_csv.py"),
        "--c3d_dir",
        str(c3d_dir),
        "--event_xlsm",
        str(event_xlsm),
        "--config",
        str(args.config),
        "--out_csv",
        str(stage_raw_csv),
        "--pre_frames",
        str(args.pre_frames),
        "--encoding",
        str(args.encoding),
    ]
    if args.skip_unmatched:
        batch_cmd.append("--skip_unmatched")
    if args.overwrite or args.meta_prefilter:
        batch_cmd.append("--overwrite")
    if args.max_files is not None:
        batch_cmd.extend(["--max_files", str(int(args.max_files))])

    try:
        command_ok, command_output = _run_command(
            batch_cmd,
            step_name="batch_all_timeseries",
            on_error=args.on_error,
        )
        if command_ok:
            if stage_raw_csv.exists():
                success_summary = _extract_success_summary(command_output)
                if success_summary:
                    _print_status("OK", f"batch_all_timeseries ({success_summary})")
                else:
                    _print_status("OK", "batch_all_timeseries")
                warning_summary = _extract_warning_summary(command_output)
                if warning_summary:
                    _print_status("WARN", warning_summary)
            else:
                _print_status("FAIL", "Batch export finished but output file was not created")
                _print_detail("reason", "expected output file was not created")

        if command_ok and args.meta_prefilter and stage_raw_csv.exists():
            _prepare_output_path(out_csv, overwrite=args.overwrite)
            filter_cmd = [
                sys.executable,
                str(scripts_root / "02_apply_post_filter_from_meta.py"),
                "--in_csv",
                str(stage_raw_csv),
                "--event_xlsm",
                str(event_xlsm),
                "--out_csv",
                str(out_csv),
                "--encoding",
                str(args.encoding),
            ]
            filter_ok, filter_output = _run_command(
                filter_cmd,
                step_name="post_filter_from_meta",
                on_error=args.on_error,
            )
            if filter_ok:
                if out_csv.exists():
                    produced.append(out_csv)
                    filter_summary = " ".join(
                        line.strip()
                        for line in filter_output.splitlines()
                        if line.strip().startswith("[OK] apply_post_filter_from_meta")
                    )
                    if filter_summary:
                        _print_status("OK", filter_summary.replace("[OK] ", "", 1))
                    else:
                        _print_status("OK", "post_filter_from_meta")
                else:
                    _print_status("FAIL", "Post-filter finished but output file was not created")
                    _print_detail("reason", "expected filtered output file was not created")
        elif command_ok and (not args.meta_prefilter) and out_csv.exists():
            produced.append(out_csv)
    finally:
        if args.meta_prefilter and stage_raw_csv.exists():
            stage_raw_csv.unlink()

    validation_ok = bool(produced)
    if md5_reference_dir is not None:
        validation_ok = _compare_md5(produced, md5_reference_dir, out_dir)

    if produced and validation_ok:
        _print_status("DONE", "Pipeline finished successfully")
    else:
        _print_status("DONE", "Pipeline finished with errors")


if __name__ == "__main__":
    main()
