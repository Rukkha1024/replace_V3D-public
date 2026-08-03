"""Reject private data and common credentials from a public release.

The check scans Git-tracked paths and readable text content.
It is intentionally conservative and complements manual review.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_ROOTS = {"data", "output", "outputs", "analysis", "archive", ".agents", ".claude", ".vscode"}
FORBIDDEN_SUFFIXES = {
    ".c3d",
    ".csv",
    ".feather",
    ".gif",
    ".html",
    ".jpeg",
    ".jpg",
    ".md5",
    ".mot",
    ".npy",
    ".npz",
    ".parquet",
    ".pdf",
    ".pickle",
    ".pkl",
    ".png",
    ".svg",
    ".trc",
    ".tsv",
    ".xls",
    ".xlsm",
    ".xlsx",
}
CONTENT_PATTERNS = {
    "absolute user path": re.compile(r"(?:/home/|/mnt/c/Users/|[A-Za-z]:\\\\Users\\\\)"),
    "dated participant filename": re.compile(r"\b\d{6}_[^/\s]+_(?:perturb|static)\b", re.IGNORECASE),
    "Hangul text": re.compile(r"[\uac00-\ud7a3]"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    "OpenAI token": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
}


def tracked_paths() -> list[Path]:
    """Return paths tracked by the current Git repository."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [ROOT / raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw]


def main() -> int:
    """Print release violations and return a nonzero status on failure."""
    violations: list[str] = []
    for path in tracked_paths():
        relative = path.relative_to(ROOT)
        if relative.parts and relative.parts[0].lower() in FORBIDDEN_ROOTS:
            violations.append(f"forbidden root: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"forbidden suffix: {relative}")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError):
            continue
        for label, pattern in CONTENT_PATTERNS.items():
            if relative == Path("scripts/check_public_release.py") and label != "Hangul text":
                continue
            if pattern.search(text):
                violations.append(f"{label}: {relative}")

    if violations:
        print("Public release check failed:")
        for item in sorted(set(violations)):
            print(f"- {item}")
        return 1
    print(f"Public release check passed: {len(tracked_paths())} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
