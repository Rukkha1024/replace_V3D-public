"""Generate a small synthetic trial table for public examples.

The values are deterministic and do not come from a participant.
The output uses the repository's UTF-8 with BOM convention.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path


def build_rows() -> list[dict[str, object]]:
    """Return deterministic synthetic COM and BoS time-series rows."""
    rows: list[dict[str, object]] = []
    for subject_index, subject in enumerate(("S001", "S002"), start=1):
        for frame in range(101):
            time_s = (frame - 50) / 100.0
            phase = time_s * math.pi * 2.0
            rows.append(
                {
                    "subject": subject,
                    "velocity": 60,
                    "trial": 1,
                    "step_TF": subject_index == 1,
                    "state": "synthetic",
                    "MocapFrame": frame,
                    "time_from_platform_onset_s": time_s,
                    "COM_X": 0.01 * math.sin(phase),
                    "COM_Y": 0.005 * math.cos(phase),
                    "BOS_minX": -0.12,
                    "BOS_maxX": 0.18,
                    "BOS_minY": -0.08,
                    "BOS_maxY": 0.08,
                }
            )
    return rows


def main() -> None:
    """Write the synthetic example beneath examples/generated/."""
    output_path = Path(__file__).resolve().parent / "generated" / "synthetic_trial.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output_path)


if __name__ == "__main__":
    main()
