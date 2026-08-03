from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from replace_v3d.io.events_excel import (
    _read_excel_cached,
    load_subject_body_mass_kg,
    load_subject_leg_length_cm,
    resolve_subject_from_token,
)


def test_english_metadata_keys_drive_subject_and_anthropometric_lookup(tmp_path: Path) -> None:
    workbook = tmp_path / "events.xlsx"
    meta = pd.DataFrame(
        {
            "subject": ["initial", "age", "body_mass_kg", "leg_length_cm", "dominant_side"],
            "S001": ["SYN", 25, 70.5, 92.0, "RIGHT"],
        }
    )
    platform = pd.DataFrame({"subject": ["S001"]})

    with pd.ExcelWriter(workbook) as writer:
        platform.to_excel(writer, sheet_name="platform", index=False)
        meta.to_excel(writer, sheet_name="meta", index=False)

    _read_excel_cached.cache_clear()

    assert resolve_subject_from_token(workbook, "SYN") == "S001"
    assert load_subject_body_mass_kg(workbook, "S001") == 70.5
    assert load_subject_leg_length_cm(workbook, "S001") == 92.0
