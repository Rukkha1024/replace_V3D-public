from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str, filename: str):
    spec = spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("module_name", "filename", "expected_dominant_sides"),
    [
        ("batch_export_script", "01_run_batch_all_timeseries_csv.py", ["RIGHT", "L"]),
        ("post_filter_script", "02_apply_post_filter_from_meta.py", ["R", "L"]),
    ],
)
def test_batch_scripts_load_english_metadata_keys(
    tmp_path: Path,
    module_name: str,
    filename: str,
    expected_dominant_sides: list[str],
) -> None:
    workbook = tmp_path / f"{module_name}.xlsx"
    meta = pd.DataFrame(
        {
            "subject": ["age", "dominant_side"],
            "S001": [25, "RIGHT"],
            "S002": [65, "L"],
        }
    )
    with pd.ExcelWriter(workbook) as writer:
        meta.to_excel(writer, sheet_name="meta", index=False)

    module = _load_script(module_name, filename)
    result = module._load_meta_with_age_group(workbook).sort("subject")

    assert result["subject"].to_list() == ["S001", "S002"]
    assert result["age_group"].to_list() == ["young", "old"]
    assert result["dominant_side"].to_list() == expected_dominant_sides
