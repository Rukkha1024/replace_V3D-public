from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from replace_v3d.io.c3d_reader import _strip_optitrack_prefix


def test_strip_optitrack_prefix_accepts_colon_prefixed_labels():
    assert _strip_optitrack_prefix("000000:SYN_LASI") == "LASI"
    assert _strip_optitrack_prefix("000000:SYN_RPSI") == "RPSI"


def test_strip_optitrack_prefix_still_accepts_underscore_prefixed_labels():
    assert _strip_optitrack_prefix("000000_SYN_LASI") == "LASI"
    assert _strip_optitrack_prefix("000000_SYN_RPSI") == "RPSI"
