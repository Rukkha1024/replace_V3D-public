from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_public_release import CONTENT_PATTERNS


def test_public_release_check_rejects_hangul_text() -> None:
    pattern = CONTENT_PATTERNS["Hangul text"]

    assert pattern.search(chr(0xD55C))
    assert pattern.search("English " + chr(0xAE00))
    assert pattern.search("English only") is None
