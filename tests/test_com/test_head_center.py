"""Tests for the reusable four-marker geometric head center."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from replace_v3d.com import compute_head_center
from replace_v3d.com import joint_centers


def test_compute_head_center_averages_the_four_named_markers() -> None:
    labels = ["RBHD", "EXTRA", "LFHD", "LBHD", "RFHD"]
    points = np.array(
        [
            [
                [4.0, 4.0, 4.0],
                [99.0, 99.0, 99.0],
                [0.0, 0.0, 0.0],
                [0.0, 4.0, 4.0],
                [4.0, 0.0, 0.0],
            ],
            [
                [10.0, 7.0, 9.0],
                [99.0, 99.0, 99.0],
                [-2.0, 1.0, 3.0],
                [6.0, 5.0, 7.0],
                [2.0, 3.0, 5.0],
            ],
        ]
    )

    actual = compute_head_center(points, labels)

    np.testing.assert_array_equal(actual, np.array([[2.0, 2.0, 2.0], [4.0, 4.0, 6.0]]))


def test_compute_head_center_reports_a_missing_required_marker() -> None:
    labels = ["LFHD", "RFHD", "LBHD"]
    points = np.zeros((2, len(labels), 3))

    with pytest.raises(KeyError, match="Required marker not found: RBHD"):
        compute_head_center(points, labels)


def test_compute_joint_centers_delegates_head_center_to_shared_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = [
        "LASI",
        "RASI",
        "LPSI",
        "RPSI",
        "C7",
        "LKNE",
        "RKNE",
        "LShin_3",
        "RShin_3",
        "LANK",
        "RANK",
        "LFoot_3",
        "RFoot_3",
        "LELB",
        "RELB",
        "LUArm_3",
        "RUArm_3",
        "LWRA",
        "LWRB",
        "RWRA",
        "RWRB",
    ]
    points = np.zeros((2, len(labels), 3))
    marker_positions = {
        "LASI": [-1.0, 0.0, 0.0],
        "RASI": [1.0, 0.0, 0.0],
        "LPSI": [-1.0, -1.0, 0.0],
        "RPSI": [1.0, -1.0, 0.0],
    }
    for marker, position in marker_positions.items():
        points[:, labels.index(marker), :] = position

    expected = np.full((2, 3), 7.0)

    def fake_head_center(actual_points: np.ndarray, actual_labels: list[str]) -> np.ndarray:
        assert actual_points is points
        assert actual_labels is labels
        return expected

    monkeypatch.setattr(joint_centers, "compute_head_center", fake_head_center)

    result = joint_centers.compute_joint_centers(points, labels)

    assert result["head_center"] is expected
