"""Joint angle variables (Visual3D-like 3D, plus simple sagittal angles)."""

from .sagittal import LowerLimbAngles, compute_lower_limb_angles
from .v3d_joint_angles import (
    SegmentFrames,
    UpperBodyStaticNormalizedAngles3D,
    UpperBodyStaticReference,
    V3DJointAngles3D,
    compute_upper_body_static_normalized_angles,
    compute_upper_body_static_reference,
    compute_v3d_joint_angles_3d,
)
from .postprocess import JointAnglePostprocessMeta, postprocess_joint_angles

__all__ = [
    "LowerLimbAngles",
    "compute_lower_limb_angles",
    "SegmentFrames",
    "UpperBodyStaticReference",
    "UpperBodyStaticNormalizedAngles3D",
    "V3DJointAngles3D",
    "compute_v3d_joint_angles_3d",
    "compute_upper_body_static_reference",
    "compute_upper_body_static_normalized_angles",
    "JointAnglePostprocessMeta",
    "postprocess_joint_angles",
]
