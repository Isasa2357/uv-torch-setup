"""Select and install PyTorch in a locked uv project."""

from .project import DetectionResult, MissingLockWarning, SetupError, detect, install

__all__ = ["DetectionResult", "MissingLockWarning", "SetupError", "detect", "install"]
