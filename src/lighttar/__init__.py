"""LightTAR: target-aware numeric features for the text and image columns of a table, from frozen encoders."""

from ._columns import detect_image_columns, detect_text_columns
from ._version import __version__
from .table import LightTAR

__all__ = ["LightTAR", "detect_image_columns", "detect_text_columns", "__version__"]
