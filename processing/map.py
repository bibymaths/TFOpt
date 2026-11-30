"""Alias of tfopt.processing.map (kept for repository scripts; the package ships tfopt.processing)."""
import sys

from tfopt.processing import map as _module

sys.modules[__name__] = _module
