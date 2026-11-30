"""Alias of tfopt.processing.tfseries (kept for repository scripts; the package ships tfopt.processing)."""
import sys

from tfopt.processing import tfseries as _module

sys.modules[__name__] = _module
