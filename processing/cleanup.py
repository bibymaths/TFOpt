"""Alias of tfopt.processing.cleanup (kept for repository scripts; the package ships tfopt.processing)."""
import sys

from tfopt.processing import cleanup as _module

sys.modules[__name__] = _module
