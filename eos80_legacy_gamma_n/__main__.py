"""Run the built-in check values with ``python -m eos80_legacy_gamma_n``."""
import sys

from .core import _self_check

sys.exit(0 if _self_check() else 1)
