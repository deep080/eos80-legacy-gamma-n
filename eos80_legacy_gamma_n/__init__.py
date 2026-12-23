"""Neutral density gamma_n (Jackett & McDougall, 1997) in pure Python/NumPy.

A drop-in replacement for the TEOS-10 MATLAB function ``eos80_legacy_gamma_n``::

    from eos80_legacy_gamma_n import gamma_n
    g = gamma_n(SP, t, p, long, lat)

See ``README.md`` and ``NOTICE.md`` in the project root for usage and attribution.
"""

from .core import _self_check, build_data_file, gamma_n, gamma_n_from_SA_CT

__version__ = "1.0.0"
__all__ = ["gamma_n", "gamma_n_from_SA_CT", "build_data_file"]
