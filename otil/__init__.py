"""OTIL: Only Transmit Informative Latents, layered on top of MIT-Han-Lab DistriFusion.

This package is purely additive -- it does not modify the installed `distrifuser`
sources. See `otil.patches` for how the required behaviour changes are applied at
runtime.
"""

from .presets import PRESETS, OTILConfig, add_arguments, resolve_config

__all__ = ["OTILConfig", "PRESETS", "add_arguments", "resolve_config"]
