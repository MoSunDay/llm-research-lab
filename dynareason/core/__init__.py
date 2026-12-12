"""DynaReason Tier-0 ultra-small frozen reasoning core (pure functional, zero classes)."""

from .backbone_presets import (
    BACKBONE_PRESETS,
    backbone_param_summary,
    freeze_backbone_params,
    get_backbone_config,
    init_looped_backbone_params,
)
from .looped_backbone import (
    compute_ponder_kl_loss,
    looped_backbone_forward,
    looped_backbone_step,
    rms_norm,
)

__all__ = [
    "BACKBONE_PRESETS",
    "backbone_param_summary",
    "compute_ponder_kl_loss",
    "freeze_backbone_params",
    "get_backbone_config",
    "init_looped_backbone_params",
    "looped_backbone_forward",
    "looped_backbone_step",
    "rms_norm",
]
