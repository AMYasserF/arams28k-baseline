"""Unified V3 Experiment: Asymmetric LayerNorm ConvNeXt-Tiny (H=96) + 3-Zone Vertical Preservation.

Strictly isolated experiment package — does not modify any V1/V2a/V2b code, configs, or official splits.
"""

from .model_v3 import (
    ENCODER_TRANSFER_PREFIXES_V3,
    UnifiedHTRV3Model,
    build_asymmetric_convnext_tiny,
    extract_transferable_encoder_state_dict_v3,
    is_transferable_encoder_key_v3,
    load_pretrained_encoder_weights_v3,
)

__all__ = [
    "ENCODER_TRANSFER_PREFIXES_V3",
    "UnifiedHTRV3Model",
    "build_asymmetric_convnext_tiny",
    "extract_transferable_encoder_state_dict_v3",
    "is_transferable_encoder_key_v3",
    "load_pretrained_encoder_weights_v3",
]
