"""Unified V3 Architecture: Asymmetric LayerNorm ConvNeXt-Tiny (H=96) + 3-Zone Vertical Preservation.

Strictly isolated experiment package — leaves scripts/models/unified_htr/ untouched.

Architectural upgrades over Unified V2b (ResNet-34 + VertAttn at H=64):
  1. Asymmetric LayerNorm ConvNeXt-Tiny backbone (0 BatchNorm layers, 22 LayerNorm2d layers,
     7x7 depthwise convs, built-in Stochastic Depth DropPath=0.20):
       - Converts inter-stage downsamplers (features[2/4/6]) from k=(2,2), s=(2,2) to
         k=(2,1), s=(2,1) via exact horizontal kernel sum so ImageNet-1K initialization
         is preserved while keeping exact W/4 horizontal resolution.
       - Pixel-wise LayerNorm2d completely eliminates right-zero-padding contamination and
         Naskh->Maghrebi BatchNorm running-stat domain shift.
  2. High-resolution H=96 input + Multi-Scale Stage 2 (H=12->3) + Stage 4 (H=3) fusion.
  3. Unsupervised Masked Mean+Std Style/Script FiLM conditioning (zero-init identity).
  4. Explicit 3-Zone Vertical Band Concatenation (Upper Dots / Core Baseline / Lower Dots):
     concatenates all H=3 vertical rows (3 * 512 = 1536 -> Linear -> LayerNorm -> GELU -> 512)
     instead of vertical averaging, directly preserving Arabic upper-vs-lower dot geometry.
  5. Same 2-layer BiLSTM (512 -> 768) + residual enc_proj + LayerNorm + 38-class Aux-CTC head
     + pretrained `hatformer-muharaf` TrOCRForCausalLM decoder (cross_attention_hidden_size=768).
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Read-only reuse of verified TrOCR decoder loader and constants from V1/V2 package
_V1_PKG_DIR = Path(__file__).resolve().parent.parent / "unified_htr"
if str(_V1_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_V1_PKG_DIR))

from model import (  # noqa: E402
    HATFORMER_ENC_DIM,
    TROCR_BOS_ID,
    TROCR_EOS_ID,
    TROCR_MASK_ID,
    TROCR_PAD_ID,
    TROCR_UNK_ID,
    TROCR_VOCAB_SIZE,
    DynamicCache,
    EncoderDecoderCache,
    StyleFiLMConditioner,
    TrOCRConfig,
    TrOCRForCausalLM,
    default_hatformer_decoder_config,
    load_trocr_decoder,
    shift_tokens_right,
)

try:
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny as _tv_convnext_tiny
except ImportError:  # pragma: no cover
    ConvNeXt_Tiny_Weights = None
    _tv_convnext_tiny = None


# ─────────────────────────────────────────────────────────────────────────────
# Asymmetric LayerNorm ConvNeXt-Tiny Backbone (0 BatchNorm, Exact W/4)
# ─────────────────────────────────────────────────────────────────────────────

def build_asymmetric_convnext_tiny(
    pretrained: bool = True,
    stochastic_depth_prob: float = 0.20,
) -> nn.Sequential:
    """Build ConvNeXt-Tiny features with vertical-only (2, 1) downsampling -> H/32, W/4.

    Preserves 100% of ImageNet-1K pretrained weights by converting each 2x2 stride-2
    downsampling Conv2d into a (2, 1) stride-(2, 1) Conv2d initialized with the
    horizontal sum of the pretrained 2x2 filter weights.
    """
    if _tv_convnext_tiny is None:
        raise ImportError(
            "torchvision with convnext_tiny is required for UnifiedHTRV3Model (`pip install torchvision`)."
        )

    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    init_params = inspect.signature(_tv_convnext_tiny).parameters
    kwargs: dict[str, Any] = {"weights": weights}
    if "stochastic_depth_prob" in init_params:
        kwargs["stochastic_depth_prob"] = float(stochastic_depth_prob)
    net = _tv_convnext_tiny(**kwargs)
    features: nn.Sequential = net.features  # 8 blocks: stem, S1, ds2, S2, ds3, S3, ds4, S4

    # Convert inter-stage spatial downsamplers (features[2], features[4], features[6])
    # from Conv2d(k=(2,2), stride=(2,2)) -> Conv2d(k=(2,1), stride=(2,1))
    for ds_idx in (2, 4, 6):
        old_conv = features[ds_idx][1]
        if not isinstance(old_conv, nn.Conv2d):
            raise RuntimeError(f"Expected Conv2d at convnext.features[{ds_idx}][1], got {type(old_conv)}")
        new_conv = nn.Conv2d(
            in_channels=old_conv.in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=(2, 1),
            stride=(2, 1),
            padding=(0, 0),
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            # Horizontal sum preserves response magnitude on smooth horizontal features
            new_conv.weight.copy_(old_conv.weight.sum(dim=3, keepdim=True))
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        features[ds_idx][1] = new_conv

    # Sanity assertion: strictly zero BatchNorm layers anywhere in the backbone
    n_bn = sum(
        1 for m in features.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    )
    if n_bn != 0:
        raise RuntimeError(f"Expected 0 BatchNorm layers in ConvNeXt-Tiny backbone, found {n_bn}")

    return features


# ─────────────────────────────────────────────────────────────────────────────
# Full Unified V3 Hybrid CTC / Attention Model
# ─────────────────────────────────────────────────────────────────────────────

class UnifiedHTRV3Model(nn.Module):
    """Unified V3: Asymmetric LayerNorm ConvNeXt-Tiny + 3-Zone Vertical Concat + BiLSTM + CTC + TrOCR."""

    def __init__(
        self,
        decoder: TrOCRForCausalLM | None = None,
        decoder_config: TrOCRConfig | None = None,
        ctc_vocab_size: int = 38,
        num_scripts: int = 4,
        vertical_zones: int = 3,
        use_multiscale: bool = True,
        use_film: bool = True,
        use_ctc: bool = True,
        use_script_loss: bool = False,
        encoder_only: bool = False,
        stochastic_depth_prob: float = 0.20,
        film_dropout: float = 0.35,
        spec_aug_prob: float = 0.50,
        spec_aug_num_masks: int = 2,
        spec_aug_max_ratio: float = 0.08,
        enc_feat_dropout: float = 0.15,
        label_smoothing: float = 0.10,
        context_dropout: float = 0.15,
        lambda_ctc: float = 0.30,
        alpha_script: float = 0.0,
        pretrained_backbone: bool = True,
        lstm_hidden_per_dir: int = 384,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ctc_vocab_size = int(ctc_vocab_size)
        self.num_scripts = int(num_scripts)
        self.vertical_zones = int(vertical_zones)
        self.use_multiscale = bool(use_multiscale)
        self.use_film = bool(use_film)
        self.use_ctc = bool(use_ctc)
        self.encoder_only = bool(encoder_only)
        self.use_script_loss = bool(use_script_loss) and self.use_film
        self.stochastic_depth_prob = float(stochastic_depth_prob)
        self.film_dropout = float(film_dropout)
        self.spec_aug_prob = float(spec_aug_prob)
        self.spec_aug_num_masks = int(spec_aug_num_masks)
        self.spec_aug_max_ratio = float(spec_aug_max_ratio)
        self.enc_feat_dropout = float(enc_feat_dropout)
        self.label_smoothing = float(label_smoothing)
        self.context_dropout = float(context_dropout)
        self.lambda_ctc = float(lambda_ctc)
        self.alpha_script = float(alpha_script)
        self.lstm_hidden_per_dir = int(lstm_hidden_per_dir)
        self.lstm_layers = int(lstm_layers)
        self.lstm_dropout = float(lstm_dropout)

        # 1. Asymmetric-stride LayerNorm ConvNeXt-Tiny backbone
        #    At H=96: s2=(B, 192, 12, W/4), s4=(B, 768, 3, W/4)
        self.backbone = build_asymmetric_convnext_tiny(
            pretrained=pretrained_backbone,
            stochastic_depth_prob=self.stochastic_depth_prob,
        )

        # 2. Multi-scale fusion (Stage 2 H=12 -> H=3 + Stage 4 H=3 -> 512 ch)
        if self.use_multiscale:
            self.s2_down = nn.AvgPool2d(kernel_size=(4, 1), stride=(4, 1))
            self.ms_fuse = nn.Sequential(
                nn.Conv2d(192 + 768, 512, kernel_size=1, bias=False),
                nn.GroupNorm(32, 512),
                nn.GELU(),
            )
        else:
            self.ms_fuse = nn.Sequential(
                nn.Conv2d(768, 512, kernel_size=1, bias=False),
                nn.GroupNorm(32, 512),
                nn.GELU(),
            )

        # 3. Unsupervised Masked Style/Script FiLM Conditioning (zero-init identity)
        if self.use_film:
            self.film = StyleFiLMConditioner(
                s2_dim=192,
                s4_dim=768,
                feat_dim=512,
                style_dim=256,
                num_scripts=self.num_scripts,
                dropout_p=self.film_dropout,
            )

        # 4. 3-Zone Vertical Band Preservation (Upper / Baseline / Lower concat -> 512)
        self.vert_proj = nn.Sequential(
            nn.Linear(self.vertical_zones * 512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        self.enc_feat_drop = nn.Dropout(self.enc_feat_dropout)

        # 5. 1D Sequence BiLSTM Encoder + 768-dim residual projection
        self.seq_lstm = nn.LSTM(
            input_size=512,
            hidden_size=self.lstm_hidden_per_dir,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.lstm_dropout if self.lstm_layers > 1 else 0.0,
        )
        seq_dim = 2 * self.lstm_hidden_per_dir
        assert seq_dim == HATFORMER_ENC_DIM, f"BiLSTM output must be {HATFORMER_ENC_DIM}, got {seq_dim}"
        self.enc_proj = nn.Linear(seq_dim, HATFORMER_ENC_DIM)
        self.enc_norm = nn.LayerNorm(HATFORMER_ENC_DIM)

        # 6. Auxiliary CTC Head (38 classes: <blank>=0 + 37 NFC Arabic chars)
        if self.use_ctc:
            self.ctc_head = nn.Linear(HATFORMER_ENC_DIM, self.ctc_vocab_size)

        # 7. Standalone TrOCRForCausalLM Decoder (omitted in encoder_only Muharaf CTC pretraining)
        if self.encoder_only:
            self.decoder = None
        elif decoder is not None:
            self.decoder = decoder
        else:
            if TrOCRForCausalLM is None:
                raise ImportError("transformers is required when encoder_only=False.")
            dcfg = decoder_config or default_hatformer_decoder_config()
            self.decoder = TrOCRForCausalLM(dcfg)
        self._enforce_decoder_special_ids()

    def _enforce_decoder_special_ids(self) -> None:
        if self.decoder is None:
            return
        self.decoder.config.is_decoder = True
        self.decoder.config.add_cross_attention = True
        self.decoder.config.bos_token_id = TROCR_BOS_ID
        self.decoder.config.pad_token_id = TROCR_PAD_ID
        self.decoder.config.eos_token_id = TROCR_EOS_ID
        self.decoder.config.decoder_start_token_id = TROCR_BOS_ID
        gc = self.decoder.generation_config
        gc.bos_token_id = TROCR_BOS_ID
        gc.pad_token_id = TROCR_PAD_ID
        gc.eos_token_id = TROCR_EOS_ID
        gc.decoder_start_token_id = TROCR_BOS_ID

    @classmethod
    def from_pretrained_decoder(
        cls,
        decoder_ckpt_or_hub_id: str = "hatformer-muharaf",
        **kwargs: Any,
    ) -> "UnifiedHTRV3Model":
        decoder = load_trocr_decoder(decoder_ckpt_or_hub_id)
        return cls(decoder=decoder, **kwargs)

    def set_decoder_frozen(self, frozen: bool) -> None:
        if self.decoder is None:
            return
        for p in self.decoder.parameters():
            p.requires_grad = not frozen

    @staticmethod
    def _pad_pixel_values_to_stride4(pixel_values: torch.Tensor) -> torch.Tensor:
        w = int(pixel_values.shape[-1])
        rem = w % 4
        if rem != 0:
            pixel_values = F.pad(pixel_values, (0, 4 - rem), mode="constant", value=0.0)
        return pixel_values

    @staticmethod
    def _align_encoder_mask_and_lengths(
        encoder_attention_mask: torch.Tensor | None,
        enc_lengths: torch.Tensor | None,
        t_max: int,
        bsz: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_attention_mask is not None:
            mask = encoder_attention_mask.to(device=device, dtype=torch.long)
            if mask.ndim != 2 or mask.shape[0] != bsz:
                raise ValueError(
                    f"encoder_attention_mask must have shape ({bsz}, T), got {tuple(mask.shape)}"
                )
            m_len = int(mask.shape[1])
            if m_len < t_max:
                mask = F.pad(mask, (0, t_max - m_len), mode="constant", value=0)
            elif m_len > t_max:
                mask = mask[:, :t_max]
        elif enc_lengths is not None:
            lens_tmp = enc_lengths.to(device=device, dtype=torch.long).clamp(min=1, max=t_max)
            pos = torch.arange(t_max, device=device, dtype=torch.long).unsqueeze(0)
            mask = (pos < lens_tmp.unsqueeze(1)).long()
        else:
            mask = torch.ones((bsz, t_max), device=device, dtype=torch.long)

        if enc_lengths is not None:
            lens = enc_lengths.to(device=device, dtype=torch.long).clamp(min=1, max=t_max)
        else:
            lens = mask.sum(dim=1).clamp(min=1, max=t_max).long()
        return mask, lens

    def _ensure_cross_attn_mask(
        self,
        enc_features: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, src_len = int(enc_features.shape[0]), int(enc_features.shape[1])
        mask, _ = self._align_encoder_mask_and_lengths(
            encoder_attention_mask=encoder_attention_mask,
            enc_lengths=None,
            t_max=src_len,
            bsz=bsz,
            device=enc_features.device,
        )
        if mask.shape != (bsz, src_len):
            raise ValueError(
                f"Cross-attention mask shape mismatch: expected {(bsz, src_len)}, got {tuple(mask.shape)}"
            )
        return mask

    def _decoder_uses_encoder_decoder_cache(self) -> bool:
        if DynamicCache is None or EncoderDecoderCache is None:
            return False
        supports_fn = getattr(self.decoder, "_supports_default_dynamic_cache", None)
        if not (callable(supports_fn) and bool(supports_fn())):
            return False
        try:
            layers = self.decoder.model.decoder.layers
            if len(layers) == 0:
                return False
            enc_attn = getattr(layers[0], "encoder_attn", None)
            if enc_attn is None:
                return False
            return "past_key_values" in inspect.signature(enc_attn.forward).parameters
        except Exception:
            return False

    def _build_decoder_past_key_values(self) -> Any | None:
        if not self._decoder_uses_encoder_decoder_cache():
            return None
        dc_params = inspect.signature(DynamicCache.__init__).parameters
        dc_kwargs = {"config": self.decoder.config} if "config" in dc_params else {}
        return EncoderDecoderCache(DynamicCache(**dc_kwargs), DynamicCache(**dc_kwargs))

    def encode(
        self,
        pixel_values: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        enc_lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run Asymmetric ConvNeXt-Tiny + MultiScale + FiLM + 3-Zone Concat + BiLSTM -> (B, T, 768)."""
        pixel_values = self._pad_pixel_values_to_stride4(pixel_values)
        bsz = int(pixel_values.shape[0])
        t_max = int(pixel_values.shape[-1]) // 4
        aligned_mask, aligned_lengths = self._align_encoder_mask_and_lengths(
            encoder_attention_mask=encoder_attention_mask,
            enc_lengths=enc_lengths,
            t_max=t_max,
            bsz=bsz,
            device=pixel_values.device,
        )

        # Stage 1..4 forward with right-padding column masking after each stage
        x = self.backbone[0](pixel_values)  # (B, 96, H/4, W/4)
        col_mask = aligned_mask.to(dtype=x.dtype).view(bsz, 1, 1, t_max)
        s1 = self.backbone[1](x * col_mask) * col_mask
        s2 = self.backbone[3](self.backbone[2](s1) * col_mask) * col_mask  # (B, 192, H/8, W/4)
        s3 = self.backbone[5](self.backbone[4](s2) * col_mask) * col_mask  # (B, 384, H/16, W/4)
        s4 = self.backbone[7](self.backbone[6](s3) * col_mask) * col_mask  # (B, 768, H/32, W/4)

        h_out = int(s4.shape[2])
        if self.use_multiscale:
            if int(s2.shape[2]) == 4 * h_out:
                s2_ds = self.s2_down(s2)
            else:
                s2_ds = F.adaptive_avg_pool2d(s2, (h_out, t_max))
            feat = self.ms_fuse(torch.cat([s2_ds, s4], dim=1)) * col_mask  # (B, 512, H/32, T)
        else:
            feat = self.ms_fuse(s4) * col_mask

        script_logits: torch.Tensor | None = None
        if self.use_film:
            feat, script_logits = self.film(s2, s4, feat, aligned_mask)
            feat = feat * col_mask

        # Explicit 3-Zone Vertical Band Concatenation (Upper / Core / Lower)
        if int(feat.shape[2]) != self.vertical_zones:
            feat = F.adaptive_avg_pool2d(feat, (self.vertical_zones, t_max))
        # (B, 512, Z=3, T) -> (B, T, Z=3, 512) -> (B, T, 3*512=1536)
        seq_cat = feat.permute(0, 3, 2, 1).contiguous().view(bsz, t_max, self.vertical_zones * 512)
        seq_in = self.vert_proj(seq_cat)
        seq_in = seq_in * aligned_mask.unsqueeze(-1).to(dtype=seq_in.dtype)

        seq_in = self._apply_spec_augment(seq_in, aligned_lengths)
        if self.enc_feat_dropout > 0.0:
            seq_in = self.enc_feat_drop(seq_in)

        # Pack padded sequence for BiLSTM so padding never contaminates recurrent states
        safe_lens = aligned_lengths.detach().cpu().clamp(min=1, max=t_max)
        packed = nn.utils.rnn.pack_padded_sequence(
            seq_in, safe_lens, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.seq_lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=t_max
        )
        enc_features = self.enc_norm(lstm_out + self.enc_proj(lstm_out))
        enc_features = enc_features * aligned_mask.unsqueeze(-1).to(dtype=enc_features.dtype)

        ctc_logits = self.ctc_head(enc_features) if self.use_ctc else None
        return {
            "enc_features": enc_features,
            "encoder_attention_mask": aligned_mask,
            "enc_lengths": aligned_lengths,
            "ctc_logits": ctc_logits,
            "script_logits": script_logits,
        }

    def _apply_spec_augment(self, seq_in: torch.Tensor, enc_lengths: torch.Tensor) -> torch.Tensor:
        if (
            (not self.training)
            or self.spec_aug_prob <= 0.0
            or self.spec_aug_num_masks <= 0
            or self.spec_aug_max_ratio <= 0.0
        ):
            return seq_in

        bsz, t_max, _ = seq_in.shape
        keep_mask = torch.ones((bsz, t_max, 1), device=seq_in.device, dtype=seq_in.dtype)
        for i in range(bsz):
            if float(torch.rand((), device="cpu").item()) >= self.spec_aug_prob:
                continue
            valid_len = max(1, min(t_max, int(enc_lengths[i].item())))
            if valid_len <= 1:
                continue
            max_span = min(max(1, int(valid_len * self.spec_aug_max_ratio)), valid_len - 1)
            for _ in range(self.spec_aug_num_masks):
                span = int(torch.randint(1, max_span + 1, ()).item())
                start_max = max(0, valid_len - span)
                start = int(torch.randint(0, start_max + 1, ()).item())
                keep_mask[i, start : start + span, 0] = 0.0
        return seq_in * keep_mask

    def _apply_context_dropout(self, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.context_dropout <= 0.0:
            return decoder_input_ids
        special = (
            (decoder_input_ids == TROCR_BOS_ID)
            | (decoder_input_ids == TROCR_PAD_ID)
            | (decoder_input_ids == TROCR_EOS_ID)
        )
        drop_mask = (~special) & (
            torch.rand(decoder_input_ids.shape, device=decoder_input_ids.device) < self.context_dropout
        )
        return decoder_input_ids.masked_fill(drop_mask, TROCR_MASK_ID)

    def _compute_ctc_loss(
        self,
        ctc_logits: torch.Tensor,
        ctc_targets: torch.Tensor,
        enc_lengths: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        valid = (ctc_target_lengths > 0) & (enc_lengths >= ctc_target_lengths)
        if not bool(valid.any()):
            return ctc_logits.float().sum() * 0.0
        with torch.amp.autocast(device_type=ctc_logits.device.type, enabled=False):
            log_probs = F.log_softmax(ctc_logits[valid].float(), dim=-1).transpose(0, 1)
            loss = F.ctc_loss(
                log_probs,
                ctc_targets[valid],
                enc_lengths[valid].clamp(min=1),
                ctc_target_lengths[valid],
                blank=0,
                reduction="mean",
                zero_infinity=True,
            )
            return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        pixel_values: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        enc_lengths: torch.Tensor,
        decoder_labels: torch.Tensor | None = None,
        ctc_targets: torch.Tensor | None = None,
        ctc_target_lengths: torch.Tensor | None = None,
        script_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        enc = self.encode(pixel_values, encoder_attention_mask, enc_lengths)
        enc_features = enc["enc_features"]
        aligned_mask = self._ensure_cross_attn_mask(enc_features, enc["encoder_attention_mask"])
        aligned_lengths = enc["enc_lengths"]
        ctc_logits = enc["ctc_logits"]
        script_logits = enc["script_logits"]

        zero = enc_features.new_zeros(())
        if self.decoder is not None and decoder_labels is not None:
            dec_input_ids = shift_tokens_right(
                decoder_labels, pad_token_id=TROCR_PAD_ID, decoder_start_token_id=TROCR_BOS_ID
            )
            dec_input_ids = self._apply_context_dropout(dec_input_ids)
            dec_attn_mask = (dec_input_ids != TROCR_PAD_ID).long()

            use_smoothing = self.label_smoothing > 0.0
            dec_out = self.decoder(
                input_ids=dec_input_ids,
                attention_mask=dec_attn_mask,
                encoder_hidden_states=enc_features,
                encoder_attention_mask=aligned_mask,
                labels=(None if use_smoothing else decoder_labels),
                use_cache=False,
            )
            if use_smoothing:
                logits = dec_out.logits.float()
                loss_ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    decoder_labels.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=self.label_smoothing,
                )
            else:
                loss_ce = dec_out.loss
        else:
            loss_ce = zero

        if self.use_ctc and ctc_logits is not None and ctc_targets is not None and ctc_target_lengths is not None:
            loss_ctc = self._compute_ctc_loss(ctc_logits, ctc_targets, aligned_lengths, ctc_target_lengths)
            eff_lambda = self.lambda_ctc
        else:
            loss_ctc = zero
            eff_lambda = 0.0

        if self.use_script_loss and script_logits is not None and script_ids is not None:
            loss_script = F.cross_entropy(script_logits, script_ids)
            eff_alpha = self.alpha_script
        else:
            loss_script = zero
            eff_alpha = 0.0

        if self.decoder is None or decoder_labels is None:
            total_loss = loss_ctc + eff_alpha * loss_script
        else:
            total_loss = (1.0 - eff_lambda) * loss_ce + eff_lambda * loss_ctc + eff_alpha * loss_script

        return {
            "loss": total_loss,
            "loss_ce": loss_ce,
            "loss_ctc": loss_ctc,
            "loss_script": loss_script,
            "ctc_logits": ctc_logits,
            "script_logits": script_logits,
            "enc_features": enc_features,
            "enc_lengths": aligned_lengths,
            "encoder_attention_mask": aligned_mask,
        }

    @torch.no_grad()
    def ctc_decode_greedy(
        self,
        ctc_logits: torch.Tensor | None,
        enc_lengths: torch.Tensor,
        ctc_vocab: Any | None,
        batch_size: int | None = None,
    ) -> list[str]:
        if ctc_logits is None or ctc_vocab is None:
            n = int(enc_lengths.shape[0]) if batch_size is None else int(batch_size)
            return ["" for _ in range(n)]
        pred_ids = ctc_logits.argmax(dim=-1).cpu()
        return [
            ctc_vocab.decode_greedy(pred_ids[i, : int(enc_lengths[i].item())].tolist())
            for i in range(pred_ids.shape[0])
        ]

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        enc_lengths: torch.Tensor,
        tokenizer: Any,
        ctc_vocab: Any | None = None,
        num_beams: int = 3,
        max_new_tokens: int = 64,
        return_ctc: bool = False,
        **gen_kwargs: Any,
    ) -> list[str] | tuple[list[str], list[str]]:
        if self.decoder is None:
            raise RuntimeError("UnifiedHTRV3Model.generate() requires decoder weights (encoder_only=False).")
        was_training = self.training
        self.eval()
        enc = self.encode(pixel_values, encoder_attention_mask, enc_lengths)
        enc_features = enc["enc_features"]
        aligned_mask = self._ensure_cross_attn_mask(enc_features, enc["encoder_attention_mask"])
        aligned_lengths = enc["enc_lengths"]

        kw: dict[str, Any] = {
            "encoder_hidden_states": enc_features,
            "encoder_attention_mask": aligned_mask,
            "decoder_start_token_id": TROCR_BOS_ID,
            "bos_token_id": TROCR_BOS_ID,
            "pad_token_id": TROCR_PAD_ID,
            "eos_token_id": TROCR_EOS_ID,
            "num_beams": int(num_beams),
            "max_new_tokens": int(max_new_tokens),
            "use_cache": True,
        }
        if int(num_beams) > 1 and "length_penalty" not in gen_kwargs:
            kw["length_penalty"] = 0.0
        kw.update(gen_kwargs)
        if bool(kw.get("use_cache", True)) and "past_key_values" not in kw:
            past_kv = self._build_decoder_past_key_values()
            if past_kv is not None:
                kw["past_key_values"] = past_kv

        out_ids = self.decoder.generate(**kw)
        dec_texts = tokenizer.batch_decode(out_ids.tolist(), skip_special_tokens=True)

        if not return_ctc:
            if was_training:
                self.train()
            return dec_texts

        ctc_texts = self.ctc_decode_greedy(
            enc["ctc_logits"], aligned_lengths, ctc_vocab, batch_size=len(dec_texts)
        )
        if was_training:
            self.train()
        return dec_texts, ctc_texts


# ─────────────────────────────────────────────────────────────────────────────
# V3 Encoder Weight Export & Cross-Dataset Transfer Helpers
# ─────────────────────────────────────────────────────────────────────────────

ENCODER_TRANSFER_PREFIXES_V3: tuple[str, ...] = (
    "backbone.",
    "s2_down.",
    "ms_fuse.",
    "vert_proj.",
    "film.",
    "seq_lstm.",
    "enc_norm.",
    "enc_proj.",
)


def is_transferable_encoder_key_v3(key: str) -> bool:
    if key.startswith("ctc_head.") or key.startswith("decoder.") or "script_head" in key:
        return False
    return key.startswith(ENCODER_TRANSFER_PREFIXES_V3)


def extract_transferable_encoder_state_dict_v3(model: UnifiedHTRV3Model) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if is_transferable_encoder_key_v3(k)
    }


def _resolve_encoder_weights_file_v3(encoder_init_path: str | Path) -> Path:
    p = Path(encoder_init_path)
    if p.is_file():
        return p
    if p.is_dir():
        cand = p / "encoder_weights.pt"
        if cand.is_file():
            return cand
        for sub in ("best_encoder/encoder_weights.pt", "best/unified_v3_model.pt", "unified_v3_model.pt"):
            sc = p / sub
            if sc.is_file():
                return sc
    raise FileNotFoundError(f"Could not locate V3 encoder_weights.pt at '{encoder_init_path}'.")


def load_pretrained_encoder_weights_v3(
    model: UnifiedHTRV3Model,
    encoder_init_path: str | Path,
) -> tuple[int, Path]:
    """Load & strictly verify 100% of transferable V3 ConvNeXt-Tiny encoder weights."""
    weights_file = _resolve_encoder_weights_file_v3(encoder_init_path)
    payload = torch.load(weights_file, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and any(k in payload for k in ("state_dict", "encoder_state_dict", "model_state")):
        raw_sd = payload.get("state_dict") or payload.get("encoder_state_dict") or payload.get("model_state")
    elif isinstance(payload, dict):
        raw_sd = payload
    else:
        raise ValueError(f"Unsupported encoder weights object in {weights_file}: {type(payload)}")

    expected = extract_transferable_encoder_state_dict_v3(model)
    filtered = {k: v for k, v in raw_sd.items() if is_transferable_encoder_key_v3(k)}

    missing = sorted(set(expected.keys()) - set(filtered.keys()))
    if missing:
        raise RuntimeError(
            f"Pretrained V3 encoder '{weights_file}' missing {len(missing)} keys (first 10: {missing[:10]})"
        )
    extra = sorted(set(filtered.keys()) - set(expected.keys()))
    if extra:
        raise RuntimeError(
            f"Pretrained V3 encoder '{weights_file}' has {len(extra)} unexpected keys (first 10: {extra[:10]})"
        )
    shape_mismatches = [
        (k, tuple(filtered[k].shape), tuple(expected[k].shape))
        for k in sorted(expected.keys())
        if tuple(filtered[k].shape) != tuple(expected[k].shape)
    ]
    if shape_mismatches:
        raise RuntimeError(
            f"V3 encoder shape mismatch loading '{weights_file}' (first 5): {shape_mismatches[:5]}"
        )

    missing_load, unexpected_load = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in missing_load if is_transferable_encoder_key_v3(k)]
    if bad_missing or unexpected_load:
        raise RuntimeError(
            f"Unexpected load_state_dict mismatch on '{weights_file}': "
            f"missing_encoder={bad_missing}, unexpected={unexpected_load}"
        )
    return len(filtered), weights_file
