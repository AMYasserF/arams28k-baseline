"""High-resolution (H=96, max_width=1600, bicubic) 3-channel ink datasets for Unified V3.

Strictly isolated experiment module — reuses exact ink channel math, official AraMS-28k splits,
and Muharaf loaders read-only from `scripts/models/unified_htr/` without modifying any existing file.
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_V1_PKG_DIR = Path(__file__).resolve().parent.parent / "unified_htr"
if str(_V1_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_V1_PKG_DIR))

from ctc_vocab import CTCCharVocab  # noqa: E402
from data_utils import load_split_dataframe  # noqa: E402
from dataset import (  # noqa: E402
    _augment_flipped_grayscale,
    _compute_target_width,
    _local_contrast_numpy_scipy,
    _round_width_bounds,
    _soft_background_sub,
    build_decoder_labels,
    cv2,
    unified_collate_fn,
)
from muharaf_dataset import (  # noqa: E402
    _decode_pil_from_record,
    build_muharaf_ctc_vocab,
    clean_muharaf_text,
    load_muharaf_records,
    muharaf_collate_fn,
)


def preprocess_ink_3ch_v3(
    img: Image.Image,
    height: int = 96,
    min_width: int = 16,
    max_width: int = 1600,
    rtl_flip: bool = True,
    augment: bool = False,
    rng: random.Random | None = None,
) -> torch.Tensor:
    """Convert PIL line crop into variable-width (3, H=96, W) ink tensor using BICUBIC resampling."""
    gray_pil = img.convert("L")
    orig_w, orig_h = gray_pil.size
    safe_min, safe_max = _round_width_bounds(min_width, max_width)
    is_degenerate = orig_w <= 4 and orig_h <= 4
    r = rng if rng is not None else random

    if is_degenerate:
        target_w = safe_min
    else:
        target_w = _compute_target_width(orig_w, orig_h, height=height, min_width=min_width, max_width=max_width)
        if augment and r.random() < 0.5:
            stretched_w = max(safe_min, min(safe_max, int(round(target_w * r.uniform(0.85, 1.15)))))
            target_w = min(safe_max, max(safe_min, ((stretched_w + 3) // 4) * 4))

    resized = gray_pil.resize((target_w, height), Image.Resampling.BICUBIC)
    if rtl_flip:
        resized = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    gray_u8 = np.asarray(resized, dtype=np.uint8)
    if augment and not is_degenerate:
        gray_u8 = _augment_flipped_grayscale(gray_u8, r, explicit_rng=(rng is not None))
    gray_f = gray_u8.astype(np.float32)

    # Channel 0: Inverted grayscale ink (255 -> 0.0 background, 0 -> 1.0 dark ink)
    inv_u8 = (255 - gray_u8).astype(np.uint8)
    ch0 = inv_u8.astype(np.float32) / 255.0

    # Channel 1: Local contrast enhanced ink (CLAHE with flat-tile protection)
    if float(inv_u8.max() - inv_u8.min()) <= 2.0:
        ch1 = ch0.copy()
    elif cv2 is not None:
        clahe_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(inv_u8)
        ch1 = clahe_u8.astype(np.float32) / 255.0
        ch1 = np.where(gray_u8 >= 253, 0.0, ch1).astype(np.float32)
    else:
        ch1 = _local_contrast_numpy_scipy(inv_u8)

    # Channel 2: Soft background-subtracted ink suppressing paper yellowing/stains
    ch2 = _soft_background_sub(gray_f)
    ch2 = np.where(gray_u8 >= 253, 0.0, ch2).astype(np.float32)

    stacked = np.stack([ch0, ch1, ch2], axis=0)
    stacked = np.nan_to_num(stacked, nan=0.0, posinf=1.0, neginf=0.0)
    stacked = np.clip(stacked, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(stacked))


class UnifiedHTRV3Dataset(Dataset):
    """High-res (H=96, max_width=1600, bicubic) official AraMS-28k dataset for Unified V3."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        tokenizer: Any,
        ctc_vocab: CTCCharVocab | None = None,
        height: int = 96,
        min_width: int = 16,
        max_width: int = 1600,
        rtl_flip: bool = True,
        max_text_length: int = 64,
        main_only: bool = True,
        exclude_corrupt_train: bool = False,
        p_blank: float = 0.0,
        augment: bool = False,
        limit: int = 0,
        seed: int = 1337,
    ) -> None:
        self.data_dir = str(data_dir)
        self.split = split
        self.tokenizer = tokenizer
        self.ctc_vocab = ctc_vocab or CTCCharVocab()
        self.height = int(height)
        self.min_width = int(min_width)
        self.max_width = int(max_width)
        self.rtl_flip = bool(rtl_flip)
        self.max_text_length = int(max_text_length)
        self.p_blank = float(p_blank)
        self.augment = bool(augment) and (self.split == "train")
        self._rng = random.Random(seed)

        self.df = load_split_dataframe(
            data_dir=data_dir,
            split=split,
            main_only=main_only,
            exclude_corrupt_train=exclude_corrupt_train,
            limit=limit,
        )
        self.paths: list[str] = self.df["resolved_path"].tolist()
        self.texts: list[str] = self.df["gt_normalized"].tolist()
        self.script_ids: list[int] = self.df["script_id"].astype(int).tolist()
        self.line_uids: list[str] = self.df["line_uid"].tolist()
        self.book_ids: list[str] = self.df["book_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.split == "train" and self.p_blank > 0.0 and self._rng.random() < self.p_blank:
            pixel_values = torch.zeros((3, self.height, self.min_width), dtype=torch.float32)
            text = ""
        else:
            with Image.open(self.paths[idx]) as im:
                pixel_values = preprocess_ink_3ch_v3(
                    im,
                    height=self.height,
                    min_width=self.min_width,
                    max_width=self.max_width,
                    rtl_flip=self.rtl_flip,
                    augment=self.augment,
                )
            text = self.texts[idx]

        dec_labels = build_decoder_labels(self.tokenizer, text, max_len=self.max_text_length)
        ctc_ids = self.ctc_vocab.encode(text)

        return {
            "pixel_values": pixel_values,
            "orig_width": int(pixel_values.shape[-1]),
            "decoder_labels": torch.tensor(dec_labels, dtype=torch.long),
            "ctc_targets": torch.tensor(ctc_ids, dtype=torch.long),
            "ctc_target_length": len(ctc_ids),
            "script_id": self.script_ids[idx],
            "line_uid": self.line_uids[idx],
            "book_id": self.book_ids[idx],
            "gt_normalized": self.texts[idx],
        }


class MuharafCTCV3Dataset(Dataset):
    """High-res (H=96, max_width=1600, bicubic) Muharaf dataset for V3 ConvNeXt-Tiny CTC pretraining."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        split: str,
        ctc_vocab: CTCCharVocab,
        height: int = 96,
        min_width: int = 16,
        max_width: int = 1600,
        rtl_flip: bool = True,
        augment: bool = False,
    ) -> None:
        self.records = list(records)
        self.split = split
        self.ctc_vocab = ctc_vocab
        self.height = int(height)
        self.min_width = int(min_width)
        self.max_width = int(max_width)
        self.rtl_flip = bool(rtl_flip)
        self.augment = bool(augment) and (self.split == "train")
        self._warn_count = 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n = len(self.records)
        for attempt in range(min(8, n)):
            cur = (idx + attempt) % n
            rec = self.records[cur]
            text = rec["text"]
            try:
                pil_img = _decode_pil_from_record(rec)
                pixel_values = preprocess_ink_3ch_v3(
                    pil_img,
                    height=self.height,
                    min_width=self.min_width,
                    max_width=self.max_width,
                    rtl_flip=self.rtl_flip,
                    augment=self.augment,
                )
                ctc_ids = self.ctc_vocab.encode(text, ignore_unknown=(self.split != "train"))
                if not ctc_ids:
                    raise ValueError("Empty encoded CTC target")
                return {
                    "pixel_values": pixel_values,
                    "orig_width": int(pixel_values.shape[-1]),
                    "ctc_targets": torch.tensor(ctc_ids, dtype=torch.long),
                    "ctc_target_length": len(ctc_ids),
                    "text": text,
                }
            except Exception as exc:
                if self._warn_count < 10:
                    self._warn_count += 1
                    print(
                        f"[WARN MuharafV3:{self.split}] Skipping bad item {rec.get('id', cur)} ({exc})",
                        flush=True,
                    )
        raise RuntimeError(f"Failed to load 8 consecutive Muharaf items starting at idx={idx}.")


__all__ = [
    "MuharafCTCV3Dataset",
    "UnifiedHTRV3Dataset",
    "build_muharaf_ctc_vocab",
    "clean_muharaf_text",
    "load_muharaf_records",
    "muharaf_collate_fn",
    "preprocess_ink_3ch_v3",
    "unified_collate_fn",
]
