"""Muharaf line-crop dataset loader & collator for encoder-only CTC pretraining.

Verified Hugging Face schema (`aamijar/muharaf-public`, parquet `default`):
  - Splits: train (22,092), validation (1,069), test (1,334)
  - Columns: `image` (PIL Image, height=60, width~120..780), `text` (string)

Supports both Hugging Face streaming/cached loading and local directory fallbacks
(manifests, metadata.csv, or image + `.gt.txt`/`.txt` sidecar pairs), reusing the
exact `preprocess_ink_3ch` + train-only V2a visual augmentations from `dataset.py`.
"""

from __future__ import annotations

import csv
import io
import itertools
from pathlib import Path
import random
from typing import Any, Sequence
import unicodedata

import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from .ctc_vocab import CTCCharVocab
    from .data_utils import norm_text
    from .dataset import preprocess_ink_3ch
except ImportError:
    from ctc_vocab import CTCCharVocab
    from data_utils import norm_text
    from dataset import preprocess_ink_3ch


IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
_SKIP_CATEGORIES: set[str] = {"Cf"}


def clean_muharaf_text(raw: Any) -> str:
    """Strip invisible format/bidi markers, normalize whitespace, and apply NFC normalization."""
    if raw is None:
        return ""
    s = str(raw)
    cleaned_chars: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in _SKIP_CATEGORIES:
            continue
        if cat == "Cc":
            cleaned_chars.append(" ")
            continue
        cleaned_chars.append(ch)
    return norm_text("".join(cleaned_chars))


def _extract_group_key(sample_id: str) -> str:
    """Infer page/document group ID from filenames or stems for leak-free 95/5 splitting."""
    stem = Path(sample_id).stem
    for sep in ("_line", "__line", "-line"):
        if sep in stem:
            return stem.split(sep, 1)[0]
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def _deterministic_grouped_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.05,
    seed: int = 1337,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records 95/5 grouped by page/document ID so lines from one page never leak."""
    if len(records) < 2:
        return list(records), list(records)
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        gk = str(rec.get("group_id") or _extract_group_key(str(rec.get("id", "0"))))
        groups.setdefault(gk, []).append(rec)

    keys = sorted(groups.keys())
    if len(keys) >= 2:
        random.Random(seed).shuffle(keys)
        n_val_groups = max(1, int(round(len(keys) * val_ratio)))
        n_val_groups = min(n_val_groups, len(keys) - 1)
        val_keys = set(keys[:n_val_groups])
        tr, va = [], []
        for k in keys:
            (va if k in val_keys else tr).extend(groups[k])
        return tr, va

    idx_order = list(range(len(records)))
    random.Random(seed).shuffle(idx_order)
    n_val = max(1, min(len(records) - 1, int(round(len(records) * val_ratio))))
    val_idx = set(idx_order[:n_val])
    return [r for i, r in enumerate(records) if i not in val_idx], [r for i, r in enumerate(records) if i in val_idx]


def _pick_image_and_text_cols(cols: Sequence[str]) -> tuple[str, str]:
    low = {c.lower(): c for c in cols}
    img_col = next(
        (low[k] for k in ("image", "img", "image_path", "path", "file_name", "filename", "file") if k in low),
        None,
    )
    txt_col = next(
        (low[k] for k in ("text", "gt_text", "gt_normalized", "transcript", "transcription", "label") if k in low),
        None,
    )
    if img_col is None or txt_col is None:
        raise KeyError(f"Could not detect image/text columns from {list(cols)}")
    return img_col, txt_col


def _decode_pil_from_record(rec: dict[str, Any]) -> Image.Image:
    """Open PIL image cleanly from path, PIL object, HF dict bytes, or array."""
    if "path" in rec and rec["path"] is not None:
        im = Image.open(rec["path"])
        im.load()
        out = im
    else:
        raw_img = rec.get("image")
        if isinstance(raw_img, Image.Image):
            out = raw_img.copy()
        elif isinstance(raw_img, dict):
            if raw_img.get("bytes") is not None:
                out = Image.open(io.BytesIO(raw_img["bytes"]))
                out.load()
            elif raw_img.get("path"):
                out = Image.open(raw_img["path"])
                out.load()
            else:
                raise ValueError(f"Unsupported image dict keys: {list(raw_img.keys())}")
        elif isinstance(raw_img, (bytes, bytearray)):
            out = Image.open(io.BytesIO(raw_img))
            out.load()
        else:
            out = Image.fromarray(raw_img)

    bbox = rec.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x0, y0, x1, y1 = [int(round(float(v))) for v in bbox]
        if x1 > x0 and y1 > y0:
            out = out.crop((max(0, x0), max(0, y0), min(out.width, x1), min(out.height, y1)))
    if out.width <= 0 or out.height <= 0:
        raise ValueError(f"Invalid empty image size {out.size}")
    return out


def _filter_hf_split(
    ds_iter: Any,
    split_label: str,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Extract clean Muharaf records from an HF iterable/dataset split."""
    records: list[dict[str, Any]] = []
    skipped_empty = 0
    img_col: str | None = None
    txt_col: str | None = None

    it = enumerate(ds_iter)
    if limit > 0:
        it = itertools.islice(it, max(limit * 2, limit))

    for i, row in it:
        if img_col is None:
            img_col, txt_col = _pick_image_and_text_cols(list(row.keys()))
        txt = clean_muharaf_text(row.get(txt_col))
        raw_im = row.get(img_col)
        if not txt or raw_im is None:
            skipped_empty += 1
            continue
        rec: dict[str, Any] = {
            "id": str(row.get("id") or row.get("line_id") or f"{split_label}_{i:06d}"),
            "image": raw_im,
            "text": txt,
        }
        if "bbox" in row and row["bbox"] is not None:
            rec["bbox"] = row["bbox"]
        elif all(k in row for k in ("x", "y", "width", "height")):
            rec["bbox"] = [row["x"], row["y"], row["x"] + row["width"], row["y"] + row["height"]]
        gid = row.get("page_id") or row.get("document_id") or row.get("doc_id")
        if gid is not None:
            rec["group_id"] = str(gid)
        records.append(rec)
        if limit > 0 and len(records) >= limit:
            break

    if skipped_empty > 0:
        print(f"[MUHARAF:{split_label}] Skipped {skipped_empty} empty/missing items cleanly.", flush=True)
    return records


def _load_hf_muharaf(
    hf_dataset: str,
    limit: int = 0,
    val_ratio: float = 0.05,
    seed: int = 1337,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    try:
        from datasets import get_dataset_split_names, load_dataset
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Loading Muharaf from Hugging Face requires the `datasets` package (`pip install datasets`)."
        ) from exc

    avail_splits: list[str]
    try:
        avail_splits = list(get_dataset_split_names(hf_dataset))
    except Exception:
        avail_splits = ["train", "validation"]

    train_split = "train" if "train" in avail_splits else avail_splits[0]
    val_split = next((s for s in ("validation", "val", "dev") if s in avail_splits), None)
    use_streaming = limit > 0

    if use_streaming:
        ds_tr = load_dataset(hf_dataset, split=train_split, streaming=True)
        train_records = _filter_hf_split(ds_tr, "train", limit=limit)
        if val_split is not None:
            ds_va = load_dataset(hf_dataset, split=val_split, streaming=True)
            val_records = _filter_hf_split(ds_va, "val", limit=limit)
        else:
            train_records, val_records = _deterministic_grouped_split(train_records, val_ratio=val_ratio, seed=seed)
        return train_records, val_records, f"hf://{hf_dataset} (streaming limit={limit})"

    ds_dict = load_dataset(hf_dataset)
    ds_tr = ds_dict[train_split]
    train_records = _filter_hf_split(ds_tr, "train", limit=0)
    if val_split is not None and val_split in ds_dict:
        val_records = _filter_hf_split(ds_dict[val_split], "val", limit=0)
    else:
        train_records, val_records = _deterministic_grouped_split(train_records, val_ratio=val_ratio, seed=seed)
    return train_records, val_records, f"hf://{hf_dataset}"


def _resolve_local_path(root: Path, rel_or_abs: str) -> Path | None:
    raw = rel_or_abs.strip().replace("\\", "/")
    cands = [Path(raw), root / raw, root / "images" / raw]
    for c in cands:
        if c.is_file():
            return c
    return None


def _load_manifest_or_csv(root: Path, limit: int, val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str] | None:
    meta_csv = root / "metadata.csv"
    tr_man = root / "train_manifest.txt"
    va_man = next((root / f for f in ("val_manifest.txt", "validation_manifest.txt") if (root / f).is_file()), None)

    csv_rows: list[dict[str, Any]] = []
    if meta_csv.is_file():
        with open(meta_csv, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            img_col, txt_col = _pick_image_and_text_cols(cols)
            low = {c.lower(): c for c in cols}
            split_col = low.get("split")
            group_col = low.get("page_id") or low.get("document_id") or low.get("book_id")
            for idx, r in enumerate(reader):
                p = _resolve_local_path(root, str(r.get(img_col, "")))
                txt = clean_muharaf_text(r.get(txt_col))
                if p is None or not txt:
                    continue
                sp_raw = str(r.get(split_col, "")).strip().lower() if split_col else ""
                csv_rows.append({
                    "id": p.stem,
                    "path": str(p),
                    "text": txt,
                    "split": sp_raw,
                    "group_id": str(r.get(group_col)) if group_col and r.get(group_col) else _extract_group_key(p.stem),
                })

    if tr_man.is_file():
        by_stem = {r["id"]: r for r in csv_rows}
        by_rel = {Path(r["path"]).name: r for r in csv_rows}

        def _read_manifest(mpath: Path, cap: int) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for ln in mpath.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                p = _resolve_local_path(root, ln)
                if p is None:
                    continue
                rec = by_stem.get(p.stem) or by_rel.get(p.name)
                if rec is not None:
                    out.append({"id": rec["id"], "path": rec["path"], "text": rec["text"], "group_id": rec["group_id"]})
                    continue
                txt_path = next((cand for cand in (p.with_suffix(".gt.txt"), Path(f"{p}.gt.txt"), p.with_suffix(".txt")) if cand.is_file()), None)
                if txt_path is not None:
                    txt = clean_muharaf_text(txt_path.read_text(encoding="utf-8"))
                    if txt:
                        out.append({"id": p.stem, "path": str(p), "text": txt, "group_id": _extract_group_key(p.stem)})
                if cap > 0 and len(out) >= cap:
                    break
            return out

        tr = _read_manifest(tr_man, limit)
        if va_man is not None:
            va = _read_manifest(va_man, limit)
        else:
            tr, va = _deterministic_grouped_split(tr, val_ratio=val_ratio, seed=seed)
            if limit > 0:
                tr, va = tr[:limit], va[:limit]
        return tr, va, f"local-manifest://{root}"

    if meta_csv.is_file() and csv_rows:
        tr = [r for r in csv_rows if r["split"] in ("train", "tr")]
        va = [r for r in csv_rows if r["split"] in ("val", "validation", "dev")]
        if not tr:
            unassigned = [r for r in csv_rows if r["split"] not in ("test", "te")]
            tr, va = _deterministic_grouped_split(unassigned, val_ratio=val_ratio, seed=seed)
        elif not va:
            tr, va = _deterministic_grouped_split(tr, val_ratio=val_ratio, seed=seed)
        if limit > 0:
            tr, va = tr[:limit], va[:limit]
        return tr, va, f"local-csv://{root}"

    return None


def _load_sidecar_dir(root: Path, limit: int, val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    def _scan_dir(base: Path) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        skipped = 0
        for p in sorted(base.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            gt_path = None
            base_no_ext = p.with_suffix("")
            for cand in (
                p.with_suffix(".gt.txt"),
                Path(f"{p}.gt.txt"),
                Path(f"{base_no_ext}.gt.txt"),
                p.with_suffix(".txt"),
            ):
                if cand.is_file():
                    gt_path = cand
                    break
            if gt_path is None:
                continue
            txt = clean_muharaf_text(gt_path.read_text(encoding="utf-8"))
            if not txt:
                skipped += 1
                continue
            recs.append({
                "id": p.stem,
                "path": str(p),
                "text": txt,
                "group_id": f"{p.parent.name}/{_extract_group_key(p.stem)}",
            })
        if skipped > 0:
            print(f"[MUHARAF:{base.name}] Skipped {skipped} empty sidecar transcripts.", flush=True)
        return recs

    tr_dir = next((root / d for d in ("train", "Train") if (root / d).is_dir()), None)
    va_dir = next((root / d for d in ("val", "validation", "Val", "Validation", "dev") if (root / d).is_dir()), None)
    if tr_dir is not None and va_dir is not None:
        tr, va = _scan_dir(tr_dir), _scan_dir(va_dir)
    elif tr_dir is not None:
        tr, va = _deterministic_grouped_split(_scan_dir(tr_dir), val_ratio=val_ratio, seed=seed)
    else:
        tr, va = _deterministic_grouped_split(_scan_dir(root), val_ratio=val_ratio, seed=seed)

    if limit > 0:
        tr, va = tr[:limit], va[:limit]
    return tr, va, f"local-sidecar://{root}"


def load_muharaf_records(
    hf_dataset: str = "aamijar/muharaf-public",
    muharaf_dir: str | Path | None = None,
    limit: int = 0,
    val_ratio: float = 0.05,
    seed: int = 1337,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load clean Muharaf train and validation records from HF or local fallback directory."""
    if muharaf_dir:
        root = Path(muharaf_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Muharaf directory not found: {root}")
        loaded = _load_manifest_or_csv(root, limit=limit, val_ratio=val_ratio, seed=seed)
        if loaded is None:
            loaded = _load_sidecar_dir(root, limit=limit, val_ratio=val_ratio, seed=seed)
        tr, va, desc = loaded
    else:
        tr, va, desc = _load_hf_muharaf(hf_dataset=hf_dataset, limit=limit, val_ratio=val_ratio, seed=seed)

    if not tr:
        raise RuntimeError(f"No valid training samples found in Muharaf source ({desc}).")
    if not va:
        tr, va = _deterministic_grouped_split(tr, val_ratio=val_ratio, seed=seed)
    return tr, va, desc


def build_muharaf_ctc_vocab(train_records: Sequence[dict[str, Any]]) -> CTCCharVocab:
    """Build deterministic Muharaf CTC character vocabulary sorted in NFC order."""
    return CTCCharVocab.from_texts(r["text"] for r in train_records)


class MuharafCTCDataset(Dataset):
    """Variable-width 3-channel ink + CTC dataset matching UnifiedHTR image preprocessing."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        split: str,
        ctc_vocab: CTCCharVocab,
        height: int = 64,
        min_width: int = 16,
        max_width: int = 1280,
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
                pixel_values = preprocess_ink_3ch(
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
                        f"[WARN Muharaf:{self.split}] Skipping bad item {rec.get('id', cur)} ({exc})",
                        flush=True,
                    )
        raise RuntimeError(f"Failed to load 8 consecutive Muharaf items starting at idx={idx}.")


def muharaf_collate_fn(batch: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """Right-pad 3-channel Muharaf line tensors with 0.0 to max_w (multiple of 4)."""
    valid_items = [it for it in batch if it is not None and int(it.get("ctc_target_length", 0)) > 0]
    if not valid_items:
        raise ValueError("Empty valid batch passed to muharaf_collate_fn.")

    bsz = len(valid_items)
    channels = int(valid_items[0]["pixel_values"].shape[0])
    height = int(valid_items[0]["pixel_values"].shape[1])
    widths = [int(it.get("orig_width", it["pixel_values"].shape[-1])) for it in valid_items]
    max_w = max(4, ((max(widths) + 3) // 4) * 4)

    pixel_values = torch.zeros((bsz, channels, height, max_w), dtype=torch.float32)
    t_enc_max = max_w // 4
    enc_lengths = torch.tensor([min(t_enc_max, max(1, (w + 3) // 4)) for w in widths], dtype=torch.long)
    encoder_attention_mask = torch.zeros((bsz, t_enc_max), dtype=torch.long)

    max_ctc_len = max(int(it["ctc_target_length"]) for it in valid_items)
    ctc_targets = torch.zeros((bsz, max(1, max_ctc_len)), dtype=torch.long)
    ctc_target_lengths = torch.zeros((bsz,), dtype=torch.long)

    for i, item in enumerate(valid_items):
        pv_i = item["pixel_values"]
        w_i = min(max_w, int(pv_i.shape[-1]))
        pixel_values[i, :, :, :w_i] = pv_i[:, :, :w_i]
        t_i = int(enc_lengths[i].item())
        encoder_attention_mask[i, :t_i] = 1
        c_len = int(item["ctc_target_length"])
        ctc_target_lengths[i] = c_len
        ctc_targets[i, :c_len] = item["ctc_targets"][:c_len]

    return {
        "pixel_values": pixel_values,
        "encoder_attention_mask": encoder_attention_mask,
        "enc_lengths": enc_lengths,
        "ctc_targets": ctc_targets,
        "ctc_target_lengths": ctc_target_lengths,
        "texts": [str(it["text"]) for it in valid_items],
    }
