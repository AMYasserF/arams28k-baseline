#!/usr/bin/env python3
"""Reviewer-Proof Zero-Retrain Joint CTC-Attention N-Best Beam Rescoring + Efficiency Profiler.

Uses ONE fixed scalar knob `lambda` with matched Sum-to-Sum sequence log-likelihoods:
    Score(y) = (1 - lambda) * att_score(y) + lambda * log P_ctc(y | x)

Reports two operating points on official AraMS-28k test (6,744 lines):
  1. Zero-Tuning Default (`lambda = 0.30`): mirrors the 0.7 CE + 0.3 CTC training loss ratio.
  2. Single-Scalar Val-Selected (`lambda*`): best lambda on val (1,486 lines) from the 1D grid.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parents[2]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from ctc_vocab import CTCCharVocab  # noqa: E402
from data_utils import BOOK_TO_SCRIPT_NAME, norm_text  # noqa: E402

try:
    from rapidfuzz.distance import Levenshtein as _LevDist
except ImportError:  # pragma: no cover
    _LevDist = None


def log(*args: Any) -> None:
    print(*args, flush=True)


def _ortho_fold(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def _edit_dist_py(a: Any, b: Any) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _lev(a: Any, b: Any) -> int:
    if _LevDist is not None:
        return int(_LevDist.distance(a, b))
    return int(_edit_dist_py(a, b))


def compute_htr_metrics(
    preds: list[str],
    refs: list[str],
    ctc_preds: list[str] | None = None,
    books: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Paper 1 identical Strict CER, Ortho CER, True Corpus/Mean WER, Catastrophic, & CTC CER."""
    rows = []
    for idx, (pred_raw, ref_raw) in enumerate(zip(preds, refs)):
        p = norm_text(pred_raw)
        r = norm_text(ref_raw)
        c_ed = _lev(p, r)
        o_p, o_r = _ortho_fold(p), _ortho_fold(r)
        o_ed = _lev(o_p, o_r)
        pw, rw = p.split(), r.split()
        w_ed = _lev(rw, pw)
        ctc_p = norm_text(ctc_preds[idx]) if ctc_preds is not None else ""
        ctc_ed = _lev(ctc_p, r) if ctc_preds is not None else 0
        rows.append({
            "book_id": books[idx] if books is not None else "ALL",
            "gt_len": len(r),
            "gt_len_nz": max(1, len(r)),
            "char_edits": c_ed,
            "line_cer": c_ed / max(1, len(r)),
            "ortho_len": max(1, len(o_r)),
            "ortho_edits": o_ed,
            "gt_words": max(1, len(rw)),
            "word_edits": w_ed,
            "line_wer": w_ed / max(1, len(rw)),
            "ctc_edits": ctc_ed,
        })
    df_m = pd.DataFrame(rows)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {
                "n": 0, "strict_corpus_cer_pct": 0.0, "ortho_corpus_cer_pct": 0.0,
                "true_corpus_wer_pct": 0.0, "true_mean_wer_pct": 0.0,
                "ctc_corpus_cer_pct": 0.0, "catastrophic_count": 0, "catastrophic_rate_pct": 0.0,
                "exact_match": 0.0,
            }
        tot_gt = int(sub["gt_len"].sum())
        tot_gt_nz = int(sub["gt_len_nz"].sum())
        denom_c = max(tot_gt if tot_gt > 0 else tot_gt_nz, 1)
        cat_n = int((sub["line_cer"] > 0.50).sum())
        exact_n = int((sub["char_edits"] == 0).sum())
        return {
            "n": n,
            "strict_corpus_cer_pct": round(100.0 * float(sub["char_edits"].sum()) / denom_c, 4),
            "ortho_corpus_cer_pct": round(100.0 * float(sub["ortho_edits"].sum()) / max(int(sub["ortho_len"].sum()), 1), 4),
            "true_corpus_wer_pct": round(100.0 * float(sub["word_edits"].sum()) / max(int(sub["gt_words"].sum()), 1), 4),
            "true_mean_wer_pct": round(100.0 * float(sub["line_wer"].mean()), 4),
            "ctc_corpus_cer_pct": round(100.0 * float(sub["ctc_edits"].sum()) / denom_c, 4) if ctc_preds is not None else 0.0,
            "catastrophic_count": cat_n,
            "catastrophic_rate_pct": round(100.0 * cat_n / n, 4),
            "exact_match": round(exact_n / n, 4),
        }

    out: dict[str, Any] = {"overall": _agg(df_m), "per_book": {}}
    if books is not None:
        for bk in sorted(df_m["book_id"].unique()):
            agg_b = _agg(df_m[df_m["book_id"] == bk])
            agg_b["script"] = BOOK_TO_SCRIPT_NAME.get(bk, bk)
            out["per_book"][bk] = agg_b
    return out


def export_unified_predictions(
    res: dict[str, Any],
    save_preds_dir: str | Path,
    split: str,
    num_beams: int,
    ckpt: str,
) -> dict[str, Any]:
    """Write standard unified_preds_all.csv, per-book CSVs, and eval_summary.json."""
    out_dir = Path(save_preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame({
        "line_uid": res["line_uids"],
        "book_id": res["books"],
        "gt_normalized": [norm_text(r) for r in res["refs"]],
        "unified_pred": [norm_text(p) for p in res["preds"]],
        "ctc_pred": [norm_text(c) for c in res["ctc_preds"]],
    })
    df_all.to_csv(out_dir / "unified_preds_all.csv", index=False, encoding="utf-8-sig")

    for bk, sub in df_all.groupby("book_id", sort=True):
        sub.to_csv(out_dir / f"unified_preds_{bk}.csv", index=False, encoding="utf-8-sig")

    summary = {
        "checkpoint": str(ckpt),
        "split": split,
        "num_beams": int(num_beams),
        "overall": {
            "lines": int(res["n_gen"]),
            "strict_corpus_cer_pct": res["val_cer_pct"],
            "ortho_corpus_cer_pct": res["val_ortho_cer_pct"],
            "true_corpus_wer_pct": res["val_wer_pct"],
            "true_mean_wer_pct": res["val_mean_wer_pct"],
            "ctc_corpus_cer_pct": res["val_ctc_cer_pct"],
            "catastrophic_count": res["val_catastrophic_count"],
        },
        "per_book": res["per_book"],
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[EXPORT] Wrote unified_preds_all.csv + per-book CSVs + eval_summary.json -> {out_dir}")
    return summary


LAMBDA_GRID: tuple[float, ...] = (
    0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80,
)
ZERO_TUNE_LAMBDA: float = 0.30
SCORING_MODE: str = "sum_to_sum"
INVALID_CTC_SCORE: float = -1e4
EARLY_EXIT_TAUS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99, 1.01)


def _sync_time(device: Any) -> float:
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _peak_vram_mb(device: Any) -> float:
    import torch
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _reset_peak_vram(device: Any) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


# ─────────────────────────────────────────────────────────────────────────────
# Exact FP32 CTC Candidate Scoring (with Strict Mathematical Validity Guards)
# ─────────────────────────────────────────────────────────────────────────────

def _validate_ctc_target(
    text: str,
    t_enc: int,
    ctc_vocab: CTCCharVocab,
) -> tuple[str, int, list[int] | None, str]:
    """Check whether `text` admits a mathematically valid CTC path of length <= t_enc."""
    cleaned = norm_text(text)
    char_len = len(cleaned)
    if char_len == 0:
        return cleaned, 0, None, "empty"

    tok_map = ctc_vocab.token_to_id
    target_ids: list[int] = []
    for ch in cleaned:
        tid = tok_map.get(ch)
        if tid is None:
            return cleaned, char_len, None, "oov"
        target_ids.append(tid)

    adj_repeats = sum(1 for a, b in zip(target_ids, target_ids[1:]) if a == b)
    if len(target_ids) + adj_repeats > int(t_enc):
        return cleaned, char_len, None, "impossible_length"

    return cleaned, char_len, target_ids, "ok"


def score_single_candidate_ctc(
    ctc_log_probs_1line: Any,
    t_enc: int,
    text: str,
    ctc_vocab: CTCCharVocab,
) -> dict[str, Any]:
    """Score one candidate string against FP32 CTC log-probs (T, V) with strict validity guards."""
    import torch
    import torch.nn.functional as F

    cleaned, char_len, target_ids, reason = _validate_ctc_target(text, t_enc, ctc_vocab)
    if target_ids is None:
        return {
            "text": cleaned,
            "char_len": char_len,
            "ctc_logp": INVALID_CTC_SCORE,
            "ctc_logp_per_char": INVALID_CTC_SCORE,
            "ctc_valid": False,
            "ctc_reason": reason,
        }

    dev = ctc_log_probs_1line.device
    lp_t = ctc_log_probs_1line[: int(t_enc)].float().unsqueeze(1).contiguous()  # (T, 1, V)
    tgt = torch.tensor(target_ids, dtype=torch.long, device=dev)
    in_len = torch.tensor([int(t_enc)], dtype=torch.long, device=dev)
    tgt_len = torch.tensor([len(target_ids)], dtype=torch.long, device=dev)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        nll = F.ctc_loss(
            lp_t,
            tgt,
            in_len,
            tgt_len,
            blank=0,
            reduction="none",
            zero_infinity=False,
        )
    val = float(nll.item())
    if not math.isfinite(val):
        return {
            "text": cleaned,
            "char_len": char_len,
            "ctc_logp": INVALID_CTC_SCORE,
            "ctc_logp_per_char": INVALID_CTC_SCORE,
            "ctc_valid": False,
            "ctc_reason": "non_finite",
        }
    ctc_logp = -val
    return {
        "text": cleaned,
        "char_len": char_len,
        "ctc_logp": ctc_logp,
        "ctc_logp_per_char": ctc_logp / max(1, char_len),
        "ctc_valid": True,
        "ctc_reason": "ok",
    }


def score_nbest_batch_ctc(
    ctc_log_probs: Any,
    enc_lengths: Any,
    cand_texts_per_line: list[list[str]],
    att_scores_per_line: list[list[float]],
    ctc_vocab: CTCCharVocab,
) -> list[list[dict[str, Any]]]:
    """Batch-score B x K candidates via exact FP32 F.ctc_loss(..., reduction='none', zero_infinity=False)."""
    import torch
    import torch.nn.functional as F

    bsz = len(cand_texts_per_line)
    dev = ctc_log_probs.device
    results: list[list[dict[str, Any]]] = [[] for _ in range(bsz)]

    valid_meta: list[tuple[int, int, int]] = []  # (line_i, rank_k, char_len)
    valid_batch_idx: list[int] = []
    valid_in_lens: list[int] = []
    valid_targets: list[list[int]] = []

    for i in range(bsz):
        t_i = max(1, int(enc_lengths[i].item()))
        for k, (raw_txt, att_sc) in enumerate(zip(cand_texts_per_line[i], att_scores_per_line[i])):
            cleaned, char_len, target_ids, reason = _validate_ctc_target(raw_txt, t_i, ctc_vocab)
            entry = {
                "rank": k,
                "text": cleaned,
                "att_score": float(att_sc),
                "char_len": char_len,
                "ctc_logp": INVALID_CTC_SCORE,
                "ctc_logp_per_char": INVALID_CTC_SCORE,
                "ctc_valid": False,
                "ctc_reason": reason,
            }
            results[i].append(entry)
            if target_ids is not None:
                valid_meta.append((i, k, char_len))
                valid_batch_idx.append(i)
                valid_in_lens.append(t_i)
                valid_targets.append(target_ids)

    if not valid_meta:
        return results

    n_val = len(valid_meta)
    max_s = max(len(t) for t in valid_targets)
    idx_tensor = torch.tensor(valid_batch_idx, dtype=torch.long, device=dev)
    lp_sel = ctc_log_probs.index_select(0, idx_tensor).float().transpose(0, 1).contiguous()  # (T, N_val, V)

    targets_2d = torch.zeros((n_val, max_s), dtype=torch.long, device=dev)
    tgt_lens = torch.zeros((n_val,), dtype=torch.long, device=dev)
    for j, t_ids in enumerate(valid_targets):
        s_len = len(t_ids)
        targets_2d[j, :s_len] = torch.tensor(t_ids, dtype=torch.long, device=dev)
        tgt_lens[j] = s_len
    in_lens = torch.tensor(valid_in_lens, dtype=torch.long, device=dev)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        nlls = F.ctc_loss(
            lp_sel,
            targets_2d,
            in_lens,
            tgt_lens,
            blank=0,
            reduction="none",
            zero_infinity=False,
        )

    nlls_cpu = nlls.detach().cpu().tolist()
    for (i, k, char_len), nll_val in zip(valid_meta, nlls_cpu):
        if math.isfinite(nll_val):
            ctc_logp = -float(nll_val)
            results[i][k]["ctc_logp"] = ctc_logp
            results[i][k]["ctc_logp_per_char"] = ctc_logp / max(1, char_len)
            results[i][k]["ctc_valid"] = True
            results[i][k]["ctc_reason"] = "ok"
        else:
            results[i][k]["ctc_valid"] = False
            results[i][k]["ctc_reason"] = "non_finite"

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Single-Pass N-Best Extraction, Caching & Efficiency Profiling
# ─────────────────────────────────────────────────────────────────────────────

def _make_split_dataset(
    data_dir: str | Path,
    split: str,
    tok: Any,
    ctc_vocab: CTCCharVocab,
    meta: dict[str, Any],
    limit: int = 0,
) -> Any:
    from dataset import UnifiedHTRDataset

    icfg = meta.get("image", {})
    dcfg = meta.get("data", {})
    return UnifiedHTRDataset(
        data_dir=data_dir,
        split=split,
        tokenizer=tok,
        ctc_vocab=ctc_vocab,
        height=int(icfg.get("height", 64)),
        min_width=int(icfg.get("min_width", 16)),
        max_width=int(icfg.get("max_width", 1280)),
        rtl_flip=bool(icfg.get("rtl_flip", True)),
        max_text_length=int(dcfg.get("max_text_length", 64)),
        main_only=bool(dcfg.get("main_only", True)),
        exclude_corrupt_train=False,
        p_blank=0.0,
        augment=False,
        limit=limit,
    )


def _profile_ctc_and_greedy_pass(
    model: Any,
    tok: Any,
    ctc_vocab: CTCCharVocab,
    ds: Any,
    device: Any,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
    max_new_tokens: int,
    profile_max_lines: int = 256,
) -> dict[str, float]:
    """Measure dedicated CTC-only peak VRAM & greedy (beams=1) speed on up to profile_max_lines."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from dataset import unified_collate_fn
    from train_unified import _autocast, _move_batch

    model.eval()
    n = len(ds)
    if profile_max_lines > 0 and n > profile_max_lines:
        idx = sorted(set(np.linspace(0, n - 1, profile_max_lines).astype(int).tolist()))
        sub_ds: Any = Subset(ds, idx)
    else:
        sub_ds = ds
    nw = num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=unified_collate_fn)

    with torch.no_grad():
        # 1) Encoder + CTC-only isolated pass (records clean peak VRAM without decoder KV cache)
        _reset_peak_vram(device)
        t0 = _sync_time(device)
        n_ctc = 0
        for batch in loader:
            mb = _move_batch(batch, device)
            with _autocast(device, use_amp):
                enc = model.encode(mb["pixel_values"], mb["encoder_attention_mask"], mb["enc_lengths"])
            lp = F.log_softmax(enc["ctc_logits"].float(), dim=-1)
            _ = model.ctc_decode_greedy(lp, enc["enc_lengths"], ctc_vocab, batch_size=int(mb["pixel_values"].shape[0]))
            n_ctc += int(mb["pixel_values"].shape[0])
        ctc_sec = max(1e-6, _sync_time(device) - t0)
        ctc_peak_mb = _peak_vram_mb(device)

        # 2) Greedy (beams=1) pass
        _reset_peak_vram(device)
        t1 = _sync_time(device)
        n_gr = 0
        for batch in loader:
            mb = _move_batch(batch, device)
            with _autocast(device, use_amp):
                _ = model.generate(
                    pixel_values=mb["pixel_values"],
                    encoder_attention_mask=mb["encoder_attention_mask"],
                    enc_lengths=mb["enc_lengths"],
                    tokenizer=tok,
                    ctc_vocab=ctc_vocab,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    return_ctc=True,
                )
            n_gr += int(mb["pixel_values"].shape[0])
        gr_sec = max(1e-6, _sync_time(device) - t1)
        gr_peak_mb = _peak_vram_mb(device)

    return {
        "profile_subset_lines": float(n_gr),
        "ctc_only_isolated_lines_per_sec": round(n_ctc / ctc_sec, 3),
        "ctc_only_isolated_ms_per_line": round(1000.0 * ctc_sec / max(1, n_ctc), 3),
        "ctc_only_peak_vram_mb": round(ctc_peak_mb, 2),
        "greedy_beams1_lines_per_sec": round(n_gr / gr_sec, 3),
        "greedy_beams1_ms_per_line": round(1000.0 * gr_sec / max(1, n_gr), 3),
        "greedy_beams1_peak_vram_mb": round(gr_peak_mb, 2),
    }


def extract_nbest_split(
    model: Any,
    tok: Any,
    ctc_vocab: CTCCharVocab,
    ds: Any,
    device: Any,
    use_amp: bool,
    num_beams: int,
    max_new_tokens: int,
    length_penalty: float,
    batch_size: int,
    num_workers: int,
    split_name: str,
    cache_path: Path,
    profile_path: Path,
    profile_greedy: bool = False,
    profile_max_lines: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Single-pass encoder + K-beam decoder + exact FP32 CTC scoring with JSONL caching."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from dataset import unified_collate_fn
    from model import TROCR_BOS_ID, TROCR_EOS_ID, TROCR_PAD_ID
    from train_unified import _autocast, _move_batch

    model.eval()
    nw = num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=unified_collate_fn)

    extra_prof: dict[str, float] = {}
    if profile_greedy:
        extra_prof = _profile_ctc_and_greedy_pass(
            model=model,
            tok=tok,
            ctc_vocab=ctc_vocab,
            ds=ds,
            device=device,
            use_amp=use_amp,
            batch_size=batch_size,
            num_workers=num_workers,
            max_new_tokens=max_new_tokens,
            profile_max_lines=profile_max_lines,
        )

    _reset_peak_vram(device)
    records: list[dict[str, Any]] = []
    enc_ctc_sec = 0.0
    beam_dec_sec = 0.0
    rescore_sec = 0.0
    total_start = _sync_time(device)
    k_beams = int(num_beams)

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            mb = _move_batch(batch, device)
            bsz = int(mb["pixel_values"].shape[0])

            # 1. Single-pass encoder + FP32 CTC log-probs + greedy decode + CTC confidence
            t0 = _sync_time(device)
            with _autocast(device, use_amp):
                enc = model.encode(mb["pixel_values"], mb["encoder_attention_mask"], mb["enc_lengths"])
            enc_features = enc["enc_features"]
            aligned_mask = model._ensure_cross_attn_mask(enc_features, enc["encoder_attention_mask"])
            aligned_lengths = enc["enc_lengths"]
            if enc["ctc_logits"] is None:
                raise RuntimeError("Checkpoint has use_ctc=False; CTC rescoring requires an auxiliary CTC head.")
            ctc_log_probs = F.log_softmax(enc["ctc_logits"].float(), dim=-1)  # (B, T, V) FP32
            ctc_preds = model.ctc_decode_greedy(ctc_log_probs, aligned_lengths, ctc_vocab, batch_size=bsz)
            frame_max_prob = ctc_log_probs.exp().max(dim=-1).values.detach().cpu()  # (B, T)
            ctc_confs = [
                float(frame_max_prob[i, : max(1, int(aligned_lengths[i].item()))].mean().item())
                for i in range(bsz)
            ]
            enc_ctc_sec += _sync_time(device) - t0

            # 2. K-beam decoder generation matching train_unified.py settings exactly
            t1 = _sync_time(device)
            kw: dict[str, Any] = {
                "encoder_hidden_states": enc_features,
                "encoder_attention_mask": aligned_mask,
                "decoder_start_token_id": TROCR_BOS_ID,
                "bos_token_id": TROCR_BOS_ID,
                "pad_token_id": TROCR_PAD_ID,
                "eos_token_id": TROCR_EOS_ID,
                "num_beams": k_beams,
                "num_return_sequences": k_beams,
                "max_new_tokens": int(max_new_tokens),
                "use_cache": True,
                "return_dict_in_generate": True,
                "output_scores": True,
                "early_stopping": True,
            }
            if k_beams > 1:
                kw["length_penalty"] = float(length_penalty)
            past_kv = model._build_decoder_past_key_values()
            if past_kv is not None:
                kw["past_key_values"] = past_kv

            with _autocast(device, use_amp):
                gen_out = model.decoder.generate(**kw)

            seq_ids = gen_out.sequences  # (B * K, L)
            decoded_flat = tok.batch_decode(seq_ids.tolist(), skip_special_tokens=True)
            raw_scores = getattr(gen_out, "sequences_scores", None)
            if raw_scores is not None:
                scores_flat = [float(s) for s in raw_scores.detach().cpu().tolist()]
            else:
                scores_flat = [0.0] * len(decoded_flat)

            cand_texts_per_line = [decoded_flat[i * k_beams : (i + 1) * k_beams] for i in range(bsz)]
            att_scores_per_line = [scores_flat[i * k_beams : (i + 1) * k_beams] for i in range(bsz)]
            beam_dec_sec += _sync_time(device) - t1

            # 3. Exact FP32 CTC forward scoring for all B x K candidates
            t2 = _sync_time(device)
            scored_batch = score_nbest_batch_ctc(
                ctc_log_probs=ctc_log_probs,
                enc_lengths=aligned_lengths,
                cand_texts_per_line=cand_texts_per_line,
                att_scores_per_line=att_scores_per_line,
                ctc_vocab=ctc_vocab,
            )
            rescore_sec += _sync_time(device) - t2

            for i in range(bsz):
                records.append({
                    "line_uid": batch["line_uid"][i],
                    "book_id": batch["book_id"][i],
                    "gt_normalized": norm_text(batch["gt_normalized"][i]),
                    "enc_length": int(aligned_lengths[i].item()),
                    "ctc_pred": norm_text(ctc_preds[i]),
                    "ctc_conf": round(ctc_confs[i], 6),
                    "candidates": scored_batch[i],
                })

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == len(loader):
                log(f"  [EXTRACT {split_name}] {len(records)}/{len(ds)} lines ({_sync_time(device) - total_start:.1f}s)")

    total_sec = max(1e-6, _sync_time(device) - total_start)
    n_lines = max(1, len(records))
    full_decode_sec = max(1e-6, enc_ctc_sec + beam_dec_sec + rescore_sec)
    profile: dict[str, Any] = {
        "split": split_name,
        "lines": len(records),
        "num_beams": k_beams,
        "length_penalty": float(length_penalty),
        "wall_sec": round(total_sec, 3),
        "ctc_only_lines_per_sec": round(n_lines / max(1e-6, enc_ctc_sec), 3),
        "ctc_only_ms_per_line": round(1000.0 * enc_ctc_sec / n_lines, 3),
        "beam_decode_only_ms_per_line": round(1000.0 * beam_dec_sec / n_lines, 3),
        "ctc_rescore_overhead_ms_per_line": round(1000.0 * rescore_sec / n_lines, 3),
        "full_beams_lines_per_sec": round(n_lines / full_decode_sec, 3),
        "full_beams_ms_per_line": round(1000.0 * full_decode_sec / n_lines, 3),
        "beam_peak_vram_mb": round(_peak_vram_mb(device), 2),
    }
    profile.update(extra_prof)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[CACHE SAVED] {len(records)} lines -> {cache_path}")
    return records, profile


def load_cached_nbest(cache_path: Path, profile_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else {}
    log(f"[CACHE LOADED] {len(records)} lines <- {cache_path}")
    return records, profile


# ─────────────────────────────────────────────────────────────────────────────
# 1-Scalar Rescoring, Oracle, and Offline CTC-Confidence Early-Exit Analysis
# ─────────────────────────────────────────────────────────────────────────────

def _candidate_ctc_logp(c: dict[str, Any]) -> float:
    """Return exact sequence-level ctc_logp with INVALID_CTC_SCORE guard & legacy cache fallback."""
    if not bool(c.get("ctc_valid", True)):
        return INVALID_CTC_SCORE
    if "ctc_logp" in c and c["ctc_logp"] is not None:
        val = float(c["ctc_logp"])
        return val if math.isfinite(val) else INVALID_CTC_SCORE
    per_char = float(c.get("ctc_logp_per_char", INVALID_CTC_SCORE))
    if (not math.isfinite(per_char)) or per_char <= INVALID_CTC_SCORE * 0.5:
        return INVALID_CTC_SCORE
    return per_char * max(1, int(c.get("char_len", 1)))


def compute_scale_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute median att_score, ctc_logp, and ctc_logp_per_char across valid candidates."""
    att_vals: list[float] = []
    ctc_sum_vals: list[float] = []
    ctc_pc_vals: list[float] = []
    for rec in records:
        for c in rec.get("candidates", []):
            if not bool(c.get("ctc_valid", False)):
                continue
            att_vals.append(float(c["att_score"]))
            ctc_sum = _candidate_ctc_logp(c)
            ctc_sum_vals.append(ctc_sum)
            ctc_pc = float(c.get("ctc_logp_per_char", ctc_sum / max(1, int(c.get("char_len", 1)))))
            ctc_pc_vals.append(ctc_pc)
    if not att_vals:
        return {
            "valid_candidates": 0,
            "median_att_score": None,
            "median_ctc_logp": None,
            "median_ctc_logp_per_char": None,
        }
    return {
        "valid_candidates": len(att_vals),
        "median_att_score": round(float(np.median(att_vals)), 4),
        "median_ctc_logp": round(float(np.median(ctc_sum_vals)), 4),
        "median_ctc_logp_per_char": round(float(np.median(ctc_pc_vals)), 4),
    }


def rescore_predictions(records: list[dict[str, Any]], lam: float) -> list[str]:
    """Select best candidate per line under matched Sum-to-Sum: (1 - lam) * att_score + lam * ctc_logp."""
    w_att = 1.0 - float(lam)
    w_ctc = float(lam)
    preds: list[str] = []
    for rec in records:
        cands = rec["candidates"]
        if not cands:
            preds.append("")
            continue
        best = max(
            cands,
            key=lambda c: (w_att * float(c["att_score"]) + w_ctc * _candidate_ctc_logp(c), -int(c["rank"])),
        )
        preds.append(norm_text(best["text"]))
    return preds


def oracle_predictions(records: list[dict[str, Any]]) -> list[str]:
    """Diagnostic upper bound: best Strict CER candidate among the K generated beams."""
    preds: list[str] = []
    for rec in records:
        gt = rec["gt_normalized"]
        cands = rec["candidates"]
        if not cands:
            preds.append("")
            continue
        best = min(
            cands,
            key=lambda c: (_lev(norm_text(c["text"]), gt), int(c["rank"])),
        )
        preds.append(norm_text(best["text"]))
    return preds


def evaluate_predictions_on_records(records: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    refs = [r["gt_normalized"] for r in records]
    ctc_preds = [r["ctc_pred"] for r in records]
    books = [r["book_id"] for r in records]
    return compute_htr_metrics(preds, refs, ctc_preds=ctc_preds, books=books)


def compute_early_exit_curve(
    records: list[dict[str, Any]],
    fallback_preds: list[str],
    profile: dict[str, Any],
    taus: tuple[float, ...] = EARLY_EXIT_TAUS,
) -> list[dict[str, Any]]:
    """Offline CTC-confidence early-exit sweep: emit ctc_pred when ctc_conf >= tau, else fallback_pred."""
    n = max(1, len(records))
    t_enc = float(profile.get("ctc_only_ms_per_line", 1.0))
    t_full = float(profile.get("full_beams_ms_per_line", max(t_enc, 10.0)))
    refs = [r["gt_normalized"] for r in records]
    ctc_preds = [r["ctc_pred"] for r in records]
    books = [r["book_id"] for r in records]

    rows: list[dict[str, Any]] = []
    for tau in taus:
        n_skip = 0
        hyb_preds: list[str] = []
        for rec, fb_p in zip(records, fallback_preds):
            if float(rec["ctc_conf"]) >= tau:
                hyb_preds.append(rec["ctc_pred"])
                n_skip += 1
            else:
                hyb_preds.append(fb_p)
        skip_frac = n_skip / n
        eff_ms = skip_frac * t_enc + (1.0 - skip_frac) * t_full
        speedup_x = t_full / max(eff_ms, 1e-6)
        ov = compute_htr_metrics(hyb_preds, refs, ctc_preds=ctc_preds, books=books)["overall"]
        rows.append({
            "tau": round(float(tau), 3),
            "skip_count": n_skip,
            "skip_rate_pct": round(100.0 * skip_frac, 2),
            "est_speedup_x": round(speedup_x, 3),
            "resulting_cer_pct": ov["strict_corpus_cer_pct"],
            "resulting_ortho_cer_pct": ov["ortho_corpus_cer_pct"],
            "resulting_wer_pct": ov["true_corpus_wer_pct"],
            "catastrophic_count": ov["catastrophic_count"],
        })
    return rows


def _export_operating_point(
    out_subdir: Path,
    records: list[dict[str, Any]],
    preds: list[str],
    metrics: dict[str, Any],
    split: str,
    num_beams: int,
    ckpt_label: str,
    extra_summary: dict[str, Any],
) -> dict[str, Any]:
    ov = metrics["overall"]
    res_payload = {
        "line_uids": [r["line_uid"] for r in records],
        "books": [r["book_id"] for r in records],
        "refs": [r["gt_normalized"] for r in records],
        "preds": preds,
        "ctc_preds": [r["ctc_pred"] for r in records],
        "n_gen": ov["n"],
        "val_cer_pct": ov["strict_corpus_cer_pct"],
        "val_ortho_cer_pct": ov["ortho_corpus_cer_pct"],
        "val_wer_pct": ov["true_corpus_wer_pct"],
        "val_mean_wer_pct": ov["true_mean_wer_pct"],
        "val_ctc_cer_pct": ov["ctc_corpus_cer_pct"],
        "val_catastrophic_count": ov["catastrophic_count"],
        "per_book": metrics["per_book"],
    }
    summary = export_unified_predictions(
        res_payload,
        save_preds_dir=out_subdir,
        split=split,
        num_beams=num_beams,
        ckpt=ckpt_label,
    )
    summary.update(extra_summary)
    (out_subdir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Tiny Dummy Checkpoint Helper (for Local Offline CPU Verification)
# ─────────────────────────────────────────────────────────────────────────────

def _build_or_load_checkpoint(
    args: argparse.Namespace,
    device: Any,
    out_dir: Path,
) -> tuple[Any, Any, CTCCharVocab, dict[str, Any], str]:
    from model import TROCR_BOS_ID, TROCR_EOS_ID, TROCR_PAD_ID, UnifiedHTRModel
    from train_unified import build_tokenizer, load_unified_from_checkpoint_dir, save_unified_best

    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        model, tok, ctc_vocab, meta = load_unified_from_checkpoint_dir(
            ckpt_dir, device, tokenizer_override=args.tokenizer
        )
        return model, tok, ctc_vocab, meta, str(ckpt_dir)

    if not args.tiny_decoder_test:
        raise ValueError("Pass --checkpoint <path_to_best_dir> (or use --tiny-decoder-test for CPU smoke tests).")

    from transformers import TrOCRConfig

    tok = build_tokenizer(args.tokenizer, tiny_fallback=True)
    ctc_vocab = CTCCharVocab()
    dec_cfg = TrOCRConfig(
        vocab_size=max(len(tok), 512),
        d_model=64,
        decoder_layers=2,
        decoder_attention_heads=4,
        decoder_ffn_dim=128,
        cross_attention_hidden_size=768,
        max_position_embeddings=128,
        is_decoder=True,
        add_cross_attention=True,
        tie_word_embeddings=True,
        bos_token_id=TROCR_BOS_ID,
        pad_token_id=TROCR_PAD_ID,
        eos_token_id=TROCR_EOS_ID,
        decoder_start_token_id=TROCR_BOS_ID,
        use_cache=False,
    )
    dummy_cfg = {
        "image": {"height": 64, "min_width": 16, "max_width": 1280, "rtl_flip": True},
        "data": {"max_text_length": 64, "main_only": True, "exclude_corrupt_train": False, "p_blank": 0.0},
    }
    model = UnifiedHTRModel(
        decoder_config=dec_cfg,
        ctc_vocab_size=ctc_vocab.num_classes,
        use_multiscale=True,
        use_film=True,
        use_ctc=True,
        use_script_loss=False,
        pretrained_backbone=False,
    ).float().to(device).eval()
    tmp_ckpt = save_unified_best(out_dir, model, tok, ctc_vocab, dummy_cfg, subdir_name="_tmp_tiny_ckpt")
    model, tok, ctc_vocab, meta = load_unified_from_checkpoint_dir(tmp_ckpt, device, tokenizer_override=args.tokenizer)
    shutil.rmtree(tmp_ckpt, ignore_errors=True)
    return model, tok, ctc_vocab, meta, "tiny_dummy_checkpoint"


# ─────────────────────────────────────────────────────────────────────────────
# Main CLI Workflow
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Zero-Retrain Joint CTC-Attention N-Best Beam Rescoring + Efficiency Profiler."
    )
    ap.add_argument("--checkpoint", default=None, help="Path to saved UnifiedHTR checkpoint dir (e.g. best/)")
    ap.add_argument("--data-dir", default=None, help="Path to official AraMS-28k-HTR directory (optional with --reuse-cache)")
    ap.add_argument("--output-dir", required=True, help="Output folder for caches, CSVs, and eval_summary.json")
    ap.add_argument("--tokenizer", default=None, help="Optional override path to tokenizer.json")
    ap.add_argument("--num-beams", type=int, default=6, help="Number of beams K to generate and rescore (default 6)")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens (default checkpoint max_text_length=64)")
    ap.add_argument("--length-penalty", type=float, default=0.0, help="Beam length_penalty matching train_unified.py (default 0.0)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="amp_fp16", choices=["amp_fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=0, help="Optional per-split line limit for fast smoke testing")
    ap.add_argument("--reuse-cache", action="store_true", help="Reload nbest_{val,test}.jsonl without running the model")
    ap.add_argument("--profile-greedy", action="store_true", help="Also profile isolated CTC-only VRAM & greedy (beams=1) speed")
    ap.add_argument("--profile-max-lines", type=int, default=256, help="Max lines for optional --profile-greedy timing pass")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--tiny-decoder-test", action="store_true", help="Local CPU smoke mode with tiny 2-layer TrOCR decoder")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_cache = out_dir / "nbest_val.jsonl"
    test_cache = out_dir / "nbest_test.jsonl"
    val_prof_path = out_dir / "profile_val.json"
    test_prof_path = out_dir / "profile_test.json"

    ckpt_label = str(args.checkpoint or "cached_or_tiny")
    eff_num_beams = int(args.num_beams)
    eff_length_penalty = float(args.length_penalty)
    if args.reuse_cache and val_cache.is_file() and test_cache.is_file():
        val_recs, val_prof = load_cached_nbest(val_cache, val_prof_path)
        test_recs, test_prof = load_cached_nbest(test_cache, test_prof_path)
        if "num_beams" in test_prof:
            eff_num_beams = int(test_prof["num_beams"])
        if "length_penalty" in test_prof:
            eff_length_penalty = float(test_prof["length_penalty"])
        prev_rep = out_dir / "rescore_report.json"
        if args.checkpoint is None and prev_rep.is_file():
            try:
                ckpt_label = str(json.loads(prev_rep.read_text(encoding="utf-8")).get("checkpoint", ckpt_label))
            except Exception:
                pass
    else:
        if not args.data_dir:
            raise ValueError("--data-dir is required unless --reuse-cache finds both nbest_val.jsonl and nbest_test.jsonl.")
        from train_unified import pick_device

        device = pick_device(allow_cpu=args.allow_cpu)
        use_amp = (args.precision == "amp_fp16") and (device.type == "cuda")
        model, tok, ctc_vocab, meta, ckpt_label = _build_or_load_checkpoint(args, device, out_dir)
        max_new = int(args.max_new_tokens or meta.get("data", {}).get("max_text_length", 64))

        val_ds = _make_split_dataset(args.data_dir, "val", tok, ctc_vocab, meta, limit=args.limit)
        test_ds = _make_split_dataset(args.data_dir, "test", tok, ctc_vocab, meta, limit=args.limit)
        log(f"[DATA] val={len(val_ds)} | test={len(test_ds)} | num_beams={args.num_beams} | length_penalty={args.length_penalty} | max_new_tokens={max_new}")

        if args.reuse_cache and val_cache.is_file():
            val_recs, val_prof = load_cached_nbest(val_cache, val_prof_path)
        else:
            val_recs, val_prof = extract_nbest_split(
                model, tok, ctc_vocab, val_ds, device, use_amp,
                num_beams=args.num_beams, max_new_tokens=max_new, length_penalty=args.length_penalty,
                batch_size=args.batch_size, num_workers=args.num_workers,
                split_name="val", cache_path=val_cache, profile_path=val_prof_path,
                profile_greedy=False,
            )

        if args.reuse_cache and test_cache.is_file():
            test_recs, test_prof = load_cached_nbest(test_cache, test_prof_path)
        else:
            test_recs, test_prof = extract_nbest_split(
                model, tok, ctc_vocab, test_ds, device, use_amp,
                num_beams=args.num_beams, max_new_tokens=max_new, length_penalty=args.length_penalty,
                batch_size=args.batch_size, num_workers=args.num_workers,
                split_name="test", cache_path=test_cache, profile_path=test_prof_path,
                profile_greedy=bool(args.profile_greedy), profile_max_lines=int(args.profile_max_lines),
            )

    # ── 1. Scale Check + 1D Validation Sensitivity Sweep (Single Scalar Knob `lambda`) ──
    val_scale = compute_scale_check(val_recs)
    log(
        f"\n[SCALE CHECK on val] valid_cands={val_scale['valid_candidates']} "
        f"| median att_score={val_scale['median_att_score']} "
        f"| median ctc_logp={val_scale['median_ctc_logp']} "
        f"| median ctc_logp_per_char={val_scale['median_ctc_logp_per_char']}"
    )
    log("=== 1D VALIDATION SENSITIVITY TABLE (Strict 1-Knob Sum-to-Sum Rescoring) ===")
    log(f"{'lambda':>8} | {'Strict CER':>10} | {'Ortho CER':>10} | {'Corpus WER':>10} | {'Cat (>50%)':>10}")
    log("-" * 60)
    val_sweep: list[dict[str, Any]] = []
    best_lam = LAMBDA_GRID[0]
    best_val_cer = float("inf")
    for lam in LAMBDA_GRID:
        vp = rescore_predictions(val_recs, lam)
        vm = evaluate_predictions_on_records(val_recs, vp)["overall"]
        row = {
            "lambda": lam,
            "strict_corpus_cer_pct": vm["strict_corpus_cer_pct"],
            "ortho_corpus_cer_pct": vm["ortho_corpus_cer_pct"],
            "true_corpus_wer_pct": vm["true_corpus_wer_pct"],
            "catastrophic_count": vm["catastrophic_count"],
        }
        val_sweep.append(row)
        log(
            f"{lam:8.2f} | {vm['strict_corpus_cer_pct']:9.2f}% | {vm['ortho_corpus_cer_pct']:9.2f}% "
            f"| {vm['true_corpus_wer_pct']:9.2f}% | {vm['catastrophic_count']:10d}"
        )
        if vm["strict_corpus_cer_pct"] < best_val_cer - 1e-9:
            best_val_cer = vm["strict_corpus_cer_pct"]
            best_lam = lam
    log(f"[VAL SELECTED] lambda* = {best_lam:.2f} (Strict CER = {best_val_cer:.2f}%)")

    # ── 2. Official Test Evaluation Across 4 Operating Points ──
    preds_att = rescore_predictions(test_recs, 0.0)
    preds_zero = rescore_predictions(test_recs, ZERO_TUNE_LAMBDA)
    preds_tuned = rescore_predictions(test_recs, best_lam)
    preds_oracle = oracle_predictions(test_recs)

    m_att = evaluate_predictions_on_records(test_recs, preds_att)
    m_zero = evaluate_predictions_on_records(test_recs, preds_zero)
    m_tuned = evaluate_predictions_on_records(test_recs, preds_tuned)
    m_oracle = evaluate_predictions_on_records(test_recs, preds_oracle)

    test_comparison = [
        {"system": f"Attention-only (top-1 of {eff_num_beams} beams, lambda=0.00)", "lambda": 0.0, **m_att["overall"]},
        {"system": f"Joint CTC-Attention — Zero-Tuning (lambda={ZERO_TUNE_LAMBDA:.2f})", "lambda": ZERO_TUNE_LAMBDA, **m_zero["overall"]},
        {"system": f"Joint CTC-Attention — Val-Tuned (lambda*={best_lam:.2f})", "lambda": best_lam, **m_tuned["overall"]},
        {"system": f"N-Best Oracle Ceiling (diagnostic, K={eff_num_beams})", "lambda": None, **m_oracle["overall"]},
    ]

    log("\n=== OFFICIAL TEST COMPARISON (N=%d) ===" % len(test_recs))
    log(f"{'System':<56} | {'CER':>7} | {'Ortho':>7} | {'WER':>7} | {'Cat':>5}")
    log("-" * 92)
    for row in test_comparison:
        log(
            f"{row['system']:<56} | {row['strict_corpus_cer_pct']:6.2f}% | {row['ortho_corpus_cer_pct']:6.2f}% "
            f"| {row['true_corpus_wer_pct']:6.2f}% | {row['catastrophic_count']:5d}"
        )

    for label, m_obj in ((f"Zero-Tuning (lam={ZERO_TUNE_LAMBDA:.2f})", m_zero), (f"Val-Tuned (lam*={best_lam:.2f})", m_tuned)):
        log(f"\n  Per-Book Breakdown — {label}:")
        for bk, bv in m_obj["per_book"].items():
            log(
                f"    {bk} ({bv['script']:10s}) n={bv['n']:4d} | CER={bv['strict_corpus_cer_pct']:6.2f}% "
                f"| Ortho={bv['ortho_corpus_cer_pct']:6.2f}% | WER={bv['true_corpus_wer_pct']:6.2f}% "
                f"| CTC={bv['ctc_corpus_cer_pct']:6.2f}% | Cat={bv['catastrophic_count']}"
            )

    # ── 3. Offline CTC-Confidence Early-Exit Curves (Val & Test) ──
    val_tuned_preds = rescore_predictions(val_recs, best_lam)
    ee_val = compute_early_exit_curve(val_recs, val_tuned_preds, val_prof)
    ee_test = compute_early_exit_curve(test_recs, preds_tuned, test_prof)

    log("\n=== INFERENCE EFFICIENCY & OFFLINE EARLY-EXIT SUMMARY (TEST) ===")
    log(f"  Profile: {json.dumps(test_prof, ensure_ascii=False)}")
    log(f"{'tau':>6} | {'Skip %':>8} | {'Speedup':>8} | {'Test CER':>9} | {'Test WER':>9} | {'Cat':>5}")
    log("-" * 58)
    for row in ee_test:
        log(
            f"{row['tau']:6.2f} | {row['skip_rate_pct']:7.2f}% | {row['est_speedup_x']:7.2f}x "
            f"| {row['resulting_cer_pct']:8.2f}% | {row['resulting_wer_pct']:8.2f}% | {row['catastrophic_count']:5d}"
        )

    # ── 4. Standard Per-Book CSVs & Enriched eval_summary.json Exports ──
    shared_extra = {
        "scoring_mode": SCORING_MODE,
        "val_scale_check": val_scale,
        "val_sensitivity_sweep": val_sweep,
        "val_selected_lambda": best_lam,
        "zero_tune_lambda": ZERO_TUNE_LAMBDA,
        "test_comparison": test_comparison,
        "efficiency_profile": {"val": val_prof, "test": test_prof},
        "early_exit_curve": {"val": ee_val, "test": ee_test},
    }
    _export_operating_point(
        out_dir / "zero_tune_lam030",
        test_recs,
        preds_zero,
        m_zero,
        split="test",
        num_beams=eff_num_beams,
        ckpt_label=ckpt_label,
        extra_summary={"rescore_lambda": ZERO_TUNE_LAMBDA, "operating_point": "zero_tuning_default", **shared_extra},
    )
    _export_operating_point(
        out_dir / "val_tuned",
        test_recs,
        preds_tuned,
        m_tuned,
        split="test",
        num_beams=eff_num_beams,
        ckpt_label=ckpt_label,
        extra_summary={"rescore_lambda": best_lam, "operating_point": "single_scalar_val_selected", **shared_extra},
    )

    report_path = out_dir / "rescore_report.json"
    report_path.write_text(
        json.dumps(
            {
                "checkpoint": ckpt_label,
                "scoring_mode": SCORING_MODE,
                "num_beams": eff_num_beams,
                "length_penalty": eff_length_penalty,
                "val_lines": len(val_recs),
                "test_lines": len(test_recs),
                **shared_extra,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log(f"\n[DONE] Saved full report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
