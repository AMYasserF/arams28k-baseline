#!/usr/bin/env python3
"""Reviewer-Proof Sum-to-Sum Joint CTC-Attention N-Best Rescoring & Efficiency Profiler for Unified V3.

Strictly isolated experiment script — reuses the exact verified Sum-to-Sum math, 13-lambda
1D validation sweep, validity guards (-1e4), and efficiency profiling from
`scripts/models/unified_htr/eval_ctc_rescore.py` without modifying any existing file.

Formula (1 scalar knob `lambda`, matched Sum-to-Sum sequence log-likelihoods):
    Score(y) = (1 - lambda) * att_score(y) + lambda * log P_ctc(y | x)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

V3_DIR = Path(__file__).resolve().parent
V1_DIR = V3_DIR.parent / "unified_htr"
for _p in (str(V3_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ctc_vocab import CTCCharVocab  # noqa: E402
from dataset_v3 import UnifiedHTRV3Dataset  # noqa: E402
from eval_ctc_rescore import (  # noqa: E402
    EARLY_EXIT_TAUS,
    INVALID_CTC_SCORE,
    LAMBDA_GRID,
    SCORING_MODE,
    ZERO_TUNE_LAMBDA,
    _export_operating_point,
    compute_early_exit_curve,
    compute_scale_check,
    evaluate_predictions_on_records,
    extract_nbest_split,
    load_cached_nbest,
    log,
    oracle_predictions,
    rescore_predictions,
)
from model_v3 import (  # noqa: E402
    TROCR_BOS_ID,
    TROCR_EOS_ID,
    TROCR_PAD_ID,
    UnifiedHTRV3Model,
)
from train_unified import build_tokenizer, pick_device  # noqa: E402
from train_v3 import load_unified_v3_from_checkpoint_dir, save_unified_v3_best  # noqa: E402


def _make_v3_split_dataset(
    data_dir: str | Path,
    split: str,
    tok: Any,
    ctc_vocab: CTCCharVocab,
    meta: dict[str, Any],
    limit: int = 0,
) -> UnifiedHTRV3Dataset:
    icfg = meta.get("image", {})
    dcfg = meta.get("data", {})
    return UnifiedHTRV3Dataset(
        data_dir=data_dir,
        split=split,
        tokenizer=tok,
        ctc_vocab=ctc_vocab,
        height=int(icfg.get("height", 96)),
        min_width=int(icfg.get("min_width", 16)),
        max_width=int(icfg.get("max_width", 1600)),
        rtl_flip=bool(icfg.get("rtl_flip", True)),
        max_text_length=int(dcfg.get("max_text_length", 64)),
        main_only=bool(dcfg.get("main_only", True)),
        exclude_corrupt_train=False,
        p_blank=0.0,
        augment=False,
        limit=limit,
    )


def _build_or_load_v3_checkpoint(
    args: argparse.Namespace,
    device: Any,
    out_dir: Path,
) -> tuple[UnifiedHTRV3Model, Any, CTCCharVocab, dict[str, Any], str]:
    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        model, tok, ctc_vocab, meta = load_unified_v3_from_checkpoint_dir(
            ckpt_dir, device, tokenizer_override=args.tokenizer
        )
        return model, tok, ctc_vocab, meta, str(ckpt_dir)

    if not args.tiny_decoder_test:
        raise ValueError("Pass --checkpoint <path_to_v3_best_dir> (or use --tiny-decoder-test for CPU smoke tests).")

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
        "image": {"height": 96, "min_width": 16, "max_width": 1600, "rtl_flip": True},
        "data": {"max_text_length": 64, "main_only": True, "exclude_corrupt_train": False, "p_blank": 0.0},
    }
    model = UnifiedHTRV3Model(
        decoder_config=dec_cfg,
        ctc_vocab_size=ctc_vocab.num_classes,
        vertical_zones=3,
        use_multiscale=True,
        use_film=True,
        use_ctc=True,
        use_script_loss=False,
        stochastic_depth_prob=0.10,
        pretrained_backbone=False,
    )
    tmp_ckpt = save_unified_v3_best(out_dir, model, tok, ctc_vocab, dummy_cfg, subdir_name="_tmp_tiny_v3_ckpt")
    model, tok, ctc_vocab, meta = load_unified_v3_from_checkpoint_dir(tmp_ckpt, device)
    return model, tok, ctc_vocab, meta, str(tmp_ckpt)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Zero-retrain Sum-to-Sum Joint CTC-Attention N-Best Beam Rescoring for Unified V3."
    )
    ap.add_argument("--checkpoint", default=None, help="Path to trained Unified V3 checkpoint dir (e.g. best/)")
    ap.add_argument("--data-dir", default=None, help="Path to AraMS-28k-HTR directory (optional with --reuse-cache)")
    ap.add_argument("--output-dir", required=True, help="Output folder for caches, report JSON, and CSV exports")
    ap.add_argument("--tokenizer", default=None, help="Optional override path to tokenizer.json")
    ap.add_argument("--num-beams", type=int, default=6)
    ap.add_argument("--length-penalty", type=float, default=0.0)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--precision", default="amp_fp16", choices=["amp_fp16", "fp32"])
    ap.add_argument("--reuse-cache", action="store_true", help="Reuse cached nbest_val.jsonl & nbest_test.jsonl")
    ap.add_argument("--profile-greedy", action="store_true", help="Measure isolated CTC-only & beams=1 speed/VRAM")
    ap.add_argument("--profile-max-lines", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--tiny-decoder-test", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_cache = out_dir / "nbest_val.jsonl"
    test_cache = out_dir / "nbest_test.jsonl"
    val_prof_p = out_dir / "profile_val.json"
    test_prof_p = out_dir / "profile_test.json"

    need_extract_val = not (args.reuse_cache and val_cache.is_file())
    need_extract_test = not (args.reuse_cache and test_cache.is_file())
    if (need_extract_val or need_extract_test) and not args.data_dir:
        raise ValueError("--data-dir is required unless --reuse-cache finds both nbest_val.jsonl and nbest_test.jsonl.")

    ckpt_label = str(args.checkpoint or "cached_v3")
    tmp_ckpt_dir: Path | None = None

    if need_extract_val or need_extract_test:
        device = pick_device(allow_cpu=args.allow_cpu)
        use_amp = (args.precision == "amp_fp16") and (device.type == "cuda")
        model, tok, ctc_vocab, meta, ckpt_label = _build_or_load_v3_checkpoint(args, device, out_dir)
        if args.tiny_decoder_test and not args.checkpoint:
            tmp_ckpt_dir = Path(ckpt_label)
        max_new = int(args.max_new_tokens or meta.get("data", {}).get("max_text_length", 64))

        if need_extract_val:
            val_ds = _make_v3_split_dataset(args.data_dir, "val", tok, ctc_vocab, meta, limit=args.limit)
            val_records, val_profile = extract_nbest_split(
                model=model,
                tok=tok,
                ctc_vocab=ctc_vocab,
                ds=val_ds,
                device=device,
                use_amp=use_amp,
                num_beams=args.num_beams,
                max_new_tokens=max_new,
                length_penalty=args.length_penalty,
                batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                split_name="val",
                cache_path=val_cache,
                profile_path=val_prof_p,
                profile_greedy=False,
                profile_max_lines=args.profile_max_lines,
            )
        else:
            val_records, val_profile = load_cached_nbest(val_cache, val_prof_p)

        if need_extract_test:
            test_ds = _make_v3_split_dataset(args.data_dir, "test", tok, ctc_vocab, meta, limit=args.limit)
            test_records, test_profile = extract_nbest_split(
                model=model,
                tok=tok,
                ctc_vocab=ctc_vocab,
                ds=test_ds,
                device=device,
                use_amp=use_amp,
                num_beams=args.num_beams,
                max_new_tokens=max_new,
                length_penalty=args.length_penalty,
                batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                split_name="test",
                cache_path=test_cache,
                profile_path=test_prof_p,
                profile_greedy=args.profile_greedy,
                profile_max_lines=args.profile_max_lines,
            )
        else:
            test_records, test_profile = load_cached_nbest(test_cache, test_prof_p)

        if tmp_ckpt_dir is not None and tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)
    else:
        val_records, val_profile = load_cached_nbest(val_cache, val_prof_p)
        test_records, test_profile = load_cached_nbest(test_cache, test_prof_p)
        prev_rep = out_dir / "rescore_report.json"
        if args.checkpoint is None and prev_rep.is_file():
            try:
                ckpt_label = str(json.loads(prev_rep.read_text(encoding="utf-8")).get("checkpoint", ckpt_label))
            except Exception:
                pass

    eff_num_beams = int(test_profile.get("num_beams", args.num_beams))
    eff_length_penalty = float(test_profile.get("length_penalty", args.length_penalty))

    val_scale = compute_scale_check(val_records)
    log(
        f"\n[V3 SCALE CHECK on val] valid_cands={val_scale['valid_candidates']} "
        f"| median att_score={val_scale['median_att_score']} "
        f"| median ctc_logp={val_scale['median_ctc_logp']} "
        f"| median ctc_logp_per_char={val_scale['median_ctc_logp_per_char']}"
    )

    log("\n========================================================================")
    log(f"1D Validation Sensitivity Sweep — V3 Sum-to-Sum (val N={len(val_records)}, K={eff_num_beams})")
    log("========================================================================")
    val_sweep: list[dict[str, Any]] = []
    best_lam = 0.0
    best_val_cer = float("inf")
    for lam in LAMBDA_GRID:
        vp = rescore_predictions(val_records, lam)
        vm = evaluate_predictions_on_records(val_records, vp)
        ov = vm["overall"]
        val_sweep.append({
            "lambda": lam,
            "strict_corpus_cer_pct": ov["strict_corpus_cer_pct"],
            "ortho_corpus_cer_pct": ov["ortho_corpus_cer_pct"],
            "true_corpus_wer_pct": ov["true_corpus_wer_pct"],
            "catastrophic_count": ov["catastrophic_count"],
        })
        log(
            f"  lambda={lam:4.2f} | Val CER={ov['strict_corpus_cer_pct']:6.2f}% "
            f"| Ortho={ov['ortho_corpus_cer_pct']:6.2f}% | WER={ov['true_corpus_wer_pct']:6.2f}% "
            f"| Cat={ov['catastrophic_count']:3d}"
        )
        if ov["strict_corpus_cer_pct"] < best_val_cer:
            best_val_cer = ov["strict_corpus_cer_pct"]
            best_lam = lam
    log(f"[VAL SELECTED] lambda* = {best_lam:.2f} (Val Strict CER = {best_val_cer:.2f}%)")

    preds_att = rescore_predictions(test_records, 0.0)
    preds_lam030 = rescore_predictions(test_records, ZERO_TUNE_LAMBDA)
    preds_lamstar = rescore_predictions(test_records, best_lam)
    preds_oracle = oracle_predictions(test_records)

    m_att = evaluate_predictions_on_records(test_records, preds_att)
    m_lam030 = evaluate_predictions_on_records(test_records, preds_lam030)
    m_lamstar = evaluate_predictions_on_records(test_records, preds_lamstar)
    m_oracle = evaluate_predictions_on_records(test_records, preds_oracle)

    log("\n========================================================================")
    log(f"Unified V3 Official Test Comparison (N={len(test_records)}, K={eff_num_beams}, sum_to_sum)")
    log("========================================================================")
    for label, met in (
        ("V3 Attention-only (top-1 of K beams, lambda=0.00)", m_att),
        (f"V3 Joint CTC-Attention — Zero-Tuning (lambda={ZERO_TUNE_LAMBDA:.2f})", m_lam030),
        (f"V3 Joint CTC-Attention — Val-Tuned (lambda*={best_lam:.2f})", m_lamstar),
        (f"V3 N-Best Oracle Ceiling (diagnostic, K={eff_num_beams})", m_oracle),
    ):
        ov = met["overall"]
        log(
            f"  {label:56s} | CER={ov['strict_corpus_cer_pct']:6.2f}% "
            f"| Ortho={ov['ortho_corpus_cer_pct']:6.2f}% | WER={ov['true_corpus_wer_pct']:6.2f}% "
            f"| Cat={ov['catastrophic_count']:3d}"
        )

    for tag, met in ((f"Zero-Tuning (lambda={ZERO_TUNE_LAMBDA:.2f})", m_lam030), (f"Val-Tuned (lambda*={best_lam:.2f})", m_lamstar)):
        log(f"\n  Per-Book Test Breakdown — {tag}:")
        for bk, bv in met["per_book"].items():
            log(
                f"    {bk} ({bv['script']:10s}) n={bv['n']:4d} | CER={bv['strict_corpus_cer_pct']:6.2f}% "
                f"| Ortho={bv['ortho_corpus_cer_pct']:6.2f}% | WER={bv['true_corpus_wer_pct']:6.2f}% "
                f"| CTC={bv['ctc_corpus_cer_pct']:6.2f}% | Cat={bv['catastrophic_count']:3d}"
            )

    final_cer = m_lamstar["overall"]["strict_corpus_cer_pct"]
    log("\n========================================================================")
    log(
        f"[GATE CHECK] Unified V3 Final Test CER = {final_cer:.2f}% "
        f"(vs V2b 19.48% [{final_cer - 19.48:+.2f} pp] | vs 19.40% gate: "
        f"{'PASSED (< 19.40%)' if final_cer < 19.40 else 'DID NOT BEAT 19.40%'})"
    )
    log("========================================================================")

    ee_lam030 = compute_early_exit_curve(test_records, preds_lam030, test_profile)
    ee_lamstar = compute_early_exit_curve(test_records, preds_lamstar, test_profile)

    _export_operating_point(
        out_subdir=out_dir / "zero_tune_lam030",
        records=test_records,
        preds=preds_lam030,
        metrics=m_lam030,
        split="test",
        num_beams=eff_num_beams,
        ckpt_label=ckpt_label,
        extra_summary={
            "architecture": "unified_v3_convnext_tiny",
            "operating_point": "zero_tuning_default",
            "scoring_mode": SCORING_MODE,
            "lambda": ZERO_TUNE_LAMBDA,
            "length_penalty": eff_length_penalty,
            "val_scale_check": val_scale,
            "efficiency_profile": test_profile,
            "early_exit_curve": ee_lam030,
        },
    )
    _export_operating_point(
        out_subdir=out_dir / "val_tuned",
        records=test_records,
        preds=preds_lamstar,
        metrics=m_lamstar,
        split="test",
        num_beams=eff_num_beams,
        ckpt_label=ckpt_label,
        extra_summary={
            "architecture": "unified_v3_convnext_tiny",
            "operating_point": "val_selected_1d",
            "scoring_mode": SCORING_MODE,
            "lambda": best_lam,
            "val_best_strict_cer_pct": best_val_cer,
            "length_penalty": eff_length_penalty,
            "val_scale_check": val_scale,
            "efficiency_profile": test_profile,
            "early_exit_curve": ee_lamstar,
        },
    )

    report = {
        "architecture": "unified_v3_convnext_tiny",
        "checkpoint": ckpt_label,
        "scoring_mode": SCORING_MODE,
        "formula": "Score(y) = (1 - lambda) * att_score(y) + lambda * log P_ctc(y | x)",
        "invalid_ctc_penalty": INVALID_CTC_SCORE,
        "num_beams": eff_num_beams,
        "length_penalty": eff_length_penalty,
        "val_scale_check": val_scale,
        "val_sensitivity_1d": val_sweep,
        "val_selected_lambda": best_lam,
        "val_selected_strict_cer_pct": best_val_cer,
        "test_comparison": {
            "attention_only_lam0": m_att,
            "zero_tune_lam030": m_lam030,
            "val_tuned_lam_star": m_lamstar,
            "nbest_oracle": m_oracle,
        },
        "efficiency_profile_val": val_profile,
        "efficiency_profile_test": test_profile,
        "early_exit_test_lam030": ee_lam030,
        "early_exit_test_lam_star": ee_lamstar,
    }
    (out_dir / "rescore_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\n[DONE V3] Saved rescore_report.json, zero_tune_lam030/, and val_tuned/ -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
