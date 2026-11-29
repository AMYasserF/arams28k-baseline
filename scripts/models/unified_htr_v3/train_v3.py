#!/usr/bin/env python3
"""Resumable two-stage AraMS-28k trainer & evaluator for Unified V3 (ConvNeXt-Tiny H=96 + 3-Zone).

Strictly isolated experiment script — leaves scripts/models/unified_htr/ and all official
AraMS-28k splits (train=19,739, val=1,486, test=6,744) 100% untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
try:
    from transformers import PreTrainedTokenizerFast, TrOCRConfig
except ImportError:  # pragma: no cover
    PreTrainedTokenizerFast = Any  # type: ignore[misc,assignment]
    TrOCRConfig = None  # type: ignore[misc,assignment]
import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

V3_DIR = Path(__file__).resolve().parent
REPO_ROOT = V3_DIR.parents[2]
V1_DIR = V3_DIR.parent / "unified_htr"
for _p in (str(V3_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ctc_vocab import CTCCharVocab  # noqa: E402
from dataset_v3 import UnifiedHTRV3Dataset, unified_collate_fn  # noqa: E402
from model_v3 import (  # noqa: E402
    TROCR_BOS_ID,
    TROCR_EOS_ID,
    TROCR_PAD_ID,
    UnifiedHTRV3Model,
    load_pretrained_encoder_weights_v3,
    load_trocr_decoder,
)
from train_unified import (  # noqa: E402
    CKPT_META,
    CKPT_NAME,
    History,
    STOP,
    _autocast,
    _disk_free_gb,
    _move_batch,
    build_stage_optimizer_and_scheduler,
    build_tokenizer,
    compute_htr_metrics,
    discover_task_resume_ckpt,
    epoch_batches,
    export_unified_predictions,
    install_signal_handlers,
    log,
    pick_device,
    plot_unified_training_curves,
    set_seed,
)


def build_v3_model_from_cfg(
    cfg: dict[str, Any],
    ctc_vocab: CTCCharVocab,
    tok: PreTrainedTokenizerFast,
    device: torch.device,
    init_path: str = "hatformer-muharaf",
    tiny_decoder_test: bool = False,
    encoder_init_path: str | None = None,
    apply_encoder_init: bool = True,
    skip_backbone_download: bool = False,
) -> UnifiedHTRV3Model:
    mcfg = cfg["model"]
    use_enc_transfer = bool(apply_encoder_init and encoder_init_path)
    pretrained_bb = (
        False
        if (tiny_decoder_test or use_enc_transfer or skip_backbone_download)
        else bool(mcfg.get("pretrained_backbone", True))
    )
    common_kw = dict(
        ctc_vocab_size=ctc_vocab.num_classes,
        vertical_zones=int(mcfg.get("vertical_zones", 3)),
        use_multiscale=bool(mcfg.get("use_multiscale", True)),
        use_film=bool(mcfg.get("use_film", True)),
        use_ctc=bool(mcfg.get("use_ctc", True)),
        use_script_loss=bool(mcfg.get("use_script_loss", False)),
        stochastic_depth_prob=float(mcfg.get("stochastic_depth_prob", 0.20)),
        film_dropout=float(mcfg.get("film_dropout", 0.35)),
        spec_aug_prob=float(mcfg.get("spec_aug_prob", 0.50)),
        spec_aug_num_masks=int(mcfg.get("spec_aug_num_masks", 2)),
        spec_aug_max_ratio=float(mcfg.get("spec_aug_max_ratio", 0.08)),
        enc_feat_dropout=float(mcfg.get("enc_feat_dropout", 0.15)),
        label_smoothing=float(mcfg.get("label_smoothing", 0.10)),
        context_dropout=float(mcfg.get("context_dropout", 0.15)),
        lambda_ctc=float(mcfg.get("lambda_ctc", 0.30)),
        alpha_script=float(mcfg.get("alpha_script", 0.0)),
        pretrained_backbone=pretrained_bb,
    )
    if tiny_decoder_test:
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
        model = UnifiedHTRV3Model(decoder_config=dec_cfg, **common_kw)
    else:
        decoder = load_trocr_decoder(init_path, torch_dtype=torch.float32)
        model = UnifiedHTRV3Model(decoder=decoder, **common_kw)

    if use_enc_transfer and encoder_init_path is not None:
        n_loaded, resolved_wf = load_pretrained_encoder_weights_v3(model, encoder_init_path)
        log(f"[ENCODER V3 INIT] Loaded {n_loaded} V3 ConvNeXt-Tiny encoder tensors from {resolved_wf}")

    model = model.float().to(device)
    bad = {str(p.dtype) for p in model.parameters() if p.dtype != torch.float32}
    assert not bad, f"Model contains non-fp32 master params: {bad}"
    n_tot = sum(p.numel() for p in model.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    log(
        f"[MODEL V3] UnifiedHTRV3Model (ConvNeXt-Tiny + 3-Zone) | total={n_tot/1e6:.2f}M "
        f"(encoder={(n_tot-n_dec)/1e6:.2f}M, decoder={n_dec/1e6:.2f}M) "
        f"| zones={common_kw['vertical_zones']} drop_path={common_kw['stochastic_depth_prob']:.2f} "
        f"| ms={common_kw['use_multiscale']} film={common_kw['use_film']}(drop={common_kw['film_dropout']:.2f}) "
        f"ctc={common_kw['use_ctc']} | spec={common_kw['spec_aug_prob']:.2f} "
        f"enc_drop={common_kw['enc_feat_dropout']:.2f} ctx_drop={common_kw['context_dropout']:.2f} "
        f"ls={common_kw['label_smoothing']:.2f} | tiny={tiny_decoder_test}"
    )
    return model


def save_unified_v3_best(
    out_dir: str | Path,
    model: UnifiedHTRV3Model,
    tok: PreTrainedTokenizerFast,
    ctc_vocab: CTCCharVocab,
    cfg: dict[str, Any],
    subdir_name: str = "best",
) -> Path:
    dest = Path(out_dir) / subdir_name
    tmp = Path(out_dir) / f"{subdir_name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), tmp / "unified_v3_model.pt")
    ctc_vocab.to_json(tmp / "ctc_vocab.json")
    tok.save_pretrained(str(tmp))
    model_meta = {
        "architecture": "unified_v3_convnext_tiny",
        "model_args": {
            "ctc_vocab_size": model.ctc_vocab_size,
            "num_scripts": model.num_scripts,
            "vertical_zones": model.vertical_zones,
            "use_multiscale": model.use_multiscale,
            "use_film": model.use_film,
            "use_ctc": model.use_ctc,
            "use_script_loss": model.use_script_loss,
            "stochastic_depth_prob": model.stochastic_depth_prob,
            "film_dropout": model.film_dropout,
            "spec_aug_prob": model.spec_aug_prob,
            "spec_aug_num_masks": model.spec_aug_num_masks,
            "spec_aug_max_ratio": model.spec_aug_max_ratio,
            "enc_feat_dropout": model.enc_feat_dropout,
            "label_smoothing": model.label_smoothing,
            "context_dropout": model.context_dropout,
            "lambda_ctc": model.lambda_ctc,
            "alpha_script": model.alpha_script,
        },
        "image": cfg["image"],
        "data": cfg["data"],
        "decoder_config": model.decoder.config.to_dict(),
    }
    (tmp / "model_config.json").write_text(json.dumps(model_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    return dest


def load_unified_v3_from_checkpoint_dir(
    ckpt_dir: str | Path,
    device: torch.device,
    tokenizer_override: str | None = None,
) -> tuple[UnifiedHTRV3Model, PreTrainedTokenizerFast, CTCCharVocab, dict[str, Any]]:
    cdir = Path(ckpt_dir)
    meta = json.loads((cdir / "model_config.json").read_text(encoding="utf-8"))
    ctc_vocab = CTCCharVocab.from_json(cdir / "ctc_vocab.json")

    tok_cand = Path(tokenizer_override) if tokenizer_override else (cdir / "tokenizer.json")
    if tok_cand.is_file():
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_cand))
        tok.add_special_tokens({
            "pad_token": "<pad>", "eos_token": "</s>", "cls_token": "<s>", "bos_token": "<s>"
        })
    else:
        tok = PreTrainedTokenizerFast.from_pretrained(str(cdir))

    dec_dict = dict(meta["decoder_config"])
    dec_dict.update({
        "is_decoder": True,
        "add_cross_attention": True,
        "bos_token_id": TROCR_BOS_ID,
        "pad_token_id": TROCR_PAD_ID,
        "eos_token_id": TROCR_EOS_ID,
        "decoder_start_token_id": TROCR_BOS_ID,
    })
    dec_cfg = TrOCRConfig(**dec_dict)
    margs = dict(meta["model_args"])
    model = UnifiedHTRV3Model(decoder_config=dec_cfg, pretrained_backbone=False, **margs)

    wf = cdir / "unified_v3_model.pt"
    if not wf.is_file():
        wf = cdir / "unified_model.pt"
    sd = torch.load(wf, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model = model.float().to(device).eval()
    return model, tok, ctc_vocab, meta


def save_training_state_v3(
    out_dir: str | Path,
    model: UnifiedHTRV3Model,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    scaler: Any,
    st: dict[str, Any],
    history: History,
    cfg: dict[str, Any],
    reason: str,
) -> bool:
    out_p = Path(out_dir)
    ckpt_path = out_p / CKPT_NAME
    payload = {
        "architecture": "unified_v3_convnext_tiny",
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": sched.state_dict(),
        "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
        "step": int(st["step"]),
        "stage": int(st["stage"]),
        "epoch": int(st["epoch"]),
        "batch_in_epoch": int(st["batch_in_epoch"]),
        "best_val_cer": float(st["best_val_cer"]),
        "history": history.records,
        "config": cfg,
        "rng_states": {
            "py": random.getstate(),
            "np": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "format": 2,
    }
    tmp = ckpt_path.with_suffix(".pt.tmp")
    t0 = time.time()
    try:
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)
        (out_p / CKPT_META).write_text(
            json.dumps({
                "task": "unified_htr_v3",
                "step": st["step"],
                "stage": st["stage"],
                "best_val_cer": st["best_val_cer"],
                "reason": reason,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }),
            encoding="utf-8",
        )
    except OSError as exc:
        if tmp.exists():
            tmp.unlink()
        log(f"  [WARN] checkpoint save failed ({exc}); continuing.")
        return False
    log(f"  [CKPT V3] step {st['step']} (Stage {st['stage']}) saved ({reason}) in {time.time() - t0:.1f}s -> {ckpt_path}")
    return True


def load_training_state_v3(
    ckpt_path: str | Path,
    model: UnifiedHTRV3Model,
    tcfg: dict[str, Any],
    scaler: Any,
    st: dict[str, Any],
    history: History,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    log(f"[RESUME V3] loading {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)

    ck_step = int(ck["step"])
    ck_stage = int(ck.get("stage", 1 if ck_step < int(tcfg["stage1_steps"]) else 2))
    opt, sched = build_stage_optimizer_and_scheduler(model, tcfg, stage=ck_stage)
    opt.load_state_dict(ck["optimizer_state"])
    sched.load_state_dict(ck["scheduler_state"])
    if scaler.is_enabled() and ck.get("scaler_state"):
        scaler.load_state_dict(ck["scaler_state"])

    st.update(
        step=ck_step,
        stage=ck_stage,
        epoch=int(ck["epoch"]),
        batch_in_epoch=int(ck["batch_in_epoch"]),
        best_val_cer=float(ck["best_val_cer"]),
    )
    history.records = list(ck.get("history", []))
    try:
        r = ck["rng_states"]
        random.setstate(r["py"])
        np.random.set_state(r["np"])
        torch.set_rng_state(r["torch"])
        if r.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])
    except Exception as exc:
        log(f"  (rng restore skipped: {exc})")

    log(
        f"[RESUME V3] continuing from step {st['step']} (Stage {st['stage']}, epoch {st['epoch']}, "
        f"batch {st['batch_in_epoch']}), best Strict CER {100.0 * st['best_val_cer']:.2f}%"
    )
    del ck
    return opt, sched


def write_status_v3(out_dir: str | Path, st: dict[str, Any], cfg: dict[str, Any], finished: bool, reason: str) -> None:
    d = {
        "architecture": "unified_v3_convnext_tiny",
        "finished": bool(finished),
        "step": int(st["step"]),
        "stage": int(st["stage"]),
        "max_steps": int(cfg["train"]["max_steps"]),
        "best_cer": None if st["best_val_cer"] == float("inf") else float(st["best_val_cer"]),
        "reason": reason,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (Path(out_dir) / "status.json").write_text(json.dumps(d, indent=2), encoding="utf-8")


@torch.no_grad()
def evaluate_v3(
    model: UnifiedHTRV3Model,
    tok: PreTrainedTokenizerFast,
    ctc_vocab: CTCCharVocab,
    ds: UnifiedHTRV3Dataset,
    device: torch.device,
    cfg: dict[str, Any],
    use_amp: bool,
    num_beams: int = 1,
    max_gen_lines: int | None = None,
    loss_too: bool = True,
    want_samples: int = 3,
    return_preds: bool = False,
) -> dict[str, Any]:
    model.eval()
    tcfg = cfg["train"]
    dcfg = cfg["data"]
    bs = int(tcfg.get("eval_batch_size", 16))
    nw = int(tcfg.get("num_workers", 0)) if device.type == "cuda" else 0
    pin = device.type == "cuda"

    res: dict[str, Any] = {}
    if loss_too:
        tot_loss = tot_ce = tot_ctc = 0.0
        tot_n = 0
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=unified_collate_fn)
        for batch in loader:
            mb = _move_batch(batch, device)
            b_sz = mb["pixel_values"].shape[0]
            with _autocast(device, use_amp):
                out = model(**mb)
            tot_loss += float(out["loss"].item()) * b_sz
            tot_ce += float(out["loss_ce"].item()) * b_sz
            tot_ctc += float(out["loss_ctc"].item()) * b_sz
            tot_n += b_sz
        res["val_loss"] = tot_loss / max(1, tot_n)
        res["val_loss_ce"] = tot_ce / max(1, tot_n)
        res["val_loss_ctc"] = tot_ctc / max(1, tot_n)

    n = len(ds)
    idx = (
        list(range(n))
        if (max_gen_lines is None or max_gen_lines >= n)
        else sorted(set(np.linspace(0, n - 1, max_gen_lines).astype(int).tolist()))
    )
    gen_ds = ds if len(idx) == n else Subset(ds, idx)
    gen_loader = DataLoader(gen_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=unified_collate_fn)

    preds, ctc_preds, refs, books, uids = [], [], [], [], []
    max_new = int(dcfg.get("max_text_length", 64))
    for batch in gen_loader:
        mb = _move_batch(batch, device)
        with _autocast(device, use_amp):
            d_txt, c_txt = model.generate(
                pixel_values=mb["pixel_values"],
                encoder_attention_mask=mb["encoder_attention_mask"],
                enc_lengths=mb["enc_lengths"],
                tokenizer=tok,
                ctc_vocab=ctc_vocab,
                num_beams=num_beams,
                max_new_tokens=max_new,
                return_ctc=True,
            )
        preds.extend(d_txt)
        ctc_preds.extend(c_txt)
        refs.extend(batch["gt_normalized"])
        books.extend(batch["book_id"])
        uids.extend(batch["line_uid"])

    metrics = compute_htr_metrics(preds, refs, ctc_preds=ctc_preds, books=books)
    ov = metrics["overall"]
    res.update({
        "val_cer": ov["strict_corpus_cer_pct"] / 100.0,
        "val_cer_pct": ov["strict_corpus_cer_pct"],
        "val_ortho_cer_pct": ov["ortho_corpus_cer_pct"],
        "val_wer_pct": ov["true_corpus_wer_pct"],
        "val_mean_wer_pct": ov["true_mean_wer_pct"],
        "val_ctc_cer_pct": ov["ctc_corpus_cer_pct"],
        "val_catastrophic_count": ov["catastrophic_count"],
        "val_exact_acc": ov["exact_match"],
        "n_gen": ov["n"],
        "per_book": metrics["per_book"],
        "samples": list(zip(preds[:want_samples], ctc_preds[:want_samples], refs[:want_samples])),
    })
    if return_preds:
        res["preds"] = preds
        res["ctc_preds"] = ctc_preds
        res["refs"] = refs
        res["books"] = books
        res["line_uids"] = uids
    model.train()
    return res


def make_v3_datasets(
    cfg: dict[str, Any],
    tok: PreTrainedTokenizerFast,
    ctc_vocab: CTCCharVocab,
    data_dir: str | Path,
    split_names: list[str],
    limit: int = 0,
) -> dict[str, UnifiedHTRV3Dataset]:
    icfg, dcfg, tcfg = cfg["image"], cfg["data"], cfg["train"]
    out: dict[str, UnifiedHTRV3Dataset] = {}
    for name in split_names:
        split_val = tcfg.get(f"split_{name}", name)
        use_aug = bool(dcfg.get("augment_train", False)) and (split_val == "train")
        ds = UnifiedHTRV3Dataset(
            data_dir=data_dir,
            split=split_val,
            tokenizer=tok,
            ctc_vocab=ctc_vocab,
            height=int(icfg.get("height", 96)),
            min_width=int(icfg.get("min_width", 16)),
            max_width=int(icfg.get("max_width", 1600)),
            rtl_flip=bool(icfg.get("rtl_flip", True)),
            max_text_length=int(dcfg.get("max_text_length", 64)),
            main_only=bool(dcfg.get("main_only", True)),
            exclude_corrupt_train=bool(dcfg.get("exclude_corrupt_train", False)),
            p_blank=float(dcfg.get("p_blank", 0.0)),
            augment=use_aug,
            limit=limit,
            seed=int(tcfg.get("seed", 1337)),
        )
        log(
            f"[DATA V3] {name:5s}: {len(ds):6d} lines | H={ds.height} maxW={ds.max_width} "
            f"| books={sorted(set(ds.book_ids))} | augment={ds.augment}"
        )
        out[name] = ds
    return out


def _discover_finetune_resume_ckpt_v3(args: argparse.Namespace, out_dir: Path) -> str | None:
    extra_skip = {
        "muharaf_pretrain", "muharaf_pretrain_smoke",
        "muharaf_v3_pretrain", "muharaf_v3_pretrain_smoke",
        "unified_v2b_run", "unified_htr_run", "unified_v2a_run",
    }
    if "smoke" not in out_dir.name:
        extra_skip.update({"smoke_run", "unified_smoke_run", "unified_v2b_smoke", "unified_v3_smoke"})
    return discover_task_resume_ckpt(
        resume_arg=args.resume,
        out_dir=out_dir,
        task_name="unified_htr_v3",
        ignore_tasks={"muharaf_pretrain", "muharaf_pretrain_v3", "unified_htr"},
        extra_skip_dirs=extra_skip,
    )


def preflight_v3(cfg: dict[str, Any], args: argparse.Namespace, device: torch.device) -> None:
    use_amp = (cfg["train"]["precision"] == "amp_fp16") and (device.type == "cuda")
    tok = build_tokenizer(cfg.get("tokenizer_path"), tiny_fallback=args.tiny_decoder_test)
    ctc_vocab = CTCCharVocab()
    model = build_v3_model_from_cfg(
        cfg,
        ctc_vocab,
        tok,
        device,
        init_path=cfg["_init_path"],
        tiny_decoder_test=args.tiny_decoder_test,
        encoder_init_path=cfg.get("_encoder_init_path"),
        apply_encoder_init=True,
    )
    d = make_v3_datasets(cfg, tok, ctc_vocab, args.data_dir, ["train", "val"], limit=args.limit or 16)
    tr_ds, va_ds = d["train"], d["val"]
    loader = DataLoader(tr_ds, batch_size=min(4, len(tr_ds)), shuffle=False, collate_fn=unified_collate_fn)
    batch = _move_batch(next(iter(loader)), device)
    model.eval()
    with torch.no_grad(), _autocast(device, use_amp):
        out = model(**batch)
    log(
        f"[PREFLIGHT V3] Batch pv={tuple(batch['pixel_values'].shape)} | enc={tuple(out['enc_features'].shape)} "
        f"| total_loss={float(out['loss']):.3f} (CE={float(out['loss_ce']):.3f}, CTC={float(out['loss_ctc']):.3f})"
    )
    r = evaluate_v3(model, tok, ctc_vocab, va_ds, device, cfg, use_amp, num_beams=1, max_gen_lines=8, loss_too=False, want_samples=2)
    log(f"[PREFLIGHT V3] Val check (n={r['n_gen']}): Strict CER={r['val_cer_pct']:.2f}% | CTC CER={r['val_ctc_cer_pct']:.2f}%")
    for p, cp, rf in r["samples"]:
        log(f"  pred: {p}\n  ctc : {cp}\n  ref : {rf}")
    log("[PREFLIGHT V3 OK]")


def train_v3(cfg: dict[str, Any], args: argparse.Namespace, device: torch.device) -> bool:
    tcfg = cfg["train"]
    set_seed(int(tcfg["seed"]))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = (tcfg["precision"] == "amp_fp16") and (device.type == "cuda")

    ck = _discover_finetune_resume_ckpt_v3(args, out_dir)
    tok = build_tokenizer(cfg.get("tokenizer_path"), tiny_fallback=args.tiny_decoder_test)
    ctc_vocab = CTCCharVocab()
    model = build_v3_model_from_cfg(
        cfg,
        ctc_vocab,
        tok,
        device,
        init_path=cfg["_init_path"],
        tiny_decoder_test=args.tiny_decoder_test,
        encoder_init_path=cfg.get("_encoder_init_path"),
        apply_encoder_init=(ck is None),
        skip_backbone_download=(ck is not None),
    )
    ds_map = make_v3_datasets(cfg, tok, ctc_vocab, args.data_dir, ["train", "val"], limit=args.limit or 0)
    tr_ds, va_ds = ds_map["train"], ds_map["val"]

    stage1_steps = int(tcfg["stage1_steps"])
    max_steps = int(tcfg["max_steps"])
    init_stage = 1 if stage1_steps > 0 else 2
    opt, sched = build_stage_optimizer_and_scheduler(model, tcfg, stage=init_stage)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    st: dict[str, Any] = {
        "step": 0, "stage": init_stage, "epoch": 0, "batch_in_epoch": 0, "best_val_cer": float("inf")
    }
    history = History()

    if ck:
        opt, sched = load_training_state_v3(ck, model, tcfg, scaler, st, history)
        src_best = Path(ck).parent / "best"
        dst_best = out_dir / "best"
        if src_best.is_dir() and not dst_best.is_dir():
            shutil.copytree(src_best, dst_best)
    elif args.resume != "no":
        log(f"[RESUME V3] No checkpoint found — starting fresh in Stage {init_stage} (step 0).")

    if st["stage"] == 1 and st["step"] >= stage1_steps and st["step"] < max_steps:
        st["stage"] = 2
        opt, sched = build_stage_optimizer_and_scheduler(model, tcfg, stage=2)
        log(
            f"[STAGE 2 V3] Unfroze TrOCR decoder on resume "
            f"(enc_lr={tcfg['stage2_encoder_lr']:.1e}, dec_lr={tcfg['stage2_decoder_lr']:.1e})"
        )

    accum, bs = int(tcfg["grad_accum"]), int(tcfg["batch_size"])
    nw = int(tcfg.get("num_workers", 0)) if device.type == "cuda" else 0
    pin = device.type == "cuda"
    session_start = float(os.environ.get("SESSION_START_TS", time.time()))
    deadline = session_start + float(tcfg["time_budget_hours"]) * 3600.0 if tcfg.get("time_budget_hours") else None
    install_signal_handlers()

    log(
        f"[PLAN V3] train={len(tr_ds)} | val={len(va_ds)} | bs={bs}x{accum} | steps {st['step']} -> {max_steps} "
        f"| Stage {st['stage']} (stage1_steps={stage1_steps}) | wd={tcfg['weight_decay']} | amp={use_amp}"
    )

    model.train()
    done = st["step"] >= max_steps
    bad_streak = 0
    reason = "finished" if done else ""
    micro = st["batch_in_epoch"]
    t_log, steps_at_log = time.time(), st["step"]
    acc_tot = acc_ce = acc_ctc = acc_scr = 0.0
    acc_n = 0

    while not done:
        batches = epoch_batches(len(tr_ds), bs, int(tcfg["seed"]), st["epoch"], st["batch_in_epoch"])
        if not batches:
            st["epoch"] += 1
            st["batch_in_epoch"] = 0
            micro = 0
            continue
        loader = DataLoader(tr_ds, batch_sampler=batches, num_workers=nw, pin_memory=pin, collate_fn=unified_collate_fn)
        for batch in loader:
            mb = _move_batch(batch, device)
            with _autocast(device, use_amp):
                out = model(**mb)
                loss = out["loss"]
            if not torch.isfinite(loss):
                bad_streak += 1
                opt.zero_grad(set_to_none=True)
                log(f"  [WARN] non-finite loss at step {st['step']} (streak {bad_streak})")
                if bad_streak >= 25:
                    raise RuntimeError("25 consecutive non-finite losses — aborting.")
                st["batch_in_epoch"] += 1
                micro += 1
                continue
            bad_streak = 0
            scaler.scale(loss / accum).backward()
            acc_tot += float(loss.detach().item())
            acc_ce += float(out["loss_ce"].detach().item())
            acc_ctc += float(out["loss_ctc"].detach().item())
            acc_scr += float(out["loss_script"].detach().item())
            acc_n += 1
            st["batch_in_epoch"] += 1
            micro += 1

            if micro % accum != 0:
                continue

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(tcfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["step"] += 1
            step = st["step"]

            if step % int(tcfg["log_every_steps"]) == 0 or step == 1:
                n = max(1, acc_n)
                lrs = sched.get_last_lr()
                lr_enc = float(lrs[0])
                lr_dec = float(lrs[1]) if len(lrs) > 1 else 0.0
                now = time.time()
                sps = (now - t_log) / max(1, step - steps_at_log)
                history.add(
                    "train", step, stage=st["stage"],
                    train_loss=acc_tot / n, train_loss_ce=acc_ce / n,
                    train_loss_ctc=acc_ctc / n, train_loss_script=acc_scr / n,
                    lr_encoder=lr_enc, lr_decoder=lr_dec, sec_per_step=sps,
                )
                log(
                    f"  [V3 S{st['stage']}] step {step:>6}/{max_steps} | loss {acc_tot/n:.4f} "
                    f"(CE {acc_ce/n:.3f}, CTC {acc_ctc/n:.3f}) | lr_enc {lr_enc:.2e} lr_dec {lr_dec:.2e} | {sps:.2f}s/step"
                )
                acc_tot = acc_ce = acc_ctc = acc_scr = 0.0
                acc_n = 0
                t_log, steps_at_log = now, step

            if step % int(tcfg["val_every_steps"]) == 0:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                r = evaluate_v3(
                    model, tok, ctc_vocab, va_ds, device, cfg, use_amp,
                    num_beams=int(tcfg.get("val_num_beams", 1)),
                    max_gen_lines=tcfg.get("val_max_lines"),
                    loss_too=True, want_samples=2,
                )
                history.add(
                    "val", step, stage=st["stage"],
                    val_loss=r["val_loss"], val_cer=r["val_cer"],
                    val_cer_pct=r["val_cer_pct"], val_ortho_cer_pct=r["val_ortho_cer_pct"],
                    val_ctc_cer_pct=r["val_ctc_cer_pct"], val_wer_pct=r["val_wer_pct"],
                )
                log(
                    f"  [VAL V3 S{st['stage']}] step {step} | loss {r['val_loss']:.4f} | CER {r['val_cer_pct']:.2f}% "
                    f"| Ortho {r['val_ortho_cer_pct']:.2f}% | CTC {r['val_ctc_cer_pct']:.2f}% | WER {r['val_wer_pct']:.2f}%"
                )
                if r["val_cer"] < st["best_val_cer"]:
                    st["best_val_cer"] = r["val_cer"]
                    if _disk_free_gb(out_dir) > 2.0:
                        best_p = save_unified_v3_best(out_dir, model, tok, ctc_vocab, cfg, "best")
                        log(f"  [BEST V3] new best Strict CER {100.0 * st['best_val_cer']:.2f}% -> {best_p}")
                history.save(str(out_dir))
                plot_unified_training_curves(history, out_dir / "plots")
                model.train()

            if st["stage"] == 1 and step >= stage1_steps and step < max_steps:
                st["stage"] = 2
                opt, sched = build_stage_optimizer_and_scheduler(model, tcfg, stage=2)
                log(
                    f"  [STAGE 2 V3] Unfroze TrOCR decoder (enc_lr={tcfg['stage2_encoder_lr']:.1e}, "
                    f"dec_lr={tcfg['stage2_decoder_lr']:.1e})"
                )

            if step % int(tcfg["ckpt_every_steps"]) == 0:
                save_training_state_v3(out_dir, model, opt, sched, scaler, st, history, cfg, "periodic")
            if step % int(tcfg["val_every_steps"]) == 0 or step % int(tcfg["ckpt_every_steps"]) == 0:
                t_log, steps_at_log = time.time(), step

            if deadline and time.time() > deadline and not STOP["flag"]:
                STOP["flag"], STOP["reason"] = True, f"time budget {tcfg['time_budget_hours']} h reached"
            if STOP["flag"]:
                reason, done = STOP["reason"], True
                break
            if step >= max_steps:
                reason, done = "finished", True
                break
        else:
            st["epoch"] += 1
            st["batch_in_epoch"] = 0
            micro = 0

    finished = st["step"] >= max_steps
    history.save(str(out_dir))
    plot_unified_training_curves(history, out_dir / "plots")
    if finished:
        if not (out_dir / "best" / "unified_v3_model.pt").is_file():
            save_unified_v3_best(out_dir, model, tok, ctc_vocab, cfg, "best")
        save_unified_v3_best(out_dir, model, tok, ctc_vocab, cfg, "last")
    save_training_state_v3(out_dir, model, opt, sched, scaler, st, history, cfg, reason or "stop")
    write_status_v3(out_dir, st, cfg, finished, reason)
    log(f"[STATUS V3] finished={finished} | step={st['step']}/{max_steps} | stage={st['stage']} | reason={reason}")
    return finished


def eval_only_v3(cfg: dict[str, Any], args: argparse.Namespace, device: torch.device) -> None:
    ckpt_dir = Path(args.checkpoint or (Path(args.output_dir) / "best"))
    use_amp = (cfg["train"]["precision"] == "amp_fp16") and (device.type == "cuda")
    model, tok, ctc_vocab, meta = load_unified_v3_from_checkpoint_dir(
        ckpt_dir, device, tokenizer_override=args.tokenizer
    )
    if "image" in meta:
        cfg = dict(cfg)
        cfg["image"] = meta["image"]
    ds_map = make_v3_datasets(cfg, tok, ctc_vocab, args.data_dir, [args.split], limit=args.limit or 0)
    ds = ds_map[args.split]
    r = evaluate_v3(
        model, tok, ctc_vocab, ds, device, cfg, use_amp,
        num_beams=int(args.num_beams), max_gen_lines=None,
        loss_too=True, want_samples=3, return_preds=True,
    )
    log(f"\n== V3 {args.split.upper()} EVAL | ckpt={ckpt_dir} | beams={args.num_beams} ==")
    for bk, bv in r["per_book"].items():
        log(
            f"  {bk} ({bv['script']:10s}) n={bv['n']:4d} | CER={bv['strict_corpus_cer_pct']:6.2f}% "
            f"| Ortho={bv['ortho_corpus_cer_pct']:6.2f}% | WER={bv['true_corpus_wer_pct']:6.2f}% "
            f"| CTC={bv['ctc_corpus_cer_pct']:6.2f}% | Cat={bv['catastrophic_count']}"
        )
    log(
        f"  OVERALL n={r['n_gen']} | Strict CER={r['val_cer_pct']:.2f}% | Ortho={r['val_ortho_cer_pct']:.2f}% "
        f"| WER={r['val_wer_pct']:.2f}% | CTC CER={r['val_ctc_cer_pct']:.2f}% | Cat={r['val_catastrophic_count']}"
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_preds_dir:
        export_unified_predictions(r, args.save_preds_dir, split=args.split, num_beams=args.num_beams, ckpt=str(ckpt_dir))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train/evaluate Unified V3 (ConvNeXt-Tiny H=96 + 3-Zone).")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "ocr_unified_htr_v3.yaml"))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--init-path", help="Path/HF ID for TrOCR decoder initialization (default hatformer-muharaf)")
    ap.add_argument("--encoder-init-path", help="Optional pretrained V3 encoder dir or encoder_weights.pt path")
    ap.add_argument("--tokenizer", help="Path to 50,265-token HATFormer tokenizer.json")
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--stage1-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--eval-batch-size", type=int)
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--ckpt-every", type=int)
    ap.add_argument("--val-max-lines", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--time-budget-hours", type=float)
    ap.add_argument("--precision", choices=["amp_fp16", "fp32"])
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--checkpoint", help="Saved V3 checkpoint directory (e.g. <output-dir>/best)")
    ap.add_argument("--save-preds-dir", help="Destination folder for prediction CSVs & eval_summary.json")
    ap.add_argument("--no-film", action="store_true")
    ap.add_argument("--no-multiscale", action="store_true")
    ap.add_argument("--no-ctc", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--tiny-decoder-test", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t = cfg["train"]
    for key, val in (
        ("max_steps", args.max_steps),
        ("stage1_steps", args.stage1_steps),
        ("batch_size", args.batch_size),
        ("grad_accum", args.grad_accum),
        ("eval_batch_size", args.eval_batch_size),
        ("val_every_steps", args.val_every),
        ("ckpt_every_steps", args.ckpt_every),
        ("val_max_lines", args.val_max_lines),
        ("time_budget_hours", args.time_budget_hours),
        ("precision", args.precision),
    ):
        if val is not None:
            t[key] = val

    m = cfg["model"]
    if args.no_film:
        m["use_film"] = False
        m["use_script_loss"] = False
    if args.no_multiscale:
        m["use_multiscale"] = False
    if args.no_ctc:
        m["use_ctc"] = False
    if args.no_augment:
        cfg.setdefault("data", {})["augment_train"] = False

    if args.tokenizer:
        cfg["tokenizer_path"] = args.tokenizer
    cfg["_init_path"] = args.init_path or cfg.get("checkpoints", {}).get("muharaf", "hatformer-muharaf")
    cfg["_encoder_init_path"] = args.encoder_init_path or cfg.get("encoder_init_path") or None

    device = pick_device(allow_cpu=args.allow_cpu)
    if args.preflight:
        preflight_v3(cfg, args, device)
    elif args.eval_only:
        eval_only_v3(cfg, args, device)
    else:
        train_v3(cfg, args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
