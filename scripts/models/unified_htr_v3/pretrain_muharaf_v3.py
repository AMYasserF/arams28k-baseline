#!/usr/bin/env python3
"""Standalone resumable Muharaf CTC encoder pretrainer for Unified V3 (ConvNeXt-Tiny H=96 + 3-Zone).

Strictly isolated experiment script — leaves scripts/models/unified_htr/ untouched.

Trains ONLY the V3 visual-sequence encoder (~35.8M params, 0 BatchNorm, NO TrOCR decoder)
using pure CTC loss on Muharaf line crops (`aamijar/muharaf-public` or local dir) at H=96
(max_width=1600, bicubic), exporting `best_encoder/encoder_weights.pt` strictly compatible
with UnifiedHTRV3Model.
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

V3_DIR = Path(__file__).resolve().parent
V1_DIR = V3_DIR.parent / "unified_htr"
for _p in (str(V3_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ctc_vocab import CTCCharVocab  # noqa: E402
from dataset_v3 import (  # noqa: E402
    MuharafCTCV3Dataset,
    build_muharaf_ctc_vocab,
    clean_muharaf_text,
    load_muharaf_records,
    muharaf_collate_fn,
)
from model_v3 import (  # noqa: E402
    UnifiedHTRV3Model,
    extract_transferable_encoder_state_dict_v3,
)
from train_unified import (  # noqa: E402
    CKPT_META,
    CKPT_NAME,
    History,
    STOP,
    _autocast,
    _cosine_warmup_factor,
    _lev,
    discover_task_resume_ckpt,
    epoch_batches,
    install_signal_handlers,
    log,
    ortho_fold,
    pick_device,
    set_seed,
)


def build_pretrain_encoder_config_v3(args: argparse.Namespace) -> dict[str, Any]:
    """Exact V3 ConvNeXt-Tiny (H=96, 3-Zone) encoder architecture config for cross-dataset transfer."""
    return {
        "vertical_zones": 3,
        "use_multiscale": True,
        "use_film": True,
        "use_ctc": True,
        "use_script_loss": False,
        "stochastic_depth_prob": float(args.stochastic_depth_prob),
        "film_dropout": 0.35,
        "spec_aug_prob": 0.50,
        "spec_aug_num_masks": 2,
        "spec_aug_max_ratio": 0.08,
        "enc_feat_dropout": 0.15,
        "alpha_script": 0.0,
        "pretrained_backbone": (not bool(args.no_pretrained_backbone)),
    }


def _build_encoder_model_v3(
    ctc_vocab: CTCCharVocab,
    enc_cfg: dict[str, Any],
    device: torch.device,
) -> UnifiedHTRV3Model:
    model = UnifiedHTRV3Model(
        decoder=None,
        decoder_config=None,
        ctc_vocab_size=ctc_vocab.num_classes,
        encoder_only=True,
        **enc_cfg,
    )
    model = model.float().to(device)
    bad = {str(p.dtype) for p in model.parameters() if p.dtype != torch.float32}
    assert not bad, f"Model contains non-fp32 master params: {bad}"
    n_tot = sum(p.numel() for p in model.parameters())
    log(
        f"[PRETRAIN V3 MODEL] UnifiedHTRV3Model(ConvNeXt-Tiny, encoder_only=True) | params={n_tot/1e6:.2f}M "
        f"| muharaf_ctc_classes={ctc_vocab.num_classes} | zones={enc_cfg['vertical_zones']} "
        f"| drop_path={enc_cfg['stochastic_depth_prob']:.2f} | film_drop={enc_cfg['film_dropout']:.2f} "
        f"| spec={enc_cfg['spec_aug_prob']:.2f} | pretrained_backbone={enc_cfg['pretrained_backbone']}"
    )
    return model


def _move_muharaf_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    non_block = device.type == "cuda"
    return {
        "pixel_values": batch["pixel_values"].to(device, non_blocking=non_block),
        "encoder_attention_mask": batch["encoder_attention_mask"].to(device, non_blocking=non_block),
        "enc_lengths": batch["enc_lengths"].to(device, non_blocking=non_block),
        "ctc_targets": batch["ctc_targets"].to(device, non_blocking=non_block),
        "ctc_target_lengths": batch["ctc_target_lengths"].to(device, non_blocking=non_block),
    }


@torch.no_grad()
def evaluate_muharaf_ctc_v3(
    model: UnifiedHTRV3Model,
    ctc_vocab: CTCCharVocab,
    ds: MuharafCTCV3Dataset,
    device: torch.device,
    use_amp: bool,
    batch_size: int = 16,
    num_workers: int = 0,
    max_lines: int | None = None,
    want_samples: int = 2,
) -> dict[str, Any]:
    model.eval()
    n = len(ds)
    idx = (
        list(range(n))
        if (max_lines is None or max_lines >= n)
        else sorted(set(np.linspace(0, n - 1, int(max_lines)).astype(int).tolist()))
    )
    sub_ds = ds if len(idx) == n else Subset(ds, idx)
    nw = num_workers if device.type == "cuda" else 0
    pin = device.type == "cuda"
    loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin, collate_fn=muharaf_collate_fn)

    tot_loss = 0.0
    tot_n = 0
    preds: list[str] = []
    refs: list[str] = []
    for batch in loader:
        mb = _move_muharaf_batch(batch, device)
        b_sz = int(mb["pixel_values"].shape[0])
        with _autocast(device, use_amp):
            out = model(**mb)
        tot_loss += float(out["loss_ctc"].item()) * b_sz
        tot_n += b_sz
        preds.extend(model.ctc_decode_greedy(out["ctc_logits"], out["enc_lengths"], ctc_vocab, batch_size=b_sz))
        refs.extend(batch["texts"])

    char_edits = char_len = ortho_edits = ortho_len = word_edits = word_len = exact = 0
    for p_raw, r_raw in zip(preds, refs):
        p, r = clean_muharaf_text(p_raw), clean_muharaf_text(r_raw)
        c_ed = _lev(p, r)
        op, o_r = ortho_fold(p), ortho_fold(r)
        pw, rw = p.split(), r.split()
        char_edits += c_ed
        char_len += max(1, len(r))
        ortho_edits += _lev(op, o_r)
        ortho_len += max(1, len(o_r))
        word_edits += _lev(rw, pw)
        word_len += max(1, len(rw))
        if c_ed == 0:
            exact += 1

    model.train()
    val_cer = char_edits / max(1, char_len)
    return {
        "n": tot_n,
        "val_ctc_loss": tot_loss / max(1, tot_n),
        "val_ctc_cer": val_cer,
        "val_ctc_cer_pct": 100.0 * val_cer,
        "val_ortho_cer_pct": 100.0 * ortho_edits / max(1, ortho_len),
        "val_wer_pct": 100.0 * word_edits / max(1, word_len),
        "val_exact_acc": exact / max(1, len(refs)),
        "samples": list(zip(preds[:want_samples], refs[:want_samples])),
    }


def save_best_encoder_v3(
    out_dir: str | Path,
    model: UnifiedHTRV3Model,
    ctc_vocab: CTCCharVocab,
    st: dict[str, Any],
    enc_cfg: dict[str, Any],
    subdir_name: str = "best_encoder",
) -> Path:
    dest = Path(out_dir) / subdir_name
    tmp = Path(out_dir) / f"{subdir_name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    enc_sd = extract_transferable_encoder_state_dict_v3(model)
    best_cer = None if st["best_val_ctc_cer"] == float("inf") else float(st["best_val_ctc_cer"])
    torch.save(
        {
            "state_dict": enc_sd,
            "step": int(st["step"]),
            "val_ctc_cer": best_cer,
            "encoder_config": enc_cfg,
            "architecture": "unified_v3_convnext_tiny",
        },
        tmp / "encoder_weights.pt",
    )
    ctc_vocab.to_json(tmp / "muharaf_ctc_vocab.json")
    (tmp / "encoder_config.json").write_text(
        json.dumps(
            {
                "architecture": "unified_v3_convnext_tiny",
                "step": int(st["step"]),
                "val_ctc_cer": best_cer,
                "muharaf_vocab_size": ctc_vocab.num_classes,
                "num_tensors": len(enc_sd),
                "encoder_config": enc_cfg,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    return dest


def plot_pretrain_curves_v3(history: History, out_dir: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    H = history

    tr_s, tr_ctc = H.series("train", "train_ctc_loss")
    lr_s, lr_v = H.series("train", "lr")
    sp_s, sp_v = H.series("train", "sec_per_step")
    v_s, v_cer = H.series("val", "val_ctc_cer_pct")
    _, v_ocer = H.series("val", "val_ortho_cer_pct")
    _, v_loss = H.series("val", "val_ctc_loss")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    if tr_s:
        ax.plot(tr_s, tr_ctc, label="train CTC loss", color="#1f77b4")
    if v_s:
        ax.plot(v_s, v_loss, "o-", label="val CTC loss", color="#d62728")
    ax.set_title("Muharaf CTC Loss (V3 ConvNeXt-Tiny H=96)"); ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    if v_s:
        ax.plot(v_s, v_cer, "o-", label="Strict CTC CER (%)", color="#d62728")
        ax.plot(v_s, v_ocer, "s--", label="Ortho CTC CER (%)", color="#2ca02c")
    ax.set_title("Muharaf Val CTC CER (%)"); ax.set_xlabel("step"); ax.set_ylabel("%"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    if lr_s:
        ax.plot(lr_s, lr_v, label="encoder LR", color="#9467bd")
    ax.set_title("Learning Rate"); ax.set_xlabel("step"); ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 1]
    if sp_s:
        ax.plot(sp_s, sp_v, color="#7f7f7f")
    ax.set_title("Seconds / Optimizer Step"); ax.set_xlabel("step"); ax.grid(alpha=0.3)

    fig.suptitle("Unified V3: Muharaf ConvNeXt-Tiny (H=96, 3-Zone) CTC Pretraining", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path / "pretrain_curves.png", dpi=110)
    plt.close(fig)


def save_pretrain_state_v3(
    out_dir: str | Path,
    model: UnifiedHTRV3Model,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    scaler: Any,
    st: dict[str, Any],
    history: History,
    ctc_vocab: CTCCharVocab,
    enc_cfg: dict[str, Any],
    reason: str,
) -> bool:
    out_p = Path(out_dir)
    ckpt_path = out_p / CKPT_NAME
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": sched.state_dict(),
        "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
        "step": int(st["step"]),
        "epoch": int(st["epoch"]),
        "batch_in_epoch": int(st["batch_in_epoch"]),
        "best_val_ctc_cer": float(st["best_val_ctc_cer"]),
        "ctc_vocab_chars": list(ctc_vocab.chars),
        "history": history.records,
        "encoder_config": enc_cfg,
        "rng_states": {
            "py": random.getstate(),
            "np": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "format": 1,
        "architecture": "unified_v3_convnext_tiny",
    }
    tmp = ckpt_path.with_suffix(".pt.tmp")
    t0 = time.time()
    try:
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)
        (out_p / CKPT_META).write_text(
            json.dumps(
                {
                    "task": "muharaf_pretrain_v3",
                    "step": st["step"],
                    "best_val_ctc_cer": (None if st["best_val_ctc_cer"] == float("inf") else st["best_val_ctc_cer"]),
                    "reason": reason,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        if tmp.exists():
            tmp.unlink()
        log(f"  [WARN] checkpoint save failed ({exc}); continuing.")
        return False
    log(f"  [PRETRAIN V3 CKPT] step {st['step']} saved ({reason}) in {time.time() - t0:.1f}s -> {ckpt_path}")
    return True


def write_pretrain_status_v3(
    out_dir: str | Path,
    st: dict[str, Any],
    max_steps: int,
    ctc_vocab: CTCCharVocab,
    finished: bool,
    reason: str,
) -> None:
    d = {
        "architecture": "unified_v3_convnext_tiny",
        "finished": bool(finished),
        "step": int(st["step"]),
        "max_steps": int(max_steps),
        "best_val_ctc_cer": None if st["best_val_ctc_cer"] == float("inf") else float(st["best_val_ctc_cer"]),
        "muharaf_vocab_size": ctc_vocab.num_classes,
        "reason": reason,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (Path(out_dir) / "status.json").write_text(json.dumps(d, indent=2), encoding="utf-8")


def _discover_resume_ckpt_v3(args: argparse.Namespace, out_dir: Path) -> str | None:
    extra_skip = {
        "unified_v3_run", "unified_v3_smoke",
        "unified_v2b_run", "unified_v2b_smoke",
        "unified_htr_run", "unified_v2a_run",
        "muharaf_pretrain", "muharaf_pretrain_smoke",
    }
    if "smoke" not in out_dir.name:
        extra_skip.update({"smoke_run", "pretrain_smoke", "muharaf_v3_pretrain_smoke"})
    return discover_task_resume_ckpt(
        resume_arg=args.resume,
        out_dir=out_dir,
        task_name="muharaf_pretrain_v3",
        ignore_tasks={"unified_htr", "unified_htr_v3", "muharaf_pretrain"},
        extra_skip_dirs=extra_skip,
    )


def run_preflight_v3(args: argparse.Namespace, device: torch.device) -> None:
    use_amp = (args.precision == "amp_fp16") and (device.type == "cuda")
    tr_recs, va_recs, src_desc = load_muharaf_records(
        hf_dataset=args.hf_dataset,
        muharaf_dir=args.muharaf_dir,
        limit=(args.limit or 16),
        seed=args.seed,
    )
    ctc_vocab = build_muharaf_ctc_vocab(tr_recs)
    aug_train = not bool(args.no_augment)
    tr_ds = MuharafCTCV3Dataset(
        tr_recs, "train", ctc_vocab, height=args.height, max_width=args.max_width, augment=aug_train
    )
    va_ds = MuharafCTCV3Dataset(
        va_recs, "val", ctc_vocab, height=args.height, max_width=args.max_width, augment=False
    )
    log(
        f"[MUHARAF V3 DATA] source={src_desc} | H={args.height} maxW={args.max_width} "
        f"| train={len(tr_ds)} (augment={tr_ds.augment}) | val={len(va_ds)} | vocab={ctc_vocab.num_classes}"
    )

    enc_cfg = build_pretrain_encoder_config_v3(args)
    model = _build_encoder_model_v3(ctc_vocab, enc_cfg, device)
    loader = DataLoader(tr_ds, batch_size=min(4, len(tr_ds)), shuffle=False, collate_fn=muharaf_collate_fn)
    mb = _move_muharaf_batch(next(iter(loader)), device)
    model.eval()
    with torch.no_grad(), _autocast(device, use_amp):
        out = model(**mb)
    log(
        f"[PREFLIGHT V3] Batch pv={tuple(mb['pixel_values'].shape)} | enc={tuple(out['enc_features'].shape)} "
        f"| CTC loss={float(out['loss_ctc']):.4f}"
    )
    r = evaluate_muharaf_ctc_v3(
        model, ctc_vocab, va_ds, device, use_amp, batch_size=8, max_lines=min(8, len(va_ds)), want_samples=2
    )
    log(
        f"[PREFLIGHT V3] Val CTC (n={r['n']}): loss={r['val_ctc_loss']:.4f} "
        f"| Strict CER={r['val_ctc_cer_pct']:.2f}% | Ortho CER={r['val_ortho_cer_pct']:.2f}%"
    )
    for p, rf in r["samples"]:
        log(f"  ctc_pred: {p}\n  ref     : {rf}")
    log("[PRETRAIN V3 PREFLIGHT OK]")


def train_muharaf_v3(args: argparse.Namespace, device: torch.device) -> bool:
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = (args.precision == "amp_fp16") and (device.type == "cuda")

    tr_recs, va_recs, src_desc = load_muharaf_records(
        hf_dataset=args.hf_dataset,
        muharaf_dir=args.muharaf_dir,
        limit=args.limit,
        seed=args.seed,
    )

    ck = _discover_resume_ckpt_v3(args, out_dir)
    ck_payload: dict[str, Any] | None = None
    if ck:
        log(f"[RESUME V3] loading {ck}")
        ck_payload = torch.load(ck, map_location="cpu", weights_only=False)
        ctc_vocab = CTCCharVocab(ck_payload["ctc_vocab_chars"])
    else:
        ctc_vocab = build_muharaf_ctc_vocab(tr_recs)

    aug_train = not bool(args.no_augment)
    tr_ds = MuharafCTCV3Dataset(
        tr_recs, "train", ctc_vocab, height=args.height, max_width=args.max_width, augment=aug_train
    )
    va_ds = MuharafCTCV3Dataset(
        va_recs, "val", ctc_vocab, height=args.height, max_width=args.max_width, augment=False
    )
    log(
        f"[MUHARAF V3 DATA] source={src_desc} | H={args.height} maxW={args.max_width} "
        f"| train={len(tr_ds)} (augment={tr_ds.augment}) | val={len(va_ds)} | vocab={ctc_vocab.num_classes}"
    )

    enc_cfg = build_pretrain_encoder_config_v3(args)
    if ck_payload is not None and isinstance(ck_payload.get("encoder_config"), dict):
        enc_cfg.update({k: v for k, v in ck_payload["encoder_config"].items() if k != "pretrained_backbone"})
        enc_cfg["pretrained_backbone"] = False
    model = _build_encoder_model_v3(ctc_vocab, enc_cfg, device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: _cosine_warmup_factor(s, args.warmup_steps, max(1, args.max_steps), args.lr, args.min_lr),
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    st: dict[str, Any] = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_val_ctc_cer": float("inf")}
    history = History()

    if ck_payload is not None:
        model.load_state_dict(ck_payload["model_state"], strict=True)
        opt.load_state_dict(ck_payload["optimizer_state"])
        sched.load_state_dict(ck_payload["scheduler_state"])
        if scaler.is_enabled() and ck_payload.get("scaler_state"):
            scaler.load_state_dict(ck_payload["scaler_state"])
        st.update(
            step=int(ck_payload["step"]),
            epoch=int(ck_payload["epoch"]),
            batch_in_epoch=int(ck_payload["batch_in_epoch"]),
            best_val_ctc_cer=float(ck_payload["best_val_ctc_cer"]),
        )
        history.records = list(ck_payload.get("history", []))
        try:
            r = ck_payload["rng_states"]
            random.setstate(r["py"])
            np.random.set_state(r["np"])
            torch.set_rng_state(r["torch"])
            if r.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(r["cuda"])
        except Exception as exc:
            log(f"  (rng restore skipped: {exc})")
        src_best = Path(ck).parent / "best_encoder"
        dst_best = out_dir / "best_encoder"
        if src_best.is_dir() and not dst_best.is_dir():
            shutil.copytree(src_best, dst_best)
        log(
            f"[RESUME V3] continuing from step {st['step']} (epoch {st['epoch']}, batch {st['batch_in_epoch']}), "
            f"best val CTC CER={100.0 * st['best_val_ctc_cer']:.2f}%"
        )
        del ck_payload
    else:
        log("[RESUME V3] No checkpoint found — starting Muharaf V3 ConvNeXt-Tiny CTC pretraining from step 0.")

    bs = int(args.batch_size)
    accum = max(1, int(args.grad_accum))
    nw = int(args.num_workers) if device.type == "cuda" else 0
    pin = device.type == "cuda"
    session_start = float(os.environ.get("SESSION_START_TS", time.time()))
    deadline = session_start + float(args.time_budget_hours) * 3600.0 if args.time_budget_hours > 0 else None
    install_signal_handlers()

    log(
        f"[PLAN V3] pretrain train={len(tr_ds)} | val={len(va_ds)} | bs={bs}x{accum} "
        f"| steps {st['step']} -> {args.max_steps} | lr={args.lr:.1e} | wd={args.weight_decay:.3f} | amp={use_amp}"
    )

    model.train()
    done = st["step"] >= args.max_steps
    bad_streak = 0
    reason = "finished" if done else ""
    micro = st["batch_in_epoch"]
    t_log, steps_at_log = time.time(), st["step"]
    acc_ctc = 0.0
    acc_n = 0

    while not done:
        batches = epoch_batches(len(tr_ds), bs, args.seed, st["epoch"], st["batch_in_epoch"])
        if not batches:
            st["epoch"] += 1
            st["batch_in_epoch"] = 0
            micro = 0
            continue
        loader = DataLoader(tr_ds, batch_sampler=batches, num_workers=nw, pin_memory=pin, collate_fn=muharaf_collate_fn)
        for batch in loader:
            mb = _move_muharaf_batch(batch, device)
            with _autocast(device, use_amp):
                out = model(**mb)
                loss = out["loss_ctc"]
            if not torch.isfinite(loss):
                bad_streak += 1
                opt.zero_grad(set_to_none=True)
                log(f"  [WARN] non-finite CTC loss at step {st['step']} (streak {bad_streak})")
                if bad_streak >= 25:
                    raise RuntimeError("25 consecutive non-finite losses — aborting.")
                st["batch_in_epoch"] += 1
                micro += 1
                continue

            bad_streak = 0
            scaler.scale(loss / accum).backward()
            acc_ctc += float(loss.detach().item())
            acc_n += 1
            st["batch_in_epoch"] += 1
            micro += 1

            if micro % accum != 0:
                continue

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["step"] += 1
            step = st["step"]

            if step % args.log_every == 0 or step == 1:
                n = max(1, acc_n)
                lr_cur = float(sched.get_last_lr()[0])
                now = time.time()
                sps = (now - t_log) / max(1, step - steps_at_log)
                history.add("train", step, train_ctc_loss=acc_ctc / n, lr=lr_cur, sec_per_step=sps)
                log(
                    f"  [PRETRAIN V3] step {step:>6}/{args.max_steps} | ctc_loss {acc_ctc/n:.4f} "
                    f"| lr {lr_cur:.2e} | {sps:.2f}s/step"
                )
                acc_ctc = 0.0
                acc_n = 0
                t_log, steps_at_log = now, step

            if step % args.val_every == 0:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                r = evaluate_muharaf_ctc_v3(
                    model,
                    ctc_vocab,
                    va_ds,
                    device,
                    use_amp,
                    batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                    max_lines=args.val_max_lines,
                    want_samples=2,
                )
                history.add(
                    "val",
                    step,
                    val_ctc_loss=r["val_ctc_loss"],
                    val_ctc_cer=r["val_ctc_cer"],
                    val_ctc_cer_pct=r["val_ctc_cer_pct"],
                    val_ortho_cer_pct=r["val_ortho_cer_pct"],
                    val_wer_pct=r["val_wer_pct"],
                )
                log(
                    f"  [VAL V3] step {step} | ctc_loss {r['val_ctc_loss']:.4f} "
                    f"| Strict CER {r['val_ctc_cer_pct']:.2f}% | Ortho {r['val_ortho_cer_pct']:.2f}% | WER {r['val_wer_pct']:.2f}%"
                )
                if r["val_ctc_cer"] < st["best_val_ctc_cer"]:
                    st["best_val_ctc_cer"] = r["val_ctc_cer"]
                    if (shutil.disk_usage(out_dir).free / 2**30) > 1.5:
                        best_p = save_best_encoder_v3(out_dir, model, ctc_vocab, st, enc_cfg, "best_encoder")
                        log(f"  [BEST V3 ENCODER] new best Muharaf Val CTC CER {100.0 * st['best_val_ctc_cer']:.2f}% -> {best_p}")
                history.save(str(out_dir))
                plot_pretrain_curves_v3(history, out_dir / "plots")
                model.train()

            if step % args.ckpt_every == 0:
                save_pretrain_state_v3(out_dir, model, opt, sched, scaler, st, history, ctc_vocab, enc_cfg, "periodic")
            if step % args.val_every == 0 or step % args.ckpt_every == 0:
                t_log, steps_at_log = time.time(), step

            if deadline and time.time() > deadline and not STOP["flag"]:
                STOP["flag"], STOP["reason"] = True, f"time budget {args.time_budget_hours} h reached"
            if STOP["flag"]:
                reason, done = STOP["reason"], True
                break
            if step >= args.max_steps:
                reason, done = "finished", True
                break
        else:
            st["epoch"] += 1
            st["batch_in_epoch"] = 0
            micro = 0

    finished = st["step"] >= args.max_steps
    history.save(str(out_dir))
    plot_pretrain_curves_v3(history, out_dir / "plots")
    if finished and not (out_dir / "best_encoder" / "encoder_weights.pt").is_file():
        save_best_encoder_v3(out_dir, model, ctc_vocab, st, enc_cfg, "best_encoder")
    save_pretrain_state_v3(out_dir, model, opt, sched, scaler, st, history, ctc_vocab, enc_cfg, reason or "stop")
    write_pretrain_status_v3(out_dir, st, args.max_steps, ctc_vocab, finished, reason)
    log(f"[PRETRAIN V3 STATUS] finished={finished} | step={st['step']}/{args.max_steps} | reason={reason}")
    return finished


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Encoder-only Muharaf CTC pretraining for Unified V3 (ConvNeXt-Tiny H=96).")
    ap.add_argument("--hf-dataset", default="aamijar/muharaf-public")
    ap.add_argument("--muharaf-dir", default=None, help="Optional local Muharaf directory fallback")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--stochastic-depth-prob", type=float, default=0.20)
    ap.add_argument("--max-steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--val-max-lines", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--time-budget-hours", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--precision", default="amp_fp16", choices=["amp_fp16", "fp32"])
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-pretrained-backbone", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    device = pick_device(allow_cpu=args.allow_cpu)
    if args.preflight:
        run_preflight_v3(args, device)
    else:
        train_muharaf_v3(args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
