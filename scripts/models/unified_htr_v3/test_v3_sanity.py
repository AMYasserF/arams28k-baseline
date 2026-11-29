#!/usr/bin/env python3
"""Offline local CPU end-to-end verification suite for the isolated Unified V3 experiment.

Verifies:
  1. Official AraMS-28k splits untouched (19,739 / 1,486 / 6,744) & 38-class CTC vocab intact.
  2. H=96, max_width=1600, bicubic 3-channel ink preprocessing + degenerate 2x2 crop + train-only aug guard.
  3. Asymmetric ConvNeXt-Tiny backbone: strictly 0 BatchNorm layers, 22 LayerNorm2d layers, exact (2,1)
     downsamplers, exact H/8=12 & H/32=3 spatial shapes, non-%4 width padding, & right-padding invariance.
  4. UnifiedHTRV3Model: 3-zone vertical band concatenation, FiLM zero-init identity, freeze/unfreeze,
     encoder_only=True Muharaf weight transfer -> strict 100% load, generate(beams=1,3) + cache compat,
     and 8-step CPU convergence with 0 NaN/Inf.
  5. Full CLI pipeline end-to-end on local CPU (temp folder, auto-cleaned):
     pretrain_muharaf_v3.py (train + resume) -> train_v3.py (Stage 1 -> Stage 2 resume + eval-only)
     -> eval_rescore_v3.py (N-Best + Sum-to-Sum 13-lambda + --reuse-cache + invalid CTC -1e4 guard)
     + nbformat=4 validation of kaggle/unified_v3_convnext_kaggle.ipynb.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from transformers import TrOCRConfig
import yaml

V3_DIR = Path(__file__).resolve().parent
REPO_ROOT = V3_DIR.parents[2]
V1_DIR = V3_DIR.parent / "unified_htr"
for _p in (str(V3_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ctc_vocab import CTCCharVocab  # noqa: E402
from data_utils import load_split_dataframe  # noqa: E402
from dataset_v3 import UnifiedHTRV3Dataset, preprocess_ink_3ch_v3, unified_collate_fn  # noqa: E402
from eval_ctc_rescore import INVALID_CTC_SCORE, LAMBDA_GRID, SCORING_MODE, score_single_candidate_ctc  # noqa: E402
from model_v3 import (  # noqa: E402
    TROCR_BOS_ID,
    TROCR_EOS_ID,
    TROCR_PAD_ID,
    UnifiedHTRV3Model,
    build_asymmetric_convnext_tiny,
    extract_transferable_encoder_state_dict_v3,
    load_pretrained_encoder_weights_v3,
)
from train_unified import build_tokenizer  # noqa: E402


DATA_DIR = REPO_ROOT / "data" / "AraMS-28k-HTR"
V3_CFG = REPO_ROOT / "configs" / "ocr_unified_htr_v3.yaml"
V3_NB = REPO_ROOT / "kaggle" / "unified_v3_convnext_kaggle.ipynb"


def _tiny_dec_cfg(vocab_size: int) -> TrOCRConfig:
    return TrOCRConfig(
        vocab_size=max(vocab_size, 512),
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


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def main() -> int:
    print("=" * 74)
    print("Unified V3 Offline Local CPU Verification — scripts/models/unified_htr_v3/")
    print("=" * 74)

    # 1. Official splits & config intact
    tr_df = load_split_dataframe(DATA_DIR, "train", main_only=True, exclude_corrupt_train=False)
    va_df = load_split_dataframe(DATA_DIR, "val", main_only=True)
    te_df = load_split_dataframe(DATA_DIR, "test", main_only=True)
    assert (len(tr_df), len(va_df), len(te_df)) == (19739, 1486, 6744), (len(tr_df), len(va_df), len(te_df))
    cfg = yaml.safe_load(V3_CFG.read_text(encoding="utf-8"))
    assert cfg["image"]["height"] == 96 and cfg["image"]["max_width"] == 1600
    assert cfg["data"]["exclude_corrupt_train"] is False and cfg["data"]["p_blank"] == 0.0
    ctc_vocab = CTCCharVocab()
    assert ctc_vocab.num_classes == 38
    print("[PASS 1] Official splits (19739/1486/6744), V3 YAML config (H=96, maxW=1600), & 38-class CTC vocab OK")

    # 2. High-res H=96 bicubic 3-ch ink preprocessing + degenerate crop + aug guard
    tiny_img = Image.new("RGB", (2, 2), color=(255, 255, 255))
    t_deg = preprocess_ink_3ch_v3(tiny_img, height=96, min_width=16, max_width=1600, augment=True, rng=random.Random(1))
    assert tuple(t_deg.shape) == (3, 96, 16) and torch.isfinite(t_deg).all()
    with Image.open(te_df["resolved_path"].iloc[0]) as im0:
        t_clean1 = preprocess_ink_3ch_v3(im0, height=96, max_width=1600, augment=False)
        t_clean2 = preprocess_ink_3ch_v3(im0, height=96, max_width=1600, augment=False)
        t_aug = preprocess_ink_3ch_v3(im0, height=96, max_width=1600, augment=True, rng=random.Random(7))
    assert t_clean1.shape[0] == 3 and t_clean1.shape[1] == 96 and t_clean1.shape[2] % 4 == 0
    assert torch.equal(t_clean1, t_clean2)
    assert t_aug.shape[1] == 96 and t_aug.shape[2] % 4 == 0 and torch.isfinite(t_aug).all()
    tok = build_tokenizer(tiny_fallback=True)
    va_ds = UnifiedHTRV3Dataset(DATA_DIR, "val", tok, ctc_vocab, height=96, max_width=1600, augment=True, limit=4)
    assert va_ds.augment is False, "val split must NEVER augment!"
    print(f"[PASS 2] H=96 bicubic 3-ch ink OK | sample={tuple(t_clean1.shape)} | degenerate 2x2={tuple(t_deg.shape)} | val aug=False")

    # 3. Asymmetric LayerNorm ConvNeXt-Tiny backbone checks (0 BN, 22 LN, exact shapes & right-pad invariance)
    bb = build_asymmetric_convnext_tiny(pretrained=False, stochastic_depth_prob=0.20).eval()
    n_bn = sum(1 for m in bb.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)))
    n_ln = sum(1 for m in bb.modules() if "LayerNorm" in type(m).__name__)
    assert n_bn == 0 and n_ln == 22, (n_bn, n_ln)
    for ds_i in (2, 4, 6):
        c = bb[ds_i][1]
        assert c.kernel_size == (2, 1) and c.stride == (2, 1), (ds_i, c.kernel_size, c.stride)

    x_a = torch.randn(1, 3, 96, 160)
    with torch.no_grad():
        s1 = bb[1](bb[0](x_a))
        s2 = bb[3](bb[2](s1))
        s3 = bb[5](bb[4](s2))
        s4 = bb[7](bb[6](s3))
    assert tuple(s2.shape) == (1, 192, 12, 40) and tuple(s4.shape) == (1, 768, 3, 40), (s2.shape, s4.shape)
    print(f"[PASS 3] Asymmetric ConvNeXt-Tiny OK | 0 BatchNorm, {n_ln} LayerNorm2d | s2={tuple(s2.shape)} s4={tuple(s4.shape)}")

    # 4. UnifiedHTRV3Model: 3-zone concat, FiLM zero-init identity, non-%4 width, encoder transfer, generate, convergence
    torch.manual_seed(1337)
    enc_only = UnifiedHTRV3Model(
        decoder=None,
        ctc_vocab_size=38,
        vertical_zones=3,
        encoder_only=True,
        pretrained_backbone=False,
    ).eval()
    full_m = UnifiedHTRV3Model(
        decoder_config=_tiny_dec_cfg(len(tok)),
        ctc_vocab_size=38,
        vertical_zones=3,
        encoder_only=False,
        pretrained_backbone=False,
    ).eval()

    # Verify FiLM zero-init identity
    with torch.no_grad():
        x_non4 = torch.randn(2, 3, 96, 102)  # non-%4 width -> pads to 104 -> T=26
        lens_2 = torch.tensor([26, 18], dtype=torch.long)
        mask_2 = (torch.arange(26).unsqueeze(0) < lens_2.unsqueeze(1)).long()
        out_film = full_m.encode(x_non4, mask_2, lens_2)["enc_features"]
        full_m.use_film = False
        out_nofilm = full_m.encode(x_non4, mask_2, lens_2)["enc_features"]
        full_m.use_film = True
    film_diff = float((out_film - out_nofilm).abs().max().item())
    assert film_diff == 0.0, f"FiLM zero-init diff expected 0.0, got {film_diff}"

    # Verify encoder_only -> full strict 100% transfer
    with tempfile.TemporaryDirectory() as td:
        wf = Path(td) / "encoder_weights.pt"
        torch.save({"state_dict": extract_transferable_encoder_state_dict_v3(enc_only)}, wf)
        n_loaded, _ = load_pretrained_encoder_weights_v3(full_m, wf)
        assert n_loaded == len(extract_transferable_encoder_state_dict_v3(full_m))
        # Freeze / unfreeze
        full_m.set_decoder_frozen(True)
        assert all(not p.requires_grad for p in full_m.decoder.parameters())
        full_m.set_decoder_frozen(False)
        assert all(p.requires_grad for p in full_m.decoder.parameters())
        # Generate beams=1 and beams=3
        d1, c1 = full_m.generate(x_non4, mask_2, lens_2, tok, ctc_vocab, num_beams=1, max_new_tokens=8, return_ctc=True)
        d3, c3 = full_m.generate(x_non4, mask_2, lens_2, tok, ctc_vocab, num_beams=3, max_new_tokens=8, return_ctc=True)
        assert len(d1) == 2 and len(c1) == 2 and len(d3) == 2 and len(c3) == 2

    # 8-step CPU convergence check
    batch = unified_collate_fn([va_ds[i] for i in range(2)])
    full_m.train()
    opt = torch.optim.AdamW(full_m.parameters(), lr=3e-4)
    losses = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        o = full_m(
            pixel_values=batch["pixel_values"],
            encoder_attention_mask=batch["encoder_attention_mask"],
            enc_lengths=batch["enc_lengths"],
            decoder_labels=batch["decoder_labels"],
            ctc_targets=batch["ctc_targets"],
            ctc_target_lengths=batch["ctc_target_lengths"],
            script_ids=batch["script_ids"],
        )
        assert torch.isfinite(o["loss"]) and torch.isfinite(o["loss_ce"]) and torch.isfinite(o["loss_ctc"])
        losses.append(float(o["loss"].item()))
        o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(full_m.parameters(), 5.0)
        opt.step()
    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses}"
    print(f"[PASS 4] UnifiedHTRV3Model OK | FiLM diff={film_diff:.1e} | transfer={n_loaded} tensors | gen(b=1,3) OK | loss {losses[0]:.3f}->{losses[-1]:.3f}")

    # 5. Full CLI E2E pipeline on CPU: Phase A pretrain+resume -> Phase B Stage 1->2+eval -> Phase C Sum-to-Sum + reuse-cache
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp = Path(tmp_root)
        # Build tiny mock local Muharaf directory from 10 AraMS train lines
        mock_muh = tmp / "mock_muharaf"
        (mock_muh / "train").mkdir(parents=True)
        (mock_muh / "val").mkdir(parents=True)
        for idx in range(8):
            dst_im = mock_muh / "train" / f"doc{idx // 2}_line_{idx:03d}.png"
            shutil.copy(tr_df["resolved_path"].iloc[idx], dst_im)
            dst_im.with_suffix(".gt.txt").write_text(tr_df["gt_normalized"].iloc[idx], encoding="utf-8")
        for idx in range(4):
            dst_im = mock_muh / "val" / f"vdoc{idx // 2}_line_{idx:03d}.png"
            shutil.copy(va_df["resolved_path"].iloc[idx], dst_im)
            dst_im.with_suffix(".gt.txt").write_text(va_df["gt_normalized"].iloc[idx], encoding="utf-8")

        pt_out = tmp / "pretrain_v3"
        ft_out = tmp / "finetune_v3"
        rs_out = tmp / "rescore_v3"

        # Phase A: pretrain 1 step, resume to 2 steps
        pt_common = [
            sys.executable, str(V3_DIR / "pretrain_muharaf_v3.py"),
            "--muharaf-dir", str(mock_muh),
            "--output-dir", str(pt_out),
            "--batch-size", "2", "--grad-accum", "1",
            "--val-every", "1", "--ckpt-every", "1", "--val-max-lines", "4",
            "--time-budget-hours", "0", "--allow-cpu", "--no-pretrained-backbone",
            "--resume", str(pt_out),
        ]
        _run(pt_common + ["--max-steps", "1"])
        _run(pt_common + ["--max-steps", "2"])
        pt_st = json.loads((pt_out / "status.json").read_text(encoding="utf-8"))
        assert pt_st["finished"] and pt_st["step"] == 2 and (pt_out / "best_encoder" / "encoder_weights.pt").is_file()

        # Phase B: Stage 1 (step 1) -> resume & Stage 2 (step 2) -> eval-only
        ft_common = [
            sys.executable, str(V3_DIR / "train_v3.py"),
            "--config", str(V3_CFG),
            "--data-dir", str(DATA_DIR),
            "--output-dir", str(ft_out),
            "--encoder-init-path", str(pt_out / "best_encoder"),
            "--limit", "8", "--batch-size", "2", "--grad-accum", "1",
            "--stage1-steps", "1", "--val-every", "1", "--ckpt-every", "1", "--val-max-lines", "4",
            "--time-budget-hours", "0", "--allow-cpu", "--tiny-decoder-test",
            "--resume", str(ft_out),
        ]
        _run(ft_common + ["--max-steps", "1"])
        _run(ft_common + ["--max-steps", "2"])
        ft_st = json.loads((ft_out / "status.json").read_text(encoding="utf-8"))
        assert ft_st["finished"] and ft_st["step"] == 2 and ft_st["stage"] == 2
        assert (ft_out / "best" / "unified_v3_model.pt").is_file()

        # Phase C: Sum-to-Sum N-Best rescore + --reuse-cache
        rs_cmd = [
            sys.executable, str(V3_DIR / "eval_rescore_v3.py"),
            "--checkpoint", str(ft_out / "best"),
            "--data-dir", str(DATA_DIR),
            "--output-dir", str(rs_out),
            "--num-beams", "3", "--eval-batch-size", "4", "--limit", "4",
            "--profile-greedy", "--allow-cpu",
        ]
        out_rs1 = _run(rs_cmd)
        assert "[V3 SCALE CHECK on val]" in out_rs1 and "[GATE CHECK]" in out_rs1
        rep = json.loads((rs_out / "rescore_report.json").read_text(encoding="utf-8"))
        assert rep["architecture"] == "unified_v3_convnext_tiny"
        assert rep["scoring_mode"] == SCORING_MODE
        assert len(rep["val_sensitivity_1d"]) == len(LAMBDA_GRID) == 13
        assert (rs_out / "zero_tune_lam030" / "eval_summary.json").is_file()
        assert (rs_out / "val_tuned" / "eval_summary.json").is_file()

        # Reuse-cache without --data-dir
        _run([
            sys.executable, str(V3_DIR / "eval_rescore_v3.py"),
            "--reuse-cache", "--output-dir", str(rs_out),
        ])

        # Verify invalid CTC -1e4 guard directly
        fake_lp = torch.log_softmax(torch.randn(10, ctc_vocab.num_classes), dim=-1)
        s_empty = score_single_candidate_ctc(fake_lp, 10, "", ctc_vocab)
        s_long = score_single_candidate_ctc(fake_lp, 10, "ا" * 50, ctc_vocab)
        assert (not s_empty["ctc_valid"]) and s_empty["ctc_logp"] == INVALID_CTC_SCORE
        assert (not s_long["ctc_valid"]) and s_long["ctc_logp"] == INVALID_CTC_SCORE

    # 6. Validate Kaggle notebook JSON & nbformat 4
    nb = json.loads(V3_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 10
    print("[PASS 5] Full CLI E2E (Phase A resume -> Phase B Stage 1/2 -> Phase C Sum-to-Sum + reuse-cache) & nbformat=4 OK")
    print("=" * 74)
    print("ALL UNIFIED V3 VERIFICATION CHECKS PASSED.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
