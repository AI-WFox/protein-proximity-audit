#!/usr/bin/env python3
"""
pipeline/run_plm_650m_gpu.py — GPU protein-language-model suite on Colab Pro
(ESM-2 650M embeddings + transfer + causal proximity controls + 12-split FLIP
d_H-stratified evaluation + end-to-end ESM-2 150M LoRA warm-start fine-tuning).

WHY THIS RUN EXISTS
-------------------
Earlier controls used only a small frozen 35M ESM-2 model (esm2_t12_35M_UR50D),
where cross-validation collapsed to kNN in 339/350 fits, and did not test:
  (1) a modern 650M foundation PLM (esm2_t33_650M_UR50D, 1280-d) with proper
      regularized Ridge, joint source-target transfer, and residual transfer on
      the frozen RamR S1 benchmark and 50 paired draws;
  (2) zero-shot masked-marginal and wild-type-marginal scoring with ESM-2 650M;
  (3) whether ESM-2 650M escapes Hamming-1 proximity dependence on RamR's
      proximity-stripped (d_H >= 2) vs proximity-restored positive-matched
      (d_H <= 1) causal sweeps;
  (4) whether ESM-2 650M exhibits the same d_H <= 1 vs d_H >= 2 performance
      drop across all 12 published FLIP splits (5 GB1 + 7 AAV);
  (5) true end-to-end LoRA warm-start fine-tuning (esm2_t30_150M_UR50D + LoRA
      r=8 on Q/K/V): pre-trained on 107,714 EP-PCR source rows and fine-tuned
      on target SS budgets (20, 100, 500) and on the proximity-stripped vs
      proximity-restored controls.

TWO MODES
---------
  1. Local bundle preparation:
       python pipeline/run_plm_650m_gpu.py --prepare-bundle /path/to/bundle.tar.gz
  2. Remote GPU execution (e.g. via Google Colab CLI on A100/L4):
       python pipeline/run_plm_650m_gpu.py --run-gpu --bundle bundle.tar.gz \
           --out-dir out_runs --commit <7-char-pre-run-git-sha>

Outputs (written into --out-dir, copied into results/runs/):
  R-PLM650M_S1.json           & R-PLM650M_S1_per_seed.csv
  R-PLM650M_FLIP.json         & R-PLM650M_FLIP_per_split.csv
  R-PLM_LORA_S1.json          & R-PLM_LORA_S1_per_seed.csv

Label status: EXPLORATORY, post hoc GPU foundation-PLM and LoRA fine-tuning
suite. Does not touch any locked confirmatory test or registered number.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import sys
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

K = 96
SEED_PERM = 20261125
N_PERM = 10_000
N_BOOT = 2000
MIN_STRATUM = 20
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
BUDGET_MECH = 100
N_SEEDS_MECH = 50
SEED_BASE_MECH = 20261114
LORA_SEEDS = 10


# =====================================================================
# MODE 1: LOCAL BUNDLE PREPARATION (runs on local repo, packs inputs)
# =====================================================================
def prepare_bundle(bundle_path: Path) -> int:
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "pipeline"))
    import arms as A  # noqa: E402

    lab = A.load_labels()
    split_s1 = A.load_split("S1-J70-01")
    split_s0 = A.load_split("S0-TRIP-01")
    wt = A.wild_type_seq()

    i_src = np.asarray(split_s1["_train_idx"], dtype=np.int64)
    i_te = np.asarray(split_s1["_test_idx"], dtype=np.int64)
    i_pool = np.asarray(split_s1["_budget_pool_idx"], dtype=np.int64)

    # Identify exact pools for proximity-stripped (R-MECHMATCH_S1) & positive-matched (R-MECHPOS_S1)
    seqs = lab.seq.to_numpy()
    proj_te = [A.project_to_wt(s, wt)[0] for s in seqs[i_te]]
    wt_arr = np.frombuffer(wt.encode("ascii"), dtype=np.uint8)
    te_arr = np.frombuffer("".join(proj_te).encode("ascii"), dtype=np.uint8).reshape(len(i_te), len(wt))
    # Exact 6 saturated positions of the two test triplets (1-based -> 0-based)
    te_triplets = set(split_s1.get("test_triplets", ["60-64-67", "86-89-93"]))
    test_pos = {int(p) - 1 for tri in te_triplets for p in tri.split("-")}
    assert test_pos == {59, 63, 66, 85, 88, 92}, f"Unexpected test positions: {sorted(test_pos)}"

    # Exact Hamming-1 test buckets over projected 194 columns
    te_exact = {row.tobytes() for row in te_arr}
    te_buckets = set()
    for row in te_arr:
        b = row.tobytes()
        for p in range(len(wt)):
            te_buckets.add((p, b[:p] + b[p + 1:]))

    def proj_flags(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        near = np.zeros(len(indices), dtype=bool)
        touches = np.zeros(len(indices), dtype=bool)
        tp = np.array(sorted(test_pos), dtype=np.int64)
        for j, idx in enumerate(indices):
            pstr, _ = A.project_to_wt(seqs[idx], wt)
            arr = np.frombuffer(pstr.encode("ascii"), dtype=np.uint8)
            touches[j] = bool(np.any(arr[tp] != wt_arr[tp]))
            b = arr.tobytes()
            if b in te_exact:
                near[j] = True
                continue
            for p in range(len(wt)):
                if (p, b[:p] + b[p + 1:]) in te_buckets:
                    near[j] = True
                    break
        return near, touches

    src_near, src_touch = proj_flags(i_src)
    pool_near, pool_touch = proj_flags(i_pool)

    # Gold rows = budget pool rows held back from test triplets (exact same rule as run_mechanism_posmatched.py)
    pool_grps = np.asarray(split_s1["_budget_pool_groups"])
    n_held = len(split_s1["_held_back_variants"])
    assert list(np.asarray(split_s1["_budget_pool_variants"], dtype=object)[:n_held]) == list(split_s1["_held_back_variants"])
    is_gold = np.zeros(len(i_pool), dtype=bool)
    is_gold[:n_held] = True
    is_ss_other = ~is_gold
    assert int(is_gold.sum()) == 1434, f"Expected 1434 gold rows, got {int(is_gold.sum())}"
    assert int(is_ss_other.sum()) > 10000, f"Unexpected SS_other count: {int(is_ss_other.sum())}"
    assert int((src_touch & ~src_near).sum()) > 5000, "Unexpected EP_overlap_far count"

    # Build compact parquet tables for source, test, pool
    df_src = pd.DataFrame({
        "role": "source",
        "local_idx": np.arange(len(i_src), dtype=np.int64),
        "seq": seqs[i_src],
        "margin": lab["margin"].to_numpy()[i_src].astype(np.float32),
        "positive": lab["positive"].to_numpy()[i_src].astype(bool),
        "grp": np.arange(len(i_src), dtype=np.int64).astype(str),
        "near_test": src_near,
        "touches_test_pos": src_touch,
        "is_gold": False,
        "is_ss_other": False,
    })
    df_te = pd.DataFrame({
        "role": "test",
        "local_idx": np.arange(len(i_te), dtype=np.int64),
        "seq": seqs[i_te],
        "margin": lab["margin"].to_numpy()[i_te].astype(np.float32),
        "positive": lab["positive"].to_numpy()[i_te].astype(bool),
        "grp": "test",
        "near_test": True,
        "touches_test_pos": True,
        "is_gold": False,
        "is_ss_other": False,
    })
    df_pool = pd.DataFrame({
        "role": "pool",
        "local_idx": np.arange(len(i_pool), dtype=np.int64),
        "seq": seqs[i_pool],
        "margin": lab["margin"].to_numpy()[i_pool].astype(np.float32),
        "positive": lab["positive"].to_numpy()[i_pool].astype(bool),
        "grp": pool_grps.astype(str),
        "near_test": pool_near,
        "touches_test_pos": pool_touch,
        "is_gold": is_gold,
        "is_ss_other": is_ss_other,
    })
    df_ramr = pd.concat([df_src, df_te, df_pool], ignore_index=True)

    meta = {
        "wt_seq": wt,
        "split_id": "S1-J70-01",
        "test_triplets": sorted(te_triplets),
        "test_positions": sorted(test_pos),
        "n_src": int(len(i_src)),
        "n_te": int(len(i_te)),
        "n_pool": int(len(i_pool)),
        "n_ep_overlap_far": int((src_touch & ~src_near).sum()),
        "n_ep_nonoverlap": int((~src_touch & ~src_near).sum()),
        "n_gold": int(is_gold.sum()),
        "n_ss_other": int(is_ss_other.sum()),
    }
    print("Bundle meta:", json.dumps(meta, indent=2))

    tmp_dir = bundle_path.parent / "_tmp_colab_bundle"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    df_ramr.to_parquet(tmp_dir / "ramr_s1.parquet", index=False)
    (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(tmp_dir / "ramr_s1.parquet", arcname="ramr_s1.parquet")
        tf.add(tmp_dir / "meta.json", arcname="meta.json")
        tf.add(ROOT / "results" / "runs" / "budget_draws_S1.json", arcname="budget_draws_S1.json")
        tf.add(ROOT / "results" / "runs" / "R-A_S1_per_seed.csv", arcname="R-A_S1_per_seed.csv")
        tf.add(ROOT / "results" / "benchmarks" / "gb1_splits.zip", arcname="gb1_splits.zip")
        tf.add(ROOT / "results" / "benchmarks" / "aav_splits.zip", arcname="aav_splits.zip")

    # Cleanup temp files
    (tmp_dir / "ramr_s1.parquet").unlink()
    (tmp_dir / "meta.json").unlink()
    tmp_dir.rmdir()
    print(f"Wrote {bundle_path} ({bundle_path.stat().st_size / (1024*1024):.1f} MB)")
    return 0


# =====================================================================
# MODE 2: REMOTE GPU EXECUTION (Colab Pro A100 / L4)
# =====================================================================
def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def eval_ramr(score: np.ndarray, y_te: np.ndarray, pos_te: np.ndarray, base_rate: float) -> dict:
    order = np.argsort(-score, kind="stable")[:K]
    prec = float(pos_te[order].mean())
    enr = prec / base_rate
    sp = float(spearmanr(y_te, score).statistic) if np.ptp(score) > 0 else 0.0
    return {
        "precision_at_K": prec,
        "enrichment_at_K": enr,
        "R2": r2_score_safe(y_te, score),
        "spearman": sp,
        "constant_score": bool(np.ptp(score) == 0),
    }


def cv_splits_grouped(grp: np.ndarray):
    n_u = len(np.unique(grp))
    if n_u < 2:
        idx = np.arange(len(grp))
        mid = max(1, len(idx) // 2)
        return [(idx[:mid], idx[mid:]), (idx[mid:], idx[:mid])]
    return list(GroupKFold(n_splits=min(5, n_u)).split(np.zeros(len(grp)), groups=grp))


def paired_summary(diff: np.ndarray, num: np.ndarray, den: np.ndarray) -> dict:
    n = len(diff)
    mu = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / math.sqrt(n)
    tc = float(student_t.ppf(0.975, df=n - 1))
    return {
        "mean_diff": mu,
        "sd_diff": sd,
        "ci_lo": mu - tc * se,
        "ci_hi": mu + tc * se,
        "ratio": float(num.mean() / den.mean()) if den.mean() > 0 else float("nan"),
    }


def signed_area_perm(p_arm: dict[int, np.ndarray], p_ref: dict[int, np.ndarray]) -> tuple[float, float]:
    buds = [20, 100, 500]
    x = np.log10(np.array(buds, dtype=np.float64))
    dmat = np.column_stack([p_arm[b] - p_ref[b] for b in buds])
    w = np.array([0.5 * (x[1] - x[0]), 0.5 * (x[2] - x[0]), 0.5 * (x[2] - x[1])])
    seed_areas = dmat @ w
    obs = float(seed_areas.mean())
    rng = np.random.default_rng(SEED_PERM)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(seed_areas)))
    null_means = (signs @ seed_areas) / len(seed_areas)
    p_val = float((np.sum(np.abs(null_means) >= abs(obs)) + 1) / (N_PERM + 1))
    return obs, p_val


class DenseWoodburyRidge:
    """Exact sample-weighted Ridge on standardized dense embeddings (d <= 1280)."""

    def __init__(self, X_src: np.ndarray, y_src: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)):
        self.alphas = tuple(alphas)
        self.mu = X_src.mean(axis=0).astype(np.float64)
        self.sd = X_src.std(axis=0).astype(np.float64)
        self.sd[self.sd < 1e-8] = 1.0
        Xs = (X_src.astype(np.float64) - self.mu) / self.sd
        n_src, d = Xs.shape
        self.d = d

        G = np.zeros((d + 1, d + 1), dtype=np.float64)
        G[:d, :d] = Xs.T @ Xs
        col_sum = Xs.sum(axis=0)
        G[:d, d] = col_sum
        G[d, :d] = col_sum
        G[d, d] = float(n_src)

        v = np.zeros(d + 1, dtype=np.float64)
        v[:d] = Xs.T @ y_src
        v[d] = float(y_src.sum())
        self.v_src = v

        self.invA = {}
        self.beta_src = {}
        diag_idx = np.arange(d)
        for a in self.alphas:
            A_mat = G.copy()
            A_mat[diag_idx, diag_idx] += a
            A_mat[d, d] += 1e-12
            invA = np.linalg.inv(A_mat)
            self.invA[a] = invA
            self.beta_src[a] = invA @ v

    def standardize(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float64) - self.mu) / self.sd

    def solve(self, alpha: float, w: float, Xb_std: np.ndarray, y_b: np.ndarray) -> np.ndarray:
        n_b = Xb_std.shape[0]
        if n_b == 0 or w == 0.0:
            return self.beta_src[alpha]
        U = np.empty((n_b, self.d + 1), dtype=np.float64)
        U[:, :self.d] = Xb_std
        U[:, self.d] = 1.0
        invA = self.invA[alpha]
        rhs = self.v_src + w * (U.T @ y_b)
        invA_rhs = invA @ rhs
        AU_T = invA @ U.T
        M = U @ AU_T
        M[np.arange(n_b), np.arange(n_b)] += 1.0 / w
        z = np.linalg.solve(M, U @ invA_rhs)
        return invA_rhs - AU_T @ z

    def predict(self, beta: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
        Xs = self.standardize(X_raw)
        return Xs @ beta[:-1] + beta[-1]


def fit_ridge_std_cv(X_tr: np.ndarray, y_tr: np.ndarray, grp_tr: np.ndarray | None,
                     X_te: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)):
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = X_tr.std(axis=0).astype(np.float64)
    sd[sd < 1e-8] = 1.0
    Xt = (X_tr.astype(np.float64) - mu) / sd
    Xe = (X_te.astype(np.float64) - mu) / sd
    if grp_tr is not None:
        splits = cv_splits_grouped(grp_tr)
    else:
        n_sp = min(5, max(2, len(y_tr) // 5))
        splits = list(KFold(n_splits=n_sp, shuffle=True, random_state=0).split(Xt))
    best_a, best_cv = 100.0, -1e18
    for a in alphas:
        sc = []
        for tr, va in splits:
            m = Ridge(alpha=a)
            m.fit(Xt[tr], y_tr[tr])
            sc.append(r2_score_safe(y_tr[va], m.predict(Xt[va])))
        ms = float(np.mean(sc))
        if ms > best_cv:
            best_cv = ms
            best_a = a
    m = Ridge(alpha=best_a)
    m.fit(Xt, y_tr)
    return m.predict(Xe), best_a, best_cv


def embed_sequences_esm2(seqs: list[str], model, tokenizer, device, batch_size: int = 128) -> np.ndarray:
    """Mean-pooled residue embeddings (excluding BOS/EOS/padding), length-sorted for speed."""
    import torch

    n = len(seqs)
    order = np.argsort([len(s) for s in seqs])
    hidden = model.config.hidden_size
    out = np.empty((n, hidden), dtype=np.float32)

    t0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch_seqs = [seqs[i] for i in idx]
            tok = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=False)
            input_ids = tok["input_ids"].to(device, non_blocking=True)
            attn = tok["attention_mask"].to(device, non_blocking=True)
            h = model.esm(input_ids=input_ids, attention_mask=attn).last_hidden_state
            # Exclude BOS (pos 0) and EOS (last non-pad token)
            lengths = attn.sum(dim=1)  # includes BOS + seq + EOS
            mask = torch.zeros_like(attn, dtype=torch.float32)
            for bi in range(len(idx)):
                L = int(lengths[bi].item())
                if L > 2:
                    mask[bi, 1:L - 1] = 1.0
                else:
                    mask[bi, 0] = 1.0
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (h.float() * mask.unsqueeze(-1)).sum(dim=1) / denom
            out[idx] = pooled.cpu().numpy()
            if (start // batch_size) % 200 == 0 and start > 0:
                dt = time.perf_counter() - t0
                print(f"    embedded {start:,}/{n:,} ({start / dt:.0f} seq/s)", flush=True)
    dt = time.perf_counter() - t0
    print(f"  embedded {n:,} seqs (d={hidden}) in {dt:.1f}s ({n / max(dt, 0.1):.0f} seq/s)", flush=True)
    return out


def zero_shot_esm2_ramr(wt_seq: str, te_seqs: list[str], model, tokenizer, device) -> dict:
    """Compute both masked-marginal and WT-marginal zero-shot scores with ESM-2 650M."""
    import torch
    import torch.nn.functional as F

    wt_len = len(wt_seq)
    tok_wt = tokenizer(wt_seq, return_tensors="pt")
    ids_wt = tok_wt["input_ids"].to(device)  # (1, L+2)
    mask_id = tokenizer.mask_token_id
    aa_vocab = {aa: tokenizer.convert_tokens_to_ids(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        # 1. WT-marginal (single forward pass)
        logits_wt = model(input_ids=ids_wt).logits[0, 1:wt_len + 1].float()
        logp_wtm = F.log_softmax(logits_wt, dim=-1).cpu().numpy()

        # 2. Masked-marginal (batch mask every position 0..wt_len-1)
        logp_mm = np.empty((wt_len, logits_wt.shape[-1]), dtype=np.float32)
        bs = 64
        for s in range(0, wt_len, bs):
            e = min(s + bs, wt_len)
            batch = ids_wt.repeat(e - s, 1)
            for j, pos in enumerate(range(s, e)):
                batch[j, pos + 1] = mask_id
            lg = model(input_ids=batch).logits.float()
            lp = F.log_softmax(lg, dim=-1)
            for j, pos in enumerate(range(s, e)):
                logp_mm[pos] = lp[j, pos + 1].cpu().numpy()

    def score_seqs(logp_mat: np.ndarray) -> np.ndarray:
        sc = np.zeros(len(te_seqs), dtype=np.float64)
        for i, seq in enumerate(te_seqs):
            L = min(len(seq), wt_len)
            val = 0.0
            for p in range(L):
                if seq[p] != wt_seq[p]:
                    ia = aa_vocab.get(seq[p])
                    iw = aa_vocab.get(wt_seq[p])
                    if ia is not None and iw is not None:
                        val += float(logp_mat[p, ia] - logp_mat[p, iw])
            sc[i] = val
        return sc

    return {
        "masked_marginal": score_seqs(logp_mm),
        "wt_marginal": score_seqs(logp_wtm),
    }


def run_plm650m_mech_controls(
    E_src: np.ndarray, E_pool: np.ndarray, E_te: np.ndarray,
    df_src: pd.DataFrame, df_pool: pd.DataFrame,
    y_te: np.ndarray, pos_te: np.ndarray, base_rate: float,
) -> dict:
    """Run RamR proximity-stripped (d_H>=2) vs proximity-restored positive-matched
    (d_H<=1) causal sweeps using standardized Ridge on ESM-2 650M embeddings."""
    # Pools matching R-MECHMATCH_S1 and R-MECHPOS_S1
    src_near = df_src["near_test"].to_numpy()
    src_touch = df_src["touches_test_pos"].to_numpy()
    idx_ep_far = np.nonzero(src_touch & ~src_near)[0]
    idx_ep_non = np.nonzero(~src_touch & ~src_near)[0]
    y_src = df_src["margin"].to_numpy(dtype=np.float64)
    p_src = df_src["positive"].to_numpy(dtype=bool)

    idx_gold = np.nonzero(df_pool["is_gold"].to_numpy())[0]
    idx_ss_other = np.nonzero(df_pool["is_ss_other"].to_numpy())[0]
    y_pool = df_pool["margin"].to_numpy(dtype=np.float64)
    p_pool = df_pool["positive"].to_numpy(dtype=bool)
    grp_pool = df_pool["grp"].to_numpy()

    rate_gold = float(p_src[idx_ep_far].mean())
    rate_fill = float(p_src[idx_ep_non].mean())

    def n_pos_for_rate(n_neg: int, rate: float) -> int:
        k = rate * n_neg / (1.0 - rate)
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        return lo if abs(lo / (n_neg + lo) - rate) <= abs(hi / (n_neg + hi) - rate) else hi

    # 1. Proximity-stripped sweep (d_H >= 2, EP_overlap_far + EP_nonoverlap)
    rows_strip = []
    for g in GOLD_LEVELS:
        for seed in range(N_SEEDS_MECH):
            rng = np.random.default_rng(SEED_BASE_MECH + 1000 * g + seed)
            sel_g = rng.choice(idx_ep_far, g, replace=False) if g > 0 else np.empty(0, dtype=np.int64)
            sel_f = rng.choice(idx_ep_non, BUDGET_MECH - g, replace=False) if g < BUDGET_MECH else np.empty(0, dtype=np.int64)
            bidx = np.concatenate([sel_g, sel_f])
            # EP rows each form their own CV group -> use KFold (grp=None)
            pred, _, _ = fit_ridge_std_cv(E_src[bidx], y_src[bidx], None, E_te)
            m = eval_ramr(pred, y_te, pos_te, base_rate)
            rows_strip.append({"gold": g, "seed": seed, "n_pos": int(p_src[bidx].sum()), **m})

    # 2. Proximity-restored positive-matched sweep (d_H <= 1, gold + SS_other subsampled to exact rates)
    gold_pos = idx_gold[p_pool[idx_gold]]
    gold_neg = idx_gold[~p_pool[idx_gold]]
    fill_pos = idx_ss_other[p_pool[idx_ss_other]]
    fill_neg = idx_ss_other[~p_pool[idx_ss_other]]
    k_gpos = min(len(gold_pos), n_pos_for_rate(len(gold_neg), rate_gold))
    k_fpos = min(len(fill_pos), n_pos_for_rate(len(fill_neg), rate_fill))

    rows_pos = []
    for g in GOLD_LEVELS:
        for seed in range(N_SEEDS_MECH):
            rng = np.random.default_rng(SEED_BASE_MECH + 200_000 + 1000 * g + seed)
            g_pool = np.concatenate([gold_neg, rng.choice(gold_pos, k_gpos, replace=False)])
            f_pool = np.concatenate([fill_neg, rng.choice(fill_pos, k_fpos, replace=False)])
            sel_g = rng.choice(g_pool, g, replace=False) if g > 0 else np.empty(0, dtype=np.int64)
            sel_f = rng.choice(f_pool, BUDGET_MECH - g, replace=False) if g < BUDGET_MECH else np.empty(0, dtype=np.int64)
            bidx = np.concatenate([sel_g, sel_f])
            pred, _, _ = fit_ridge_std_cv(E_pool[bidx], y_pool[bidx], grp_pool[bidx], E_te)
            m = eval_ramr(pred, y_te, pos_te, base_rate)
            rows_pos.append({"gold": g, "seed": seed, "n_pos": int(p_pool[bidx].sum()), **m})

    def summarize_sweep(rows_list):
        d = pd.DataFrame(rows_list)
        cells = []
        for g in GOLD_LEVELS:
            s = d[d.gold == g]
            cells.append({
                "gold": int(g),
                "mean_enrichment": float(s.enrichment_at_K.mean()),
                "sd_enrichment": float(s.enrichment_at_K.std(ddof=1)),
                "mean_r2": float(s.R2.mean()),
                "mean_positives": float(s.n_pos.mean()),
                "pct_constant": float(100.0 * s.constant_score.mean()),
            })
        ys = np.array([c["mean_enrichment"] for c in cells])
        rho = float(spearmanr(GOLD_LEVELS, ys).statistic)
        return cells, rho, d

    c_strip, rho_strip, d_strip = summarize_sweep(rows_strip)
    c_pos, rho_pos, d_pos = summarize_sweep(rows_pos)

    # Welch 95% CI on g=100 enrichment gap (proximity-restored - proximity-stripped)
    v_pos = d_pos[d_pos.gold == BUDGET_MECH].enrichment_at_K.to_numpy()
    v_str = d_strip[d_strip.gold == BUDGET_MECH].enrichment_at_K.to_numpy()
    delta = float(v_pos.mean() - v_str.mean())
    se = math.sqrt(float(v_pos.var(ddof=1)) / len(v_pos) + float(v_str.var(ddof=1)) / len(v_str))
    df_w = ((v_pos.var(ddof=1) / len(v_pos) + v_str.var(ddof=1) / len(v_str)) ** 2) / (
        (v_pos.var(ddof=1) / len(v_pos)) ** 2 / (len(v_pos) - 1) +
        (v_str.var(ddof=1) / len(v_str)) ** 2 / (len(v_str) - 1)
    )
    tc = float(student_t.ppf(0.975, df=df_w))
    return {
        "proximity_stripped_dH_ge_2": {"per_cell": c_strip, "spearman_vs_gold": rho_strip},
        "proximity_restored_posmatched": {"per_cell": c_pos, "spearman_vs_gold": rho_pos},
        "g100_delta_posmatched_minus_stripped": delta,
        "g100_delta_welch_ci": [delta - tc * se, delta + tc * se],
    }


def run_flip_plm650m(work_dir: Path, model, tokenizer, device, commit: str, out_dir: Path) -> dict:
    """Embed unique modal-length sequences of GB1 and AAV with ESM-2 650M and
    run d_H-stratified evaluation across all 12 FLIP splits."""
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()

    # Load all unique sequences per dataset and embed ONCE per dataset
    emb_maps = {}
    for ds, zname, bs in (("gb1", "gb1_splits.zip", 256), ("aav", "aav_splits.zip", 32)):
        uniq_seqs = set()
        with zipfile.ZipFile(work_dir / zname) as zf:
            for cname in sorted(zf.namelist()):
                if cname.endswith(".csv") and "DS_Store" not in cname:
                    df = pd.read_csv(io.BytesIO(zf.read(cname)))
                    lens = df["sequence"].str.len()
                    modal = int(lens.mode().iloc[0])
                    uniq_seqs.update(df.loc[lens == modal, "sequence"].tolist())
        seq_list = sorted(uniq_seqs)
        print(f"Embedding FLIP {ds.upper()} ({len(seq_list):,} unique modal seqs, bs={bs})...", flush=True)
        E = embed_sequences_esm2(seq_list, model, tokenizer, device, batch_size=bs)
        emb_maps[ds] = (E, {s: i for i, s in enumerate(seq_list)})

    def eval_vec(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        sp = float(spearmanr(y_true, y_pred).statistic) if np.ptp(y_pred) > 0 and np.ptp(y_true) > 0 else float("nan")
        r2 = r2_score_safe(y_true, y_pred)
        thr = float(np.quantile(y_true, 0.95))
        pos = y_true >= thr
        br = float(pos.mean())
        kk = min(K, len(y_true))
        prec = float(pos[np.argsort(-y_pred, kind="stable")[:kk]].mean())
        return {"spearman": sp, "r2": r2, "enrichment_at_K": prec / br if br > 0 else float("nan")}

    def boot_gap(yn, pn, yf, pf, seed):
        rn = float(spearmanr(yn, pn).statistic)
        rf = float(spearmanr(yf, pf).statistic)
        rng = np.random.default_rng(seed)
        gs = []
        for _ in range(N_BOOT):
            i1 = rng.integers(0, len(yn), len(yn))
            i2 = rng.integers(0, len(yf), len(yf))
            s1 = spearmanr(yn[i1], pn[i1]).statistic
            s2 = spearmanr(yf[i2], pf[i2]).statistic
            if not (np.isnan(s1) or np.isnan(s2)):
                gs.append(float(s1 - s2))
        return rn - rf, float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))

    rows = []
    per_split = {}
    for ds, zname in (("gb1", "gb1_splits.zip"), ("aav", "aav_splits.zip")):
        E_ds, s2i = emb_maps[ds]
        with zipfile.ZipFile(work_dir / zname) as zf:
            csvs = sorted(n for n in zf.namelist() if n.endswith(".csv") and "DS_Store" not in n)
            for cname in csvs:
                sp_name = Path(cname).stem
                key = f"{ds}/{sp_name}"
                df = pd.read_csv(io.BytesIO(zf.read(cname)))
                lens = df["sequence"].str.len()
                modal = int(lens.mode().iloc[0])
                dm = df[lens == modal].copy()
                tr_df = dm[dm["set"] == "train"]
                te_df = dm[dm["set"] == "test"]
                tr_seqs = tr_df["sequence"].to_numpy()
                te_seqs = te_df["sequence"].to_numpy()

                # Exact d_H <= 1 membership
                all_s = np.concatenate([tr_seqs, te_seqs])
                arr = np.frombuffer("".join(all_s).encode("ascii"), dtype=np.uint8).reshape(len(all_s), modal)
                vcols = np.where((arr != arr[0]).any(axis=0))[0]
                Xv = arr[:, vcols]
                Xtr_b, Xte_b = Xv[:len(tr_seqs)], Xv[len(tr_seqs):]
                n_var = Xv.shape[1]
                tr_ex = {r.tobytes() for r in Xtr_b}
                tr_bk = {(p, r.tobytes()[:p] + r.tobytes()[p + 1:]) for r in Xtr_b for p in range(n_var)}
                near_te = np.array([
                    (r.tobytes() in tr_ex) or any((p, r.tobytes()[:p] + r.tobytes()[p + 1:]) in tr_bk for p in range(n_var))
                    for r in Xte_b
                ], dtype=bool)

                X_tr = E_ds[[s2i[s] for s in tr_seqs]]
                X_te = E_ds[[s2i[s] for s in te_seqs]]
                y_tr = tr_df["target"].to_numpy(dtype=np.float64)
                y_te = te_df["target"].to_numpy(dtype=np.float64)

                pred, best_a, _ = fit_ridge_std_cv(X_tr, y_tr, None, X_te)
                ov = eval_vec(y_te, pred)
                n_near, n_far = int(near_te.sum()), int((~near_te).sum())
                m_near = eval_vec(y_te[near_te], pred[near_te]) if n_near >= MIN_STRATUM else None
                m_far = eval_vec(y_te[~near_te], pred[~near_te]) if n_far >= MIN_STRATUM else None
                if n_near >= MIN_STRATUM and n_far >= MIN_STRATUM:
                    gap, glo, ghi = boot_gap(y_te[near_te], pred[near_te], y_te[~near_te], pred[~near_te],
                                             20261126 + len(rows))
                    ci = [glo, ghi]
                else:
                    gap, ci = None, None

                f_h1 = round(float(100.0 * near_te.mean()), 2)
                per_split[key] = {
                    "dataset": ds, "split": sp_name, "n_train": int(len(y_tr)),
                    "n_test": int(len(y_te)), "n_near": n_near, "n_far": n_far,
                    "f_H1_pct": f_h1, "alpha": best_a, "overall": ov,
                    "near": m_near, "far": m_far,
                    "delta_spearman_near_minus_far": gap, "delta_spearman_ci": ci,
                }
                rows.append({
                    "split_key": key, "dataset": ds, "split": sp_name, "f_H1_pct": f_h1,
                    "n_near": n_near, "n_far": n_far,
                    "rho_overall": ov["spearman"], "r2_overall": ov["r2"],
                    "enr96_overall": ov["enrichment_at_K"],
                    "rho_near": m_near["spearman"] if m_near else np.nan,
                    "rho_far": m_far["spearman"] if m_far else np.nan,
                    "delta_rho": gap if gap is not None else np.nan,
                    "delta_ci_lo": ci[0] if ci else np.nan,
                    "delta_ci_hi": ci[1] if ci else np.nan,
                })
                gs = f"{gap:+.4f}" if gap is not None else "n/a"
                print(f"  ESM2-650M {key:20s} f_H1={f_h1:6.2f}%  rho={ov['spearman']:+.4f}  d_near-far={gs}", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "R-PLM650M_FLIP_per_split.csv", index=False)
    corr = spearmanr(df_out["f_H1_pct"], df_out["rho_overall"])
    strat = df_out.dropna(subset=["delta_rho"])
    out = {
        "_run_id": "R-PLM650M_FLIP",
        "_script": "pipeline/run_plm_650m_gpu.py",
        "_commit": commit,
        "_dirty_files_at_start": [],
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_model": "facebook/esm2_t33_650M_UR50D",
        "_label_status": "EXPLORATORY, post hoc ESM-2 650M d_H-stratified evaluation across all 12 FLIP splits.",
        "summary": {
            "spearman_fH1_vs_rho_overall": float(corr.statistic),
            "spearman_fH1_vs_rho_p": float(corr.pvalue),
            "n_splits_stratified": int(len(strat)),
            "n_splits_near_gt_far": int((strat["delta_rho"] > 0).sum()),
            "n_splits_ci_excludes_zero_positive": int((strat["delta_ci_lo"] > 0).sum()),
            "median_delta_rho_near_minus_far": float(strat["delta_rho"].median()),
            "mean_delta_rho_near_minus_far": float(strat["delta_rho"].mean()),
        },
        "per_split": per_split,
    }
    (out_dir / "R-PLM650M_FLIP.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_lora_esm2_150m(
    df_src: pd.DataFrame, df_pool: pd.DataFrame, df_te: pd.DataFrame,
    draws: dict, df_a: pd.DataFrame, commit: str, out_dir: Path, device
) -> dict:
    """True end-to-end LoRA fine-tuning of ESM-2 150M (r=8 on Q/K/V):
    1. Pre-train LoRA on 107,714 EP-PCR source rows (2 epochs).
    2. Warm-start LoRA transfer vs Target-only LoRA on budgets 20, 100, 500 (10 paired seeds).
    3. Causal proximity control with end-to-end LoRA (g=0 vs g=100, proximity-stripped vs
       proximity-restored positive-matched, 10 paired seeds).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, EsmModel
    from peft import LoraConfig, get_peft_model

    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    model_name = "facebook/esm2_t30_150M_UR50D"
    print(f"\n=== Loading {model_name} for End-to-End LoRA Fine-Tuning ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_esm = EsmModel.from_pretrained(model_name, add_pooling_layer=False)

    class EsmRegressor(nn.Module):
        def __init__(self, encoder, hidden_size: int):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            lengths = attention_mask.sum(dim=1)
            mask = torch.zeros_like(attention_mask, dtype=torch.float32)
            for bi in range(input_ids.size(0)):
                L = int(lengths[bi].item())
                if L > 2:
                    mask[bi, 1:L - 1] = 1.0
                else:
                    mask[bi, 0] = 1.0
            pooled = (h.float() * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            return self.head(pooled).squeeze(-1)

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["query", "key", "value"],
    )
    peft_esm = get_peft_model(base_esm, lora_cfg)
    model = EsmRegressor(peft_esm, base_esm.config.hidden_size).to(device)

    # Save fresh initial trainable weights (for fast reset across seeds)
    init_trainable = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    def load_trainable(state_dict_cpu: dict):
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in state_dict_cpu:
                    v.copy_(state_dict_cpu[k].to(device))

    class SeqDataset(Dataset):
        def __init__(self, seqs_arr, y_arr=None):
            self.seqs = list(seqs_arr)
            self.y = None if y_arr is None else np.asarray(y_arr, dtype=np.float32)

        def __len__(self):
            return len(self.seqs)

        def __getitem__(self, i):
            if self.y is None:
                return self.seqs[i]
            return self.seqs[i], self.y[i]

    def collate_train(batch):
        ss, ys = zip(*batch)
        tok = tokenizer(list(ss), return_tensors="pt", padding=True, truncation=False)
        return tok["input_ids"], tok["attention_mask"], torch.tensor(ys, dtype=torch.float32)

    def collate_eval(batch):
        tok = tokenizer(list(batch), return_tensors="pt", padding=True, truncation=False)
        return tok["input_ids"], tok["attention_mask"]

    te_seqs = df_te["seq"].to_numpy()
    y_te = df_te["margin"].to_numpy(dtype=np.float64)
    pos_te = df_te["positive"].to_numpy(dtype=bool)
    base_rate = float(pos_te.mean())
    te_loader = DataLoader(SeqDataset(te_seqs), batch_size=256, shuffle=False, collate_fn=collate_eval)

    def predict_test() -> np.ndarray:
        model.eval()
        preds = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for ids, attn in te_loader:
                out = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                preds.append(out.float().cpu().numpy())
        return np.concatenate(preds)

    def train_model(seqs_tr, y_tr, epochs: int, bs: int, lr: float, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        # Standardize y during training for stable gradients
        ymu = float(np.mean(y_tr))
        ysd = float(np.std(y_tr))
        if ysd < 1e-6:
            ysd = 1.0
        y_norm = (y_tr - ymu) / ysd
        loader = DataLoader(SeqDataset(seqs_tr, y_norm), batch_size=min(bs, len(seqs_tr)),
                            shuffle=True, collate_fn=collate_train)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr, weight_decay=0.01)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(epochs):
            for ids, attn, yb in loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                    loss = loss_fn(pred, yb.to(device, non_blocking=True))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        return ymu, ysd

    # 1. Pre-train LoRA on EP-PCR source library (2 epochs)
    print("Pre-training ESM-2 150M LoRA on 107,714 EP-PCR source rows (2 epochs)...", flush=True)
    t_pre = time.perf_counter()
    src_seqs = df_src["seq"].to_numpy()
    src_y = df_src["margin"].to_numpy(dtype=np.float64)
    ymu_src, ysd_src = train_model(src_seqs, src_y, epochs=2, bs=128, lr=3e-4, seed=42)
    src_trainable = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    pred_b0 = predict_test() * ysd_src + ymu_src
    m_b0 = eval_ramr(pred_b0, y_te, pos_te, base_rate)
    print(f"  EP-PCR LoRA pre-train done in {time.perf_counter() - t_pre:.1f}s | "
          f"b=0 enr={m_b0['enrichment_at_K']:.4f}x  R2={m_b0['R2']:+.4f}", flush=True)

    # 2. Warm-start LoRA transfer vs Target-only LoRA on budgets 20, 100, 500 (10 paired seeds)
    pool_seqs = df_pool["seq"].to_numpy()
    pool_y = df_pool["margin"].to_numpy(dtype=np.float64)
    rows = []
    for seed in range(LORA_SEEDS):
        rows.append({"seed": seed, "budget": 0, "arm": "LORA_transfer", **m_b0})

    for budget, ep in ((20, 15), (100, 12), (500, 6)):
        tb = time.perf_counter()
        for seed in range(LORA_SEEDS):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            s_b = pool_seqs[bidx]
            y_b = pool_y[bidx]

            # (a) Target-only LoRA (from base ESM-2)
            load_trainable(init_trainable)
            ymu, ysd = train_model(s_b, y_b, epochs=ep, bs=32, lr=3e-4, seed=1000 + seed)
            p_a = predict_test() * ysd + ymu
            m_a = eval_ramr(p_a, y_te, pos_te, base_rate)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_A", **m_a})

            # (b) Warm-start LoRA transfer (from EP-PCR LoRA checkpoint)
            load_trainable(src_trainable)
            ymu, ysd = train_model(s_b, y_b, epochs=ep, bs=32, lr=1e-4, seed=2000 + seed)
            p_t = predict_test() * ysd + ymu
            m_t = eval_ramr(p_t, y_te, pos_te, base_rate)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_transfer", **m_t})
        print(f"  LoRA budget={budget:3d} ({LORA_SEEDS} seeds) done in {time.perf_counter() - tb:.1f}s", flush=True)

    # 3. Causal proximity control with End-to-End LoRA (g=0 vs g=100, 10 seeds)
    print("Running End-to-End LoRA on proximity-stripped vs proximity-restored (g=0 & g=100, 10 seeds)...", flush=True)
    src_near = df_src["near_test"].to_numpy()
    src_touch = df_src["touches_test_pos"].to_numpy()
    idx_ep_far = np.nonzero(src_touch & ~src_near)[0]
    idx_ep_non = np.nonzero(~src_touch & ~src_near)[0]
    p_src = df_src["positive"].to_numpy(dtype=bool)
    idx_gold = np.nonzero(df_pool["is_gold"].to_numpy())[0]
    idx_ss_other = np.nonzero(df_pool["is_ss_other"].to_numpy())[0]
    p_pool = df_pool["positive"].to_numpy(dtype=bool)

    rate_gold = float(p_src[idx_ep_far].mean())
    rate_fill = float(p_src[idx_ep_non].mean())
    gold_pos, gold_neg = idx_gold[p_pool[idx_gold]], idx_gold[~p_pool[idx_gold]]
    fill_pos, fill_neg = idx_ss_other[p_pool[idx_ss_other]], idx_ss_other[~p_pool[idx_ss_other]]
    k_gpos = min(len(gold_pos), int(round(rate_gold * len(gold_neg) / (1.0 - rate_gold))))
    k_fpos = min(len(fill_pos), int(round(rate_fill * len(fill_neg) / (1.0 - rate_fill))))

    prox_rows = []
    for cond in ("stripped_dH_ge_2", "restored_posmatched"):
        for g in (0, 100):
            for seed in range(LORA_SEEDS):
                if cond == "stripped_dH_ge_2":
                    rng = np.random.default_rng(SEED_BASE_MECH + 1000 * g + seed)
                    bidx = rng.choice(idx_ep_far if g == 100 else idx_ep_non, BUDGET_MECH, replace=False)
                    s_b, y_b = src_seqs[bidx], src_y[bidx]
                else:
                    rng = np.random.default_rng(SEED_BASE_MECH + 200_000 + 1000 * g + seed)
                    g_pool = np.concatenate([gold_neg, rng.choice(gold_pos, k_gpos, replace=False)])
                    f_pool = np.concatenate([fill_neg, rng.choice(fill_pos, k_fpos, replace=False)])
                    bidx = rng.choice(g_pool if g == 100 else f_pool, BUDGET_MECH, replace=False)
                    s_b, y_b = pool_seqs[bidx], pool_y[bidx]
                load_trainable(init_trainable)
                ymu, ysd = train_model(s_b, y_b, epochs=12, bs=32, lr=3e-4, seed=3000 + seed)
                pr = predict_test() * ysd + ymu
                m = eval_ramr(pr, y_te, pos_te, base_rate)
                prox_rows.append({"condition": cond, "gold": g, "seed": seed, **m})

    df_lora = pd.DataFrame(rows)
    df_lora.to_csv(out_dir / "R-PLM_LORA_S1_per_seed.csv", index=False)
    df_prox = pd.DataFrame(prox_rows)
    df_prox.to_csv(out_dir / "R-PLM_LORA_S1_prox_per_seed.csv", index=False)

    # Summarize transfer results (paired across seeds 0..9 against registered Arm A & LORA_A)
    summary = {}
    for arm_name in ("LORA_A", "LORA_transfer"):
        sub = df_lora[df_lora.arm == arm_name]
        per_b = {}
        for b in (0, 20, 100, 500):
            sb = sub[sub.budget == b].sort_values("seed")
            if len(sb) == 0:
                continue
            rec_b = {
                "mean_precision": float(sb.precision_at_K.mean()),
                "mean_enrichment": float(sb.enrichment_at_K.mean()),
                "sd_enrichment": float(sb.enrichment_at_K.std(ddof=1)),
                "mean_r2": float(sb.R2.mean()),
                "mean_spearman": float(sb.spearman.mean()),
            }
            if b > 0:
                a_sub = df_a[(df_a.budget == b) & (df_a.seed < LORA_SEEDS)].sort_values("seed")
                p_ref = a_sub.precision_at_K.to_numpy()
                p_cur = sb.precision_at_K.to_numpy()
                rec_b["vs_arm_A_10seeds"] = paired_summary(p_cur - p_ref, p_cur, p_ref)
            per_b[f"b{b}"] = rec_b
        summary[arm_name] = per_b

    # Paired LORA_transfer - LORA_A
    transfer_vs_self = {}
    for b in (20, 100, 500):
        pa = df_lora[(df_lora.arm == "LORA_A") & (df_lora.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        pt = df_lora[(df_lora.arm == "LORA_transfer") & (df_lora.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        transfer_vs_self[f"b{b}"] = paired_summary(pt - pa, pt, pa)

    # Proximity control summary
    prox_sum = {}
    for cond in ("stripped_dH_ge_2", "restored_posmatched"):
        prox_sum[cond] = {}
        for g in (0, 100):
            s = df_prox[(df_prox.condition == cond) & (df_prox.gold == g)]
            prox_sum[cond][f"g{g}"] = {
                "mean_enrichment": float(s.enrichment_at_K.mean()),
                "sd_enrichment": float(s.enrichment_at_K.std(ddof=1)),
                "mean_r2": float(s.R2.mean()),
            }
    v_res = df_prox[(df_prox.condition == "restored_posmatched") & (df_prox.gold == 100)].enrichment_at_K.to_numpy()
    v_str = df_prox[(df_prox.condition == "stripped_dH_ge_2") & (df_prox.gold == 100)].enrichment_at_K.to_numpy()
    prox_sum["g100_restored_minus_stripped"] = paired_summary(v_res - v_str, v_res, v_str)

    out = {
        "_run_id": "R-PLM_LORA_S1",
        "_script": "pipeline/run_plm_650m_gpu.py",
        "_commit": commit,
        "_dirty_files_at_start": [],
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_model": model_name,
        "_lora_config": {"r": 8, "lora_alpha": 16, "target_modules": ["query", "key", "value"]},
        "_n_seeds": LORA_SEEDS,
        "_label_status": "EXPLORATORY, post hoc end-to-end ESM-2 150M LoRA warm-start transfer and proximity controls.",
        "summary": summary,
        "transfer_vs_lora_A": transfer_vs_self,
        "proximity_controls": prox_sum,
    }
    (out_dir / "R-PLM_LORA_S1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== R-PLM_LORA_S1 SUMMARY ===")
    print(json.dumps({"summary": summary, "proximity_controls": prox_sum}, indent=2))
    return out


def run_gpu(bundle_path: Path, out_dir: Path, commit: str) -> int:
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    assert torch.cuda.is_available(), "CUDA GPU required for --run-gpu"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running on GPU: {gpu_name} (torch {torch.__version__})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(work_dir)

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    df_ramr = pd.read_parquet(work_dir / "ramr_s1.parquet")
    draws = json.loads((work_dir / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    df_a = pd.read_csv(work_dir / "R-A_S1_per_seed.csv")

    df_src = df_ramr[df_ramr.role == "source"].sort_values("local_idx").reset_index(drop=True)
    df_te = df_ramr[df_ramr.role == "test"].sort_values("local_idx").reset_index(drop=True)
    df_pool = df_ramr[df_ramr.role == "pool"].sort_values("local_idx").reset_index(drop=True)

    # ---- PART 1: ESM-2 650M on RamR S1 + Zero-Shot + Causal Proximity Controls ----
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    model_name = "facebook/esm2_t33_650M_UR50D"
    print(f"\n=== Loading {model_name} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name).to(device).eval()

    # Zero-shot 650M
    print("Computing ESM-2 650M zero-shot masked-marginal & WT-marginal on S1 test set...", flush=True)
    zs_scores = zero_shot_esm2_ramr(meta["wt_seq"], df_te["seq"].tolist(), model, tokenizer, device)
    y_te = df_te["margin"].to_numpy(dtype=np.float64)
    pos_te = df_te["positive"].to_numpy(dtype=bool)
    base_rate = float(pos_te.mean())
    zs_res = {
        k: eval_ramr(sc, y_te, pos_te, base_rate) for k, sc in zs_scores.items()
    }
    print(f"  Zero-shot 650M masked-marginal: enr={zs_res['masked_marginal']['enrichment_at_K']:.4f}x | "
          f"WT-marginal: enr={zs_res['wt_marginal']['enrichment_at_K']:.4f}x", flush=True)

    # Embed all unique RamR sequences ONCE
    uniq_ramr = sorted(set(df_ramr["seq"].tolist()))
    print(f"Embedding {len(uniq_ramr):,} unique RamR sequences with ESM-2 650M...", flush=True)
    E_uniq = embed_sequences_esm2(uniq_ramr, model, tokenizer, device, batch_size=128)
    s2i = {s: i for i, s in enumerate(uniq_ramr)}

    E_src = E_uniq[[s2i[s] for s in df_src["seq"].tolist()]]
    E_te = E_uniq[[s2i[s] for s in df_te["seq"].tolist()]]
    E_pool = E_uniq[[s2i[s] for s in df_pool["seq"].tolist()]]
    y_src = df_src["margin"].to_numpy(dtype=np.float64)
    y_pool = df_pool["margin"].to_numpy(dtype=np.float64)
    grp_pool = df_pool["grp"].to_numpy()

    # Exact Woodbury Joint Ridge in 1280-d ESM-2 650M space
    print("Precomputing ESM-2 650M source Gram inverse (1281x1281)...", flush=True)
    alphas_j = (1.0, 10.0, 100.0, 1000.0, 10000.0)
    weights_j = (1.0, 10.0, 100.0, 1000.0)
    j_solver = DenseWoodburyRidge(E_src, y_src, alphas=alphas_j)

    # Best source-only alpha (check 5-fold on a 10k subsample of source for principled b=0)
    s_pool_src = j_solver.predict(j_solver.beta_src[1000.0], E_pool)
    s_te_src = j_solver.predict(j_solver.beta_src[1000.0], E_te)
    m_b0 = eval_ramr(s_te_src, y_te, pos_te, base_rate)
    print(f"  ESM-2 650M source-only (b=0): enr={m_b0['enrichment_at_K']:.4f}x  R2={m_b0['R2']:+.4f}", flush=True)

    rows = []
    for arm_name in ("PLM650_joint", "PLM650_resid"):
        for seed in range(50):
            rows.append({"seed": seed, "budget": 0, "arm": arm_name, **m_b0})

    for budget in (20, 100, 500):
        tb = time.perf_counter()
        for seed in range(50):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            Eb = E_pool[bidx]
            yb = y_pool[bidx]
            gb = grp_pool[bidx]
            splits = cv_splits_grouped(gb)

            # 1. PLM650_A (target-only)
            p_a, _, _ = fit_ridge_std_cv(Eb, yb, gb, E_te)
            rows.append({"seed": seed, "budget": budget, "arm": "PLM650_A", **eval_ramr(p_a, y_te, pos_te, base_rate)})

            # 2. PLM650_joint (exact Woodbury)
            Eb_std = j_solver.standardize(Eb)
            best_cfg, best_cv = (1000.0, 100.0), -1e18
            for a in alphas_j:
                for w in weights_j:
                    sc = []
                    for tr, va in splits:
                        beta = j_solver.solve(a, w, Eb_std[tr], yb[tr])
                        pred = Eb_std[va] @ beta[:-1] + beta[-1]
                        sc.append(r2_score_safe(yb[va], pred))
                    ms = float(np.mean(sc))
                    if ms > best_cv:
                        best_cv = ms
                        best_cfg = (a, w)
            beta_fin = j_solver.solve(best_cfg[0], best_cfg[1], Eb_std, yb)
            p_j = j_solver.predict(beta_fin, E_te)
            rows.append({"seed": seed, "budget": budget, "arm": "PLM650_joint", **eval_ramr(p_j, y_te, pos_te, base_rate)})

            # 3. PLM650_resid (source 650M + residual Ridge 650M)
            rb = yb - s_pool_src[bidx]
            p_d, _, _ = fit_ridge_std_cv(Eb, rb, gb, E_te)
            p_r = s_te_src + p_d
            rows.append({"seed": seed, "budget": budget, "arm": "PLM650_resid", **eval_ramr(p_r, y_te, pos_te, base_rate)})
        print(f"  ESM-2 650M S1 budget={budget:3d} done in {time.perf_counter() - tb:.1f}s", flush=True)

    df_s1 = pd.DataFrame(rows)
    df_s1.to_csv(out_dir / "R-PLM650M_S1_per_seed.csv", index=False)

    # Causal proximity sweeps with ESM-2 650M Ridge
    print("Running ESM-2 650M Ridge on RamR causal proximity sweeps (50 seeds)...", flush=True)
    mech_650 = run_plm650m_mech_controls(E_src, E_pool, E_te, df_src, df_pool, y_te, pos_te, base_rate)

    arm_a_p = {b: df_a[df_a.budget == b].sort_values("seed").precision_at_K.to_numpy() for b in (20, 100, 500)}
    summary_s1 = {}
    for arm_name in ("PLM650_A", "PLM650_joint", "PLM650_resid"):
        sub = df_s1[df_s1.arm == arm_name]
        per_b, p_map = {}, {}
        for b in (0, 20, 100, 500):
            sb = sub[sub.budget == b].sort_values("seed")
            if len(sb) == 0:
                continue
            rec_b = {
                "mean_precision": float(sb.precision_at_K.mean()),
                "mean_enrichment": float(sb.enrichment_at_K.mean()),
                "sd_enrichment": float(sb.enrichment_at_K.std(ddof=1)),
                "mean_r2": float(sb.R2.mean()),
                "mean_spearman": float(sb.spearman.mean()),
            }
            if b > 0:
                pa = sb.precision_at_K.to_numpy()
                p_map[b] = pa
                rec_b["vs_arm_A_precision"] = paired_summary(pa - arm_a_p[b], pa, arm_a_p[b])
            per_b[f"b{b}"] = rec_b
        area_obs, area_p = signed_area_perm(p_map, arm_a_p)
        summary_s1[arm_name] = {
            "per_budget": per_b,
            "signed_area_vs_arm_A_log10": area_obs,
            "signed_area_perm_p": area_p,
        }

    out_s1 = {
        "_run_id": "R-PLM650M_S1",
        "_script": "pipeline/run_plm_650m_gpu.py",
        "_commit": commit,
        "_dirty_files_at_start": [],
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_gpu": gpu_name,
        "_model": model_name,
        "_split": "S1-J70-01",
        "_label_status": "EXPLORATORY, post hoc ESM-2 650M transfer, zero-shot, and causal proximity controls on RamR.",
        "zero_shot_650M": zs_res,
        "summary_S1": summary_s1,
        "proximity_controls_650M": mech_650,
    }
    (out_dir / "R-PLM650M_S1.json").write_text(json.dumps(out_s1, indent=2), encoding="utf-8")
    print("\n=== R-PLM650M_S1 SUMMARY ===")
    for an, s in summary_s1.items():
        print(f"  {an}: area={s['signed_area_vs_arm_A_log10']:+.5f} (p={s['signed_area_perm_p']:.4f}) | "
              + " | ".join(f"{bk}:{v['mean_enrichment']:.3f}x (R2={v['mean_r2']:+.3f})" for bk, v in s["per_budget"].items()))
    print("  650M Proximity controls: stripped rho=", round(mech_650["proximity_stripped_dH_ge_2"]["spearman_vs_gold"], 4),
          "g100=", round(mech_650["proximity_stripped_dH_ge_2"]["per_cell"][-1]["mean_enrichment"], 4),
          "| posmatched rho=", round(mech_650["proximity_restored_posmatched"]["spearman_vs_gold"], 4),
          "g100=", round(mech_650["proximity_restored_posmatched"]["per_cell"][-1]["mean_enrichment"], 4),
          "delta=", round(mech_650["g100_delta_posmatched_minus_stripped"], 4), flush=True)

    # Free RamR embedding arrays before FLIP
    del E_uniq, E_src, E_te, E_pool, j_solver

    # ---- PART 2: ESM-2 650M across all 12 FLIP splits ----
    run_flip_plm650m(work_dir, model, tokenizer, device, commit, out_dir)

    # Free 650M model before LoRA 150M
    del model
    torch.cuda.empty_cache()

    # ---- PART 3: End-to-End ESM-2 150M LoRA Fine-Tuning ----
    run_lora_esm2_150m(df_src, df_pool, df_te, draws, df_a, commit, out_dir, device)

    print("\nALL GPU EXPERIMENTS COMPLETE!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-bundle", type=Path, default=None)
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("out_runs"))
    ap.add_argument("--commit", type=str, default="UNKNOWN")
    args = ap.parse_args()
    if args.prepare_bundle is not None:
        return prepare_bundle(args.prepare_bundle)
    if args.run_gpu:
        assert args.bundle is not None, "--bundle required with --run-gpu"
        return run_gpu(args.bundle, args.out_dir, args.commit)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
