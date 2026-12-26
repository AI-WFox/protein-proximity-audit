#!/usr/bin/env python3
"""
pipeline/run_colab_gpu_m2.py — Level 2 GPU expansion runner (Colab CLI A100/L4/H100).

Two modes:
  1. Prepare self-contained Colab bundle (no edits to results/labels.parquet):
       python pipeline/run_colab_gpu_m2.py --prepare-bundle /tmp/colab_m2_bundle.tar.gz \
           --dms-csv "/path/to/Supplementary Data 1.DMS results.csv"

  2. Run GPU suites inside Colab runtime:
       python pipeline/run_colab_gpu_m2.py --run-gpu --bundle /content/colab_m2_bundle.tar.gz \
           --out-dir /content/out_gpu --task all

Tasks:
  - lora_es  : Validation-early-stopped (80/20 inner split, patience=3, lr in {1e-4, 3e-4})
               ESM-2 150M LoRA on RamR Split S1 (EP-PCR pretrain b=0 + 10 seeds x budgets 20,100,500)
               -> R-PLM_LORA_ES_S1.json, R-PLM_LORA_ES_S1_per_seed.csv
  - aav_edit : Frozen ESM-2 650M embeddings + Ridge across all 5 high-f_E1 indel-complete FLIP AAV splits
               (sampled, one_vs_many, low_vs_high, two_vs_many, seven_vs_many; n_dropped=0)
               -> R-AAV_EDIT_PLM650M.json, R-AAV_EDIT_PLM650M_per_split.csv
  - pgym     : Frozen ESM-2 650M embeddings + Ridge across all 14 stratifiable ProteinGym v1.3
               multi-mutant assays (11 fold_rand_multiples + 10 depth_1_vs_multi)
               -> R-PGYM_PLM650M.json, R-PGYM_PLM650M_per_assay.csv
"""
from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
import tarfile
import time
import types
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
K = 96
LORA_SEEDS = 10
HIGH_FE1_AAV_SPLITS = ("sampled", "one_vs_many", "low_vs_high", "two_vs_many", "seven_vs_many")

# Union of all 14 stratifiable assays from R-PGYM_AUDIT.json (11 rand + 10 depth), ascending cost
STRAT_PGYM_ASSAYS = (
    "F7YBW8_MESOW_Ding_2023",
    "GCN4_YEAST_Staller_2018",
    "F7YBW8_MESOW_Aakre_2015",
    "RASK_HUMAN_Weng_2022_binding-DARPin_K55",
    "YAP1_HUMAN_Araya_2012",
    "D7PM05_CLYGR_Somermeyer_2022",
    "Q6WV12_9MAXI_Somermeyer_2022",
    "Q8WTC7_9CNID_Somermeyer_2022",
    "GFP_AEQVI_Sarkisyan_2016",
    "GRB2_HUMAN_Faure_2021",
    "PHOT_CHLRE_Chen_2023",
    "CAPSD_AAV2S_Sinai_2021",
    "SPG1_STRSG_Wu_2016",
    "HIS7_YEAST_Pokusaeva_2019",
)


def git_commit_short() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _trim_at_stop(s: str) -> str:
    if not isinstance(s, str):
        return ""
    i = s.find("*")
    return s if i < 0 else s[:i]


def prepare_bundle(bundle_path: Path, dms_csv: Path) -> int:
    """Build exact Split S1 RamR parquet from raw CSV + registry and tar all M2 GPU inputs."""
    if not dms_csv.exists():
        raise FileNotFoundError(f"Missing DMS CSV: {dms_csv}")

    ligands = ["1-DIQ", "1R-TIQ", "1S-TIQ"]
    primary = "1S-TIQ"
    log2 = math.log10(2.0)
    cols = ["variant", "library", "ramR_amino_seq", "total_counts"]
    for L in ligands:
        cols += [f"log_g32_g0_ratio_{L}", f"g32_spec_{L}_err", f"log_g500_{L}", f"hill_invert_prob_{L}"]

    print(f"Reading raw RamR DMS CSV: {dms_csv}", flush=True)
    df = pd.read_csv(dms_csv, usecols=cols)
    df["seq"] = df["ramR_amino_seq"].map(_trim_at_stop)
    usable = (
        (df[f"g32_spec_{primary}_err"] < log2)
        & (df[f"hill_invert_prob_{primary}"] <= 0.5)
        & (df["total_counts"] > 5000)
    )
    others = [o for o in ligands if o != primary]
    margin_raw = np.minimum(
        df[f"log_g32_g0_ratio_{primary}"] - df[f"log_g32_g0_ratio_{others[0]}"],
        df[f"log_g32_g0_ratio_{primary}"] - df[f"log_g32_g0_ratio_{others[1]}"],
    )
    pos_raw = usable & (margin_raw > log2) & (margin_raw > 2.0 * df[f"g32_spec_{primary}_err"]) & (df[f"log_g500_{primary}"] > 3.5)
    df["margin_raw"] = margin_raw.astype(np.float64)
    df["positive_raw"] = pos_raw.to_numpy()
    grp = df.groupby("seq", sort=False)
    df["dup_group"] = grp.ngroup()
    g_dup = df.groupby("dup_group", sort=False)
    df["positive"] = (df["dup_group"].map(g_dup["positive_raw"].mean()) >= 0.5).to_numpy()
    df["margin"] = df["dup_group"].map(g_dup["margin_raw"].mean()).to_numpy()

    s1 = json.loads((ROOT / "results" / "registry" / "split_S1-J70-01.json").read_text(encoding="utf-8"))
    i_src = np.asarray(s1["_train_idx"], dtype=np.int64)
    i_te = np.asarray(s1["_test_idx"], dtype=np.int64)
    i_pool = np.asarray(s1["_budget_pool_idx"], dtype=np.int64)

    assert len(i_src) == 107714, f"Unexpected n_src={len(i_src)}"
    assert len(i_te) == 5732, f"Unexpected n_te={len(i_te)}"
    assert len(i_pool) == 16544, f"Unexpected n_pool={len(i_pool)}"
    te_pos = int(df.iloc[i_te]["positive"].sum())
    assert te_pos == 146, f"Expected 146 test positives matching split_S1-J70-01.json, got {te_pos}"

    df_ramr = pd.concat([
        pd.DataFrame({
            "role": "source",
            "local_idx": np.arange(len(i_src), dtype=np.int64),
            "seq": df["seq"].to_numpy()[i_src],
            "margin": df["margin"].to_numpy()[i_src].astype(np.float32),
            "positive": df["positive"].to_numpy()[i_src].astype(bool),
        }),
        pd.DataFrame({
            "role": "test",
            "local_idx": np.arange(len(i_te), dtype=np.int64),
            "seq": df["seq"].to_numpy()[i_te],
            "margin": df["margin"].to_numpy()[i_te].astype(np.float32),
            "positive": df["positive"].to_numpy()[i_te].astype(bool),
        }),
        pd.DataFrame({
            "role": "pool",
            "local_idx": np.arange(len(i_pool), dtype=np.int64),
            "seq": df["seq"].to_numpy()[i_pool],
            "margin": df["margin"].to_numpy()[i_pool].astype(np.float32),
            "positive": df["positive"].to_numpy()[i_pool].astype(bool),
        }),
    ], ignore_index=True)

    tmp = bundle_path.parent / "_tmp_m2_bundle"
    tmp.mkdir(parents=True, exist_ok=True)
    pq = tmp / "ramr_s1.parquet"
    df_ramr.to_parquet(pq, index=False)

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(pq, arcname="ramr_s1.parquet")
        tf.add(ROOT / "results" / "runs" / "budget_draws_S1.json", arcname="budget_draws_S1.json")
        tf.add(ROOT / "results" / "runs" / "R-A_S1_per_seed.csv", arcname="R-A_S1_per_seed.csv")
        tf.add(ROOT / "results" / "benchmarks" / "aav_splits.zip", arcname="aav_splits.zip")
        tf.add(ROOT / "results" / "benchmarks" / "proteingym_v1.3_multiples.zip", arcname="proteingym_v1.3_multiples.zip")
        tf.add(ROOT / "pipeline" / "aav_edit_eval.py", arcname="aav_edit_eval.py")
        tf.add(ROOT / "pipeline" / "proteingym_audit.py", arcname="proteingym_audit.py")

    pq.unlink()
    tmp.rmdir()
    print(f"Wrote {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    return 0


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


def paired_summary(diff: np.ndarray, num: np.ndarray, den: np.ndarray) -> dict:
    n = len(diff)
    mu = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    tc = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "mean_diff": mu,
        "sd_diff": sd,
        "ci_lo": mu - tc * se,
        "ci_hi": mu + tc * se,
        "ratio": float(num.mean() / den.mean()) if den.mean() > 0 else float("nan"),
    }


def embed_unique_esm650(
    uniq_seqs: list[str],
    tokenizer,
    model,
    device,
    cache_dir: Path | None = None,
    cache_tag: str | None = None,
    label: str = "seqs",
) -> dict[str, np.ndarray]:
    import torch

    if cache_dir is not None and cache_tag is not None:
        npz = cache_dir / f"{cache_tag}.npz"
        if npz.exists():
            z = np.load(npz, allow_pickle=False)
            cached = {str(s): z["embs"][i] for i, s in enumerate(z["seqs"])}
            if all(s in cached for s in uniq_seqs):
                print(f"  Loaded cached ESM-2 650M embeddings: {npz.name} ({len(uniq_seqs):,} seqs)", flush=True)
                return cached

    hidden = int(model.config.hidden_size)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    amp_dtype = torch.bfloat16 if (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    # Length-sorted batching minimizes padding waste dramatically
    order = sorted(range(len(uniq_seqs)), key=lambda i: len(uniq_seqs[i]))
    embs = np.empty((len(uniq_seqs), hidden), dtype=np.float32)

    t0 = time.perf_counter()
    done = 0
    idx_pos = 0
    with torch.inference_mode():
        while idx_pos < len(order):
            max_l = len(uniq_seqs[order[idx_pos]])
            if vram_gb >= 22.0:
                bs = 128 if max_l <= 260 else (64 if max_l <= 520 else 32)
            else:
                bs = 64 if max_l <= 260 else (32 if max_l <= 520 else 16)
            b_indices = order[idx_pos : idx_pos + bs]
            b_seqs = [uniq_seqs[i] for i in b_indices]
            enc = tokenizer(b_seqs, return_tensors="pt", padding=True, truncation=False)
            ids = enc["input_ids"].to(device, non_blocking=True)
            attn = enc["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=ids, attention_mask=attn).last_hidden_state
            valid = attn.bool().clone()
            valid[:, 0] = False
            eos_idx = attn.sum(dim=1) - 1
            valid[torch.arange(len(b_seqs), device=device), eos_idx] = False
            denom = valid.sum(dim=1, keepdim=True).clamp(min=1).to(out.dtype)
            pooled = (out * valid.unsqueeze(-1).to(out.dtype)).sum(dim=1) / denom
            embs[b_indices] = pooled.float().cpu().numpy()

            done += len(b_indices)
            idx_pos += bs
            if done % 2000 < bs or done == len(order):
                rate = done / max(1e-6, time.perf_counter() - t0)
                print(f"  [ESM-650M {label}] {done:,}/{len(order):,} ({rate:.0f} seq/s)", flush=True)

    if cache_dir is not None and cache_tag == "aav_82k_esm650":
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_dir / f"{cache_tag}.npz", seqs=np.asarray(uniq_seqs, dtype=str), embs=embs)

    return {s: embs[i] for i, s in enumerate(uniq_seqs)}


def fit_dense_ridge_cv(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, float]:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    if X_tr.shape[0] > 20000:
        cv_i = np.random.default_rng(0).choice(X_tr.shape[0], size=20000, replace=False)
        X_cv, y_cv = X_tr[cv_i], y_tr[cv_i]
    else:
        X_cv, y_cv = X_tr, y_tr

    sc_cv = StandardScaler().fit(X_cv)
    Z_cv = sc_cv.transform(X_cv)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    alphas = (1.0, 10.0, 100.0, 1000.0, 10000.0)
    best_a, best_s = 100.0, -1e18
    for a in alphas:
        scores = []
        for tr, va in kf.split(Z_cv):
            m = Ridge(alpha=a).fit(Z_cv[tr], y_cv[tr])
            pred = m.predict(Z_cv[va])
            ss_res = float(np.sum((y_cv[va] - pred) ** 2))
            ss_tot = float(np.sum((y_cv[va] - y_cv[va].mean()) ** 2))
            scores.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        ms = float(np.mean(scores))
        if ms > best_s:
            best_s = ms
            best_a = a

    sc = StandardScaler().fit(X_tr)
    m = Ridge(alpha=best_a).fit(sc.transform(X_tr), y_tr)
    return m.predict(sc.transform(X_te)), best_a


def run_lora_earlystop(work_dir: Path, out_dir: Path, commit: str, device, gpu_name: str) -> Path:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, EsmModel

    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    model_name = "facebook/esm2_t30_150M_UR50D"
    print(f"\n=== Task 1 (lora_es): {model_name} with validation early stopping ===", flush=True)

    df_ramr = pd.read_parquet(work_dir / "ramr_s1.parquet")
    draws = json.loads((work_dir / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    df_a = pd.read_csv(work_dir / "R-A_S1_per_seed.csv")

    df_src = df_ramr[df_ramr.role == "source"].sort_values("local_idx").reset_index(drop=True)
    df_te = df_ramr[df_ramr.role == "test"].sort_values("local_idx").reset_index(drop=True)
    df_pool = df_ramr[df_ramr.role == "pool"].sort_values("local_idx").reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_esm = EsmModel.from_pretrained(model_name, add_pooling_layer=False)
    for p in base_esm.parameters():
        p.requires_grad = False

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.scaling = alpha / r
            self.drop = nn.Dropout(dropout)
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling

    for layer in base_esm.encoder.layer:
        sa = layer.attention.self
        for attr in ("query", "key", "value"):
            setattr(sa, attr, LoRALinear(getattr(sa, attr), r=8, alpha=16.0, dropout=0.05))

    class EsmRegressor(nn.Module):
        def __init__(self, encoder, hidden_size: int):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            valid = attention_mask.bool().clone()
            valid[:, 0] = False
            eos = attention_mask.sum(dim=1) - 1
            valid[torch.arange(input_ids.size(0), device=input_ids.device), eos] = False
            denom = valid.sum(dim=1, keepdim=True).clamp(min=1).float()
            pooled = (h.float() * valid.unsqueeze(-1).float()).sum(dim=1) / denom
            return self.head(pooled).squeeze(-1)

    model = EsmRegressor(base_esm, base_esm.config.hidden_size).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {n_train_params:,} / {n_total_params:,} ({100 * n_train_params / n_total_params:.2f}%)", flush=True)

    init_trainable = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    def load_trainable(sd_cpu: dict):
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in sd_cpu:
                    v.copy_(sd_cpu[k].to(device))

    def snap_trainable() -> dict:
        return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    class SeqDataset(Dataset):
        def __init__(self, seqs_arr, y_arr=None):
            self.seqs = list(seqs_arr)
            self.y = None if y_arr is None else np.asarray(y_arr, dtype=np.float32)

        def __len__(self):
            return len(self.seqs)

        def __getitem__(self, i):
            return self.seqs[i] if self.y is None else (self.seqs[i], self.y[i])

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

    def predict_seqs(seq_loader) -> np.ndarray:
        model.eval()
        preds = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for ids, attn in seq_loader:
                out = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                preds.append(out.float().cpu().numpy())
        return np.concatenate(preds)

    # 1. Pre-train once on 107,714 EP-PCR source rows (2 epochs, bs=128, lr=3e-4)
    t_pre = time.perf_counter()
    src_seqs = df_src["seq"].to_numpy()
    src_y = df_src["margin"].to_numpy(dtype=np.float64)
    ymu_src = float(np.mean(src_y))
    ysd_src = float(np.std(src_y)) or 1.0
    src_loader = DataLoader(SeqDataset(src_seqs, (src_y - ymu_src) / ysd_src),
                            batch_size=128, shuffle=True, collate_fn=collate_train)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
    loss_fn = nn.MSELoss()
    torch.manual_seed(42)
    model.train()
    for _ep in range(2):
        for ids, attn, yb in src_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                loss = loss_fn(pred, yb.to(device, non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    src_trainable = snap_trainable()
    m_b0 = eval_ramr(predict_seqs(te_loader) * ysd_src + ymu_src, y_te, pos_te, base_rate)
    print(f"  EP-PCR pretrain ({time.perf_counter() - t_pre:.1f}s) | b=0 enr={m_b0['enrichment_at_K']:.3f}x R2={m_b0['R2']:+.4f}", flush=True)

    def fit_early_stopped(start_sd: dict, s_b: np.ndarray, y_b: np.ndarray, split_seed: int):
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(len(s_b))
        n_va = max(4, int(0.2 * len(s_b)))
        va_i, tr_i = perm[:n_va], perm[n_va:]
        ymu = float(np.mean(y_b[tr_i]))
        ysd = float(np.std(y_b[tr_i]))
        if ysd < 1e-6:
            ysd = 1.0
        y_tr_norm = (y_b[tr_i] - ymu) / ysd
        y_va_norm = (y_b[va_i] - ymu) / ysd
        va_loader = DataLoader(SeqDataset(s_b[va_i]), batch_size=64, shuffle=False, collate_fn=collate_eval)

        best_global_val = float("inf")
        best_global = None
        for lr in (1e-4, 3e-4):
            load_trainable(start_sd)
            torch.manual_seed(split_seed)
            tr_loader = DataLoader(
                SeqDataset(s_b[tr_i], y_tr_norm),
                batch_size=min(32, len(tr_i)),
                shuffle=True,
                collate_fn=collate_train,
            )
            opt_l = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            best_lr_val = float("inf")
            best_lr_ep = 0
            best_lr_sd = None
            no_imp = 0
            for ep in range(1, 26):
                model.train()
                for ids, attn, yb in tr_loader:
                    opt_l.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                        loss = loss_fn(pred, yb.to(device, non_blocking=True))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_l.step()
                va_pred = predict_seqs(va_loader)
                val_mse = float(np.mean((va_pred - y_va_norm) ** 2))
                if val_mse + 1e-4 < best_lr_val:
                    best_lr_val = val_mse
                    best_lr_ep = ep
                    best_lr_sd = snap_trainable()
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 3:
                        break
            if best_lr_sd is not None and best_lr_val < best_global_val:
                best_global_val = best_lr_val
                best_global = (lr, best_lr_ep, best_lr_val, best_lr_sd)

        best_lr, best_ep, best_val, best_sd = best_global
        load_trainable(best_sd)
        preds = predict_seqs(te_loader) * ysd + ymu
        return preds, best_lr, best_ep, best_val

    pool_seqs = df_pool["seq"].to_numpy()
    pool_y = df_pool["margin"].to_numpy(dtype=np.float64)
    rows = [{"seed": s, "budget": 0, "arm": "LORA_ES_transfer", "best_lr": 3e-4, "best_epoch": 2, "val_mse": None, **m_b0}
            for s in range(LORA_SEEDS)]

    for budget in (20, 100, 500):
        tb = time.perf_counter()
        for seed in range(LORA_SEEDS):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            s_b, y_b = pool_seqs[bidx], pool_y[bidx]

            p_a, lr_a, ep_a, vm_a = fit_early_stopped(init_trainable, s_b, y_b, 10_000 + budget * 100 + seed)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_ES_A",
                         "best_lr": lr_a, "best_epoch": ep_a, "val_mse": round(vm_a, 5),
                         **eval_ramr(p_a, y_te, pos_te, base_rate)})

            p_t, lr_t, ep_t, vm_t = fit_early_stopped(src_trainable, s_b, y_b, 20_000 + budget * 100 + seed)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_ES_transfer",
                         "best_lr": lr_t, "best_epoch": ep_t, "val_mse": round(vm_t, 5),
                         **eval_ramr(p_t, y_te, pos_te, base_rate)})

        sub_t = [r for r in rows if r["arm"] == "LORA_ES_transfer" and r["budget"] == budget]
        sub_a = [r for r in rows if r["arm"] == "LORA_ES_A" and r["budget"] == budget]
        print(
            f"  [LoRA-ES] b={budget:3d} ({time.perf_counter() - tb:.1f}s) | "
            f"A={np.mean([r['enrichment_at_K'] for r in sub_a]):.3f}x | "
            f"Transfer={np.mean([r['enrichment_at_K'] for r in sub_t]):.3f}x",
            flush=True,
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "R-PLM_LORA_ES_S1_per_seed.csv", index=False)

    summary = {}
    for arm_name in ("LORA_ES_A", "LORA_ES_transfer"):
        sub = df_out[df_out.arm == arm_name]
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
                "median_epoch": float(sb.best_epoch.median()),
            }
            if b > 0:
                p_ref = df_a[(df_a.budget == b) & (df_a.seed < LORA_SEEDS)].sort_values("seed").precision_at_K.to_numpy()
                p_cur = sb.precision_at_K.to_numpy()
                rec_b["vs_arm_A_10seeds"] = paired_summary(p_cur - p_ref, p_cur, p_ref)
            per_b[f"b{b}"] = rec_b
        summary[arm_name] = per_b

    transfer_vs_a_es = {}
    for b in (20, 100, 500):
        pa = df_out[(df_out.arm == "LORA_ES_A") & (df_out.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        pt = df_out[(df_out.arm == "LORA_ES_transfer") & (df_out.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        transfer_vs_a_es[f"b{b}"] = paired_summary(pt - pa, pt, pa)

    out_json = out_dir / "R-PLM_LORA_ES_S1.json"
    out_json.write_text(json.dumps({
        "_run_id": "R-PLM_LORA_ES_S1",
        "_script": "pipeline/run_colab_gpu_m2.py",
        "_commit": commit,
        "_timestamp_utc": t0.isoformat(),
        "_wall_seconds": round(time.perf_counter() - wall, 1),
        "_gpu": gpu_name,
        "_model": model_name,
        "_early_stopping": {"val_fraction": 0.2, "patience": 3, "max_epochs": 25, "lrs": [1e-4, 3e-4]},
        "_n_seeds": LORA_SEEDS,
        "summary": summary,
        "transfer_vs_lora_es_A": transfer_vs_a_es,
    }, indent=2) + "\n", encoding="utf-8")
    return out_json


def run_aav_edit_gpu(work_dir: Path, out_dir: Path, commit: str, device, gpu_name: str, tokenizer, model650) -> tuple[Path, dict[str, np.ndarray]]:
    sys.path.insert(0, str(work_dir))
    sys.modules.setdefault("arms", types.ModuleType("arms"))
    import aav_edit_eval as ae

    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    print("\n=== Task 2 (aav_edit): ESM-2 650M on 100% indel-complete FLIP AAV (5 high-f_E1 splits) ===", flush=True)

    splits = {}
    all_seqs: list[str] = []
    with zipfile.ZipFile(work_dir / "aav_splits.zip") as zf:
        for sname in HIGH_FE1_AAV_SPLITS:
            df = pd.read_csv(io.BytesIO(zf.read(f"splits/{sname}.csv")))
            splits[sname] = df
            all_seqs.extend(df["sequence"].astype(str).tolist())

    uniq_seqs = list(dict.fromkeys(all_seqs))
    emb_map = embed_unique_esm650(uniq_seqs, tokenizer, model650, device, out_dir / "cache", "aav_82k_esm650", "AAV-82k")

    per_split = {}
    csv_rows = []
    for idx_s, sname in enumerate(HIGH_FE1_AAV_SPLITS):
        df = splits[sname]
        tr_df = df[df["set"] == "train"]
        te_df = df[df["set"] == "test"]
        tr_seqs = tr_df["sequence"].astype(str).tolist()
        te_seqs = te_df["sequence"].astype(str).tolist()
        all_cores, _, _ = ae.strip_conserved_flanks(tr_seqs + te_seqs)
        tiers = ae.classify_edit_tiers(all_cores[: len(tr_seqs)], all_cores[len(tr_seqs) :])
        near = tiers <= 1
        far = tiers >= 2

        X_tr = np.vstack([emb_map[s] for s in tr_seqs])
        X_te = np.vstack([emb_map[s] for s in te_seqs])
        y_tr = tr_df["target"].to_numpy(dtype=np.float64)
        y_te = te_df["target"].to_numpy(dtype=np.float64)
        p_te, best_a = fit_dense_ridge_cv(X_tr, y_tr, X_te)

        m_all = ae.eval_metrics(y_te, p_te)
        m_near = ae.eval_metrics(y_te[near], p_te[near]) if near.sum() >= ae.MIN_STRATUM else None
        m_far = ae.eval_metrics(y_te[far], p_te[far]) if far.sum() >= ae.MIN_STRATUM else None
        delta, ci_lo, ci_hi, n_boot = ae.boot_gap(
            y_te[near], p_te[near], y_te[far], p_te[far], ae.SEED_BOOT + idx_s
        ) if (m_near and m_far) else (None, None, None, 0)

        key = f"aav/{sname}"
        per_split[key] = {
            "n_train": len(tr_seqs),
            "n_test": len(te_seqs),
            "n_dropped": 0,
            "f_E1_pct": round(100.0 * float(near.mean()), 2),
            "n_near": int(near.sum()),
            "n_far": int(far.sum()),
            "alpha": best_a,
            "rho_overall": round(m_all["spearman"], 4),
            "rho_near": round(m_near["spearman"], 4) if m_near else None,
            "rho_far": round(m_far["spearman"], 4) if m_far else None,
            "delta_rho": round(delta, 4) if delta is not None else None,
            "ci_95_lo": round(ci_lo, 4) if ci_lo is not None else None,
            "ci_95_hi": round(ci_hi, 4) if ci_hi is not None else None,
            "n_boot": n_boot,
        }
        csv_rows.append(per_split[key] | {"key": key})
        print(
            f"  [AAV-650M] {key:16s} f_E1={per_split[key]['f_E1_pct']:5.2f}% "
            f"rho={per_split[key]['rho_overall']:.4f} near={per_split[key]['rho_near']} "
            f"far={per_split[key]['rho_far']} delta={per_split[key]['delta_rho']}",
            flush=True,
        )

    deltas = [v["delta_rho"] for v in per_split.values() if v["delta_rho"] is not None]
    ci_pos = [v for v in per_split.values() if v["ci_95_lo"] is not None and v["ci_95_lo"] > 0]
    rhos = [v["rho_overall"] for v in per_split.values()]
    summary = {
        "n_splits": len(per_split),
        "n_dropped_total": 0,
        "n_strat": len(deltas),
        "n_near_gt_far": sum(1 for d in deltas if d > 0),
        "n_ci_pos": len(ci_pos),
        "med_delta": round(float(np.median(deltas)), 4),
        "mean_delta": round(float(np.mean(deltas)), 4),
        "med_rho": round(float(np.median(rhos)), 4),
    }

    out_json = out_dir / "R-AAV_EDIT_PLM650M.json"
    out_json.write_text(json.dumps({
        "_run_id": "R-AAV_EDIT_PLM650M",
        "_script": "pipeline/run_colab_gpu_m2.py",
        "_commit": commit,
        "_timestamp_utc": t0.isoformat(),
        "_wall_seconds": round(time.perf_counter() - wall, 1),
        "_gpu": gpu_name,
        "_model": "facebook/esm2_t33_650M_UR50D",
        "summary": summary,
        "per_split": per_split,
    }, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(out_dir / "R-AAV_EDIT_PLM650M_per_split.csv", index=False)
    return out_json, emb_map


def run_pgym_gpu(
    work_dir: Path,
    out_dir: Path,
    commit: str,
    device,
    gpu_name: str,
    tokenizer,
    model650,
    aav_emb_map: dict[str, np.ndarray] | None = None,
    max_assays: int | None = None,
) -> Path:
    sys.path.insert(0, str(work_dir))
    sys.modules.setdefault("arms", types.ModuleType("arms"))
    import proteingym_audit as pg

    target_assays = STRAT_PGYM_ASSAYS[:max_assays] if max_assays is not None else STRAT_PGYM_ASSAYS
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    print(f"\n=== Task 3 (pgym): ESM-2 650M on {len(target_assays)} stratifiable ProteinGym v1.3 assays ===", flush=True)

    # Reuse AAV cache if available on disk
    if aav_emb_map is None:
        aav_npz = out_dir / "cache" / "aav_82k_esm650.npz"
        if aav_npz.exists():
            z = np.load(aav_npz, allow_pickle=False)
            aav_emb_map = {str(s): z["embs"][i] for i, s in enumerate(z["seqs"])}

    per_assay = {}
    csv_rows = []
    out_json = out_dir / "R-PGYM_PLM650M.json"

    with zipfile.ZipFile(work_dir / "proteingym_v1.3_multiples.zip") as zf:
        for idx, assay in enumerate(target_assays):
            member = f"cv_folds_multiples_substitutions/{assay}.csv"
            df = pd.read_csv(io.BytesIO(zf.read(member)))
            seqs = df["mutated_sequence"].astype(str).tolist()
            muts = [pg.parse_mutant(m) for m in df["mutant"].astype(str).tolist()]
            pg.verify_assay_hamming(muts, seqs, assay)

            uniq = list(dict.fromkeys(seqs))
            if aav_emb_map is not None and all(s in aav_emb_map for s in uniq):
                emb_map = aav_emb_map
                print(f"  [{idx + 1}/{len(target_assays)}] {assay}: reused cached embeddings", flush=True)
            else:
                emb_map = embed_unique_esm650(uniq, tokenizer, model650, device, out_dir / "cache", f"pgym_{assay}", assay[:18])

            X = np.vstack([emb_map[s] for s in seqs])
            y = df["DMS_score"].to_numpy(dtype=np.float64)
            depths = df["mutation_depth"].to_numpy(dtype=np.int32)
            folds = df["fold_rand_multiples"].to_numpy(dtype=np.int32)

            oof_pred = np.empty(len(df), dtype=np.float64)
            oof_near = np.zeros(len(df), dtype=bool)
            for f in sorted(np.unique(folds).tolist()):
                tr_i = np.where(folds != f)[0]
                te_i = np.where(folds == f)[0]
                oof_pred[te_i], _ = fit_dense_ridge_cv(X[tr_i], y[tr_i], X[te_i])
                tiers = pg.classify_mut_dH1([muts[i] for i in tr_i], [muts[i] for i in te_i])
                oof_near[te_i] = tiers <= 1
            res_rand = pg.eval_stratified(y, oof_pred, oof_near, pg.SEED_BOOT + idx * 2)

            tr_d1 = np.where(depths == 1)[0]
            te_dm = np.where(depths >= 2)[0]
            p_dm, _ = fit_dense_ridge_cv(X[tr_d1], y[tr_d1], X[te_dm])
            tiers_dm = pg.classify_mut_dH1([muts[i] for i in tr_d1], [muts[i] for i in te_dm])
            res_depth = pg.eval_stratified(y[te_dm], p_dm, tiers_dm <= 1, pg.SEED_BOOT + idx * 2 + 1)

            per_assay[assay] = {
                "assay": assay,
                "n_rows": len(df),
                "seq_len": len(seqs[0]),
                "fold_rand_multiples": res_rand,
                "depth_1_vs_multi": res_depth,
            }
            csv_rows.append({
                "assay": assay,
                "n_rows": len(df),
                "rand_delta_rho": res_rand["delta_rho"],
                "rand_rho_near": res_rand["rho_near"],
                "rand_rho_far": res_rand["rho_far"],
                "depth_delta_rho": res_depth["delta_rho"],
                "depth_rho_near": res_depth["rho_near"],
                "depth_rho_far": res_depth["rho_far"],
            })
            print(
                f"  [PGYM-650M {idx + 1:2d}/{len(target_assays)}] {assay:38s} "
                f"rand d={res_rand['delta_rho']} | depth d={res_depth['delta_rho']}",
                flush=True,
            )

            # Incremental checkpoint after each assay
            entries = list(per_assay.values())
            summary = {
                "n_assays": len(entries),
                "fold_rand_multiples": pg.summarize_scheme(entries, "fold_rand_multiples"),
                "depth_1_vs_multi": pg.summarize_scheme(entries, "depth_1_vs_multi"),
            }
            out_json.write_text(json.dumps({
                "_run_id": "R-PGYM_PLM650M",
                "_script": "pipeline/run_colab_gpu_m2.py",
                "_commit": commit,
                "_timestamp_utc": t0.isoformat(),
                "_wall_seconds": round(time.perf_counter() - wall, 1),
                "_gpu": gpu_name,
                "_model": "facebook/esm2_t33_650M_UR50D",
                "summary": summary,
                "per_assay": per_assay,
            }, indent=2) + "\n", encoding="utf-8")

    pd.DataFrame(csv_rows).to_csv(out_dir / "R-PGYM_PLM650M_per_assay.csv", index=False)
    print(f"Final PGYM-650M summary: {json.dumps(summary, indent=2)}", flush=True)
    return out_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Level 2 GPU suite runner (Colab CLI).")
    p.add_argument("--prepare-bundle", type=Path, default=None, help="Create tar.gz bundle locally.")
    p.add_argument("--dms-csv", type=Path, default=None, help="Path to raw Supplementary Data 1.DMS results.csv")
    p.add_argument("--run-gpu", action="store_true", help="Execute GPU suite from bundle.")
    p.add_argument("--bundle", type=Path, default=None, help="Path to colab_m2_bundle.tar.gz")
    p.add_argument("--out-dir", type=Path, default=Path("out_gpu"))
    p.add_argument("--task", choices=("all", "lora_es", "aav_edit", "pgym"), default="all")
    p.add_argument("--max-pgym-assays", type=int, default=None)
    p.add_argument("--commit", type=str, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.prepare_bundle is not None:
        if args.dms_csv is None:
            raise SystemExit("--dms-csv is required with --prepare-bundle")
        return prepare_bundle(args.prepare_bundle, args.dms_csv)

    if not args.run_gpu or args.bundle is None:
        raise SystemExit("Specify --prepare-bundle ... --dms-csv ... OR --run-gpu --bundle ...")

    import torch
    from transformers import AutoTokenizer, EsmModel

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    commit = args.commit or git_commit_short()
    print(f"GPU: {gpu_name} | torch {torch.__version__}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.bundle, "r:gz") as tf:
        tf.extractall(work_dir)

    if args.task in ("all", "lora_es"):
        run_lora_earlystop(work_dir, args.out_dir, commit, device, gpu_name)
        torch.cuda.empty_cache()

    aav_emb_map = None
    if args.task in ("all", "aav_edit", "pgym"):
        m650 = "facebook/esm2_t33_650M_UR50D"
        model_dtype = torch.bfloat16 if (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        print(f"\nLoading {m650} ({model_dtype})...", flush=True)
        tok650 = AutoTokenizer.from_pretrained(m650)
        mod650 = EsmModel.from_pretrained(m650, add_pooling_layer=False, dtype=model_dtype).to(device)
        mod650.eval()
        if args.task in ("all", "aav_edit"):
            _, aav_emb_map = run_aav_edit_gpu(work_dir, args.out_dir, commit, device, gpu_name, tok650, mod650)
        if args.task in ("all", "pgym"):
            run_pgym_gpu(work_dir, args.out_dir, commit, device, gpu_name, tok650, mod650, aav_emb_map, args.max_pgym_assays)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
