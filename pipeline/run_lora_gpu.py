#!/usr/bin/env python3
"""
pipeline/run_lora_gpu.py — pure-PyTorch end-to-end LoRA fine-tuning of
facebook/esm2_t30_150M_UR50D (r=8, alpha=16 on Q/K/V attention projections)
on RamR frozen S1 transfer and causal proximity controls.

WHY THIS RUN EXISTS
-------------------
Implements true warm-start end-to-end LoRA fine-tuning without peft/torchao
dependency conflicts:
  1. Pre-trains LoRA adapters + linear regression head on all 107,714 EP-PCR
     source rows (2 epochs, AdamW lr=3e-4, bf16), evaluating b=0 on frozen S1.
  2. Compares Warm-start LoRA transfer (LORA_transfer: initialized from EP-PCR
     LoRA weights) vs Target-only LoRA (LORA_A: initialized from base ESM-2)
     across budgets 20, 100, and 500 on 10 paired seeds from budget_draws_S1.json.
  3. Evaluates end-to-end LoRA on RamR's causal proximity controls (g=0 vs
     g=100, proximity-stripped d_H >= 2 vs proximity-restored positive-matched
     d_H <= 1, 10 paired seeds) to test whether end-to-end PLM fine-tuning
     escapes Hamming-1 proximity dependence.

Outputs:
  results/runs/R-PLM_LORA_S1.json
  results/runs/R-PLM_LORA_S1_per_seed.csv
  results/runs/R-PLM_LORA_S1_prox_per_seed.csv

Label status: EXPLORATORY, post hoc end-to-end ESM-2 150M LoRA warm-start
transfer and proximity controls. Does not touch any locked confirmatory test.
"""
from __future__ import annotations

import argparse
import json
import math
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

K = 96
BUDGET_MECH = 100
SEED_BASE_MECH = 20261114
LORA_SEEDS = 10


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


def run_gpu(bundle_path: Path, out_dir: Path, commit: str) -> int:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, EsmModel

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running pure-PyTorch LoRA on {gpu_name} (torch {torch.__version__})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work_lora"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name in ("ramr_s1.parquet", "meta.json", "budget_draws_S1.json", "R-A_S1_per_seed.csv"):
                tf.extract(member, work_dir)

    df_ramr = pd.read_parquet(work_dir / "ramr_s1.parquet")
    draws = json.loads((work_dir / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    df_a = pd.read_csv(work_dir / "R-A_S1_per_seed.csv")

    df_src = df_ramr[df_ramr.role == "source"].sort_values("local_idx").reset_index(drop=True)
    df_te = df_ramr[df_ramr.role == "test"].sort_values("local_idx").reset_index(drop=True)
    df_pool = df_ramr[df_ramr.role == "pool"].sort_values("local_idx").reset_index(drop=True)

    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    model_name = "facebook/esm2_t30_150M_UR50D"
    print(f"Loading {model_name}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_esm = EsmModel.from_pretrained(model_name, add_pooling_layer=False)

    # Freeze all base weights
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

    # Inject LoRA on query, key, value linear layers across all transformer layers
    n_injected = 0
    for layer in base_esm.encoder.layer:
        sa = layer.attention.self
        for attr in ("query", "key", "value"):
            setattr(sa, attr, LoRALinear(getattr(sa, attr), r=8, alpha=16.0, dropout=0.05))
            n_injected += 1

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

    model = EsmRegressor(base_esm, base_esm.config.hidden_size).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total_params = sum(p.numel() for p in model.parameters())
    print(f"Injected {n_injected} LoRA modules: {n_train_params:,} / {n_total_params:,} trainable params "
          f"({100 * n_train_params / n_total_params:.2f}%)", flush=True)

    init_trainable = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    def load_trainable(sd_cpu: dict):
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in sd_cpu:
                    v.copy_(sd_cpu[k].to(device))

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
        for ep_i in range(epochs):
            for ids, attn, yb in loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(ids.to(device, non_blocking=True), attn.to(device, non_blocking=True))
                    loss = loss_fn(pred, yb.to(device, non_blocking=True))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        return ymu, ysd

    # 1. Pre-train LoRA on 107,714 EP-PCR source rows (2 epochs)
    print("Pre-training ESM-2 150M LoRA on 107,714 EP-PCR rows (2 epochs)...", flush=True)
    t_pre = time.perf_counter()
    src_seqs = df_src["seq"].to_numpy()
    src_y = df_src["margin"].to_numpy(dtype=np.float64)
    ymu_src, ysd_src = train_model(src_seqs, src_y, epochs=2, bs=128, lr=3e-4, seed=42)
    src_trainable = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    pred_b0 = predict_test() * ysd_src + ymu_src
    m_b0 = eval_ramr(pred_b0, y_te, pos_te, base_rate)
    print(f"  EP-PCR LoRA pre-train done in {time.perf_counter() - t_pre:.1f}s | "
          f"b=0 enr={m_b0['enrichment_at_K']:.4f}x  R2={m_b0['R2']:+.4f}", flush=True)

    # 2. Warm-start LoRA transfer vs Target-only LoRA (10 paired seeds, budgets 20, 100, 500)
    pool_seqs = df_pool["seq"].to_numpy()
    pool_y = df_pool["margin"].to_numpy(dtype=np.float64)
    rows = [{"seed": s, "budget": 0, "arm": "LORA_transfer", **m_b0} for s in range(LORA_SEEDS)]

    for budget, ep in ((20, 15), (100, 12), (500, 6)):
        tb = time.perf_counter()
        for seed in range(LORA_SEEDS):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            s_b, y_b = pool_seqs[bidx], pool_y[bidx]

            load_trainable(init_trainable)
            ymu, ysd = train_model(s_b, y_b, epochs=ep, bs=32, lr=3e-4, seed=1000 + seed)
            m_a = eval_ramr(predict_test() * ysd + ymu, y_te, pos_te, base_rate)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_A", **m_a})

            load_trainable(src_trainable)
            ymu, ysd = train_model(s_b, y_b, epochs=ep, bs=32, lr=1e-4, seed=2000 + seed)
            m_t = eval_ramr(predict_test() * ysd + ymu, y_te, pos_te, base_rate)
            rows.append({"seed": seed, "budget": budget, "arm": "LORA_transfer", **m_t})
        print(f"  LoRA budget={budget:3d} ({LORA_SEEDS} seeds) done in {time.perf_counter() - tb:.1f}s", flush=True)

    # 3. End-to-End LoRA on causal proximity controls (g=0 vs g=100, 10 seeds)
    print("Running End-to-End LoRA on proximity-stripped vs proximity-restored (10 seeds)...", flush=True)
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
                m = eval_ramr(predict_test() * ysd + ymu, y_te, pos_te, base_rate)
                prox_rows.append({"condition": cond, "gold": g, "seed": seed, **m})

    df_lora = pd.DataFrame(rows)
    df_lora.to_csv(out_dir / "R-PLM_LORA_S1_per_seed.csv", index=False)
    df_prox = pd.DataFrame(prox_rows)
    df_prox.to_csv(out_dir / "R-PLM_LORA_S1_prox_per_seed.csv", index=False)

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
                p_ref = df_a[(df_a.budget == b) & (df_a.seed < LORA_SEEDS)].sort_values("seed").precision_at_K.to_numpy()
                p_cur = sb.precision_at_K.to_numpy()
                rec_b["vs_arm_A_10seeds"] = paired_summary(p_cur - p_ref, p_cur, p_ref)
            per_b[f"b{b}"] = rec_b
        summary[arm_name] = per_b

    transfer_vs_self = {}
    for b in (20, 100, 500):
        pa = df_lora[(df_lora.arm == "LORA_A") & (df_lora.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        pt = df_lora[(df_lora.arm == "LORA_transfer") & (df_lora.budget == b)].sort_values("seed").precision_at_K.to_numpy()
        transfer_vs_self[f"b{b}"] = paired_summary(pt - pa, pt, pa)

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
        "_script": "pipeline/run_lora_gpu.py",
        "_commit": commit,
        "_dirty_files_at_start": [],
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_gpu": gpu_name,
        "_model": model_name,
        "_lora_config": {"r": 8, "lora_alpha": 16, "target_modules": ["query", "key", "value"],
                         "trainable_params": n_train_params, "total_params": n_total_params},
        "_n_seeds": LORA_SEEDS,
        "_label_status": "EXPLORATORY, post hoc end-to-end ESM-2 150M LoRA warm-start transfer and proximity controls.",
        "summary": summary,
        "transfer_vs_lora_A": transfer_vs_self,
        "proximity_controls": prox_sum,
    }
    (out_dir / "R-PLM_LORA_S1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== R-PLM_LORA_S1 SUMMARY ===")
    for an, per_b in summary.items():
        print(f"  {an}: " + " | ".join(f"{bk}:{v['mean_enrichment']:.3f}x (R2={v['mean_r2']:+.3f})" for bk, v in per_b.items()))
    print("  Prox g=100 stripped:", round(prox_sum["stripped_dH_ge_2"]["g100"]["mean_enrichment"], 4),
          "| restored:", round(prox_sum["restored_posmatched"]["g100"]["mean_enrichment"], 4),
          "| diff:", round(prox_sum["g100_restored_minus_stripped"]["mean_diff"], 4),
          "CI:", [round(prox_sum["g100_restored_minus_stripped"]["ci_lo"], 4),
                  round(prox_sum["g100_restored_minus_stripped"]["ci_hi"], 4)], flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out_runs"))
    ap.add_argument("--commit", type=str, default="UNKNOWN")
    args = ap.parse_args()
    return run_gpu(args.bundle, args.out_dir, args.commit)


if __name__ == "__main__":
    raise SystemExit(main())
