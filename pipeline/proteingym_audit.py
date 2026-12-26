#!/usr/bin/env python3
"""
pipeline/proteingym_audit.py — Exact Hamming-1 proximity audit (f_H1, d_H <= 1) and
within-assay stratified accuracy gap (Delta rho = rho_near - rho_far) across all 69
multi-mutant deep mutational scanning assays in ProteinGym v1.3.

Evaluates two official/natural partitions on every assay:
  1. `fold_rand_multiples`: ProteinGym v1.3 official 5-fold random CV (out-of-fold
     classification strictly against each fold's 4/5 training set).
  2. `depth_1_vs_multi`: Mutational-depth extrapolation (train on mutation_depth == 1,
     test on mutation_depth >= 2).

Baseline model: Sparse one-hot residue-substitution Ridge regression with 3-fold inner
cross-validation over alpha in {0.1, 1.0, 10.0, 100.0}.

Outputs:
  results/runs/R-PGYM_AUDIT.json
  results/runs/R-PGYM_AUDIT_per_assay.csv
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS=1)

BENCH = ROOT / "results" / "benchmarks"
ZIP_PATH = BENCH / "proteingym_v1.3_multiples.zip"
OUT = ROOT / "results" / "runs" / "R-PGYM_AUDIT.json"
OUT_CSV = ROOT / "results" / "runs" / "R-PGYM_AUDIT_per_assay.csv"

MIN_STRATUM = 20
N_BOOT = 1000
SEED_BOOT = 20261125
TOK_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")


def git_state() -> tuple[str, list[str]]:
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        por = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def parse_mutant(mut_str: str) -> tuple[tuple[int, str], ...]:
    """Parse ProteinGym mutant string (e.g. 'A12C:G45T') into canonical sorted (pos, mut_aa) tuples."""
    s = str(mut_str).strip()
    if not s or s.upper() == "WT":
        return ()
    items = []
    seen_pos = set()
    for tok in s.split(":"):
        m = TOK_RE.match(tok.strip())
        if not m:
            raise ValueError(f"Unexpected mutant token {tok!r} in {mut_str!r}")
        wt, pos_s, mut = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
        if pos_s in seen_pos:
            raise ValueError(f"Duplicate position {pos_s} in {mut_str!r}")
        seen_pos.add(pos_s)
        if wt != mut:
            items.append((pos_s, mut))
    items.sort(key=lambda x: x[0])
    return tuple(items)


def _mut_tuple_hamming(a: tuple[tuple[int, str], ...], b: tuple[tuple[int, str], ...]) -> int:
    """Exact Hamming distance between two canonical mutation tuples assuming identical WT background."""
    i, j = 0, 0
    na, nb = len(a), len(b)
    d = 0
    while i < na and j < nb:
        pa, ma = a[i]
        pb, mb = b[j]
        if pa == pb:
            if ma != mb:
                d += 1
            i += 1
            j += 1
        elif pa < pb:
            d += 1
            i += 1
        else:
            d += 1
            j += 1
    d += (na - i) + (nb - j)
    return d


def classify_mut_dH1(
    train_muts: list[tuple[tuple[int, str], ...]],
    test_muts: list[tuple[tuple[int, str], ...]],
) -> np.ndarray:
    """Exact Hamming distance tier classification on canonical mutation tuples: 0, 1, or 2 (>=2)."""
    exact_set = set(train_muts)
    drop1_set: set[tuple[tuple[int, str], ...]] = set()
    pos_drop_set: set[tuple[int, tuple[tuple[int, str], ...]]] = set()
    for t in exact_set:
        lt = len(t)
        for i in range(lt):
            sub = t[:i] + t[i + 1:]
            drop1_set.add(sub)
            pos_drop_set.add((t[i][0], sub))

    tiers = np.full(len(test_muts), 2, dtype=np.int8)
    for idx, q in enumerate(test_muts):
        if q in exact_set:
            tiers[idx] = 0
            continue
        if q in drop1_set:
            tiers[idx] = 1
            continue
        lq = len(q)
        hit = False
        for i in range(lq):
            sub = q[:i] + q[i + 1:]
            if sub in exact_set or (q[i][0], sub) in pos_drop_set:
                hit = True
                break
        if hit:
            tiers[idx] = 1
    return tiers


def verify_assay_hamming(
    muts: list[tuple[tuple[int, str], ...]],
    seqs: list[str],
    assay_name: str,
) -> None:
    """Verify canonical mutation-tuple Hamming matches full-sequence Hamming and test classifier."""
    lens = {len(s) for s in seqs}
    if len(lens) != 1:
        raise AssertionError(f"{assay_name}: non-constant sequence lengths {lens}")
    rng = np.random.default_rng(42)
    n = len(muts)
    # 1. Pairwise check (including close depth-1 pairs if present + random pairs)
    n_pairs = min(400, n * n)
    idx_a = rng.integers(0, n, size=n_pairs)
    idx_b = rng.integers(0, n, size=n_pairs)
    for ia, ib in zip(idx_a, idx_b):
        sa, sb = seqs[int(ia)], seqs[int(ib)]
        d_seq = sum(ca != cb for ca, cb in zip(sa, sb))
        d_mut = _mut_tuple_hamming(muts[int(ia)], muts[int(ib)])
        if d_seq != d_mut:
            raise AssertionError(
                f"{assay_name}: sequence vs tuple Hamming mismatch at ({ia}, {ib}): "
                f"d_seq={d_seq}, d_mut={d_mut}"
            )
    # 2. Classifier self-check vs brute-force sequence Hamming on a subsample
    sub_tr_i = rng.choice(n, size=min(400, n), replace=False)
    sub_te_i = rng.choice(n, size=min(40, n), replace=False)
    sub_tr = [muts[int(i)] for i in sub_tr_i]
    sub_te = [muts[int(i)] for i in sub_te_i]
    seq_tr = [seqs[int(i)] for i in sub_tr_i]
    seq_te = [seqs[int(i)] for i in sub_te_i]
    got = classify_mut_dH1(sub_tr, sub_te)
    for k, sq in enumerate(seq_te):
        min_d = min(sum(a != b for a, b in zip(sq, st)) for st in seq_tr)
        exp = 0 if min_d == 0 else (1 if min_d == 1 else 2)
        if int(got[k]) != exp:
            raise AssertionError(f"{assay_name}: classifier mismatch got={got[k]}, seq_DP={exp}")


def build_sparse_onehot(muts: list[tuple[tuple[int, str], ...]]) -> csr_matrix:
    """Build CSR sparse one-hot mutation matrix from canonical mutation tuples."""
    vocab: dict[tuple[int, str], int] = {}
    indptr = [0]
    indices: list[int] = []
    for t in muts:
        for tok in t:
            col = vocab.get(tok)
            if col is None:
                col = len(vocab)
                vocab[tok] = col
            indices.append(col)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(muts), max(1, len(vocab))),
    )


def select_alpha_cv(X_tr: csr_matrix, y_tr: np.ndarray) -> float:
    """Select Ridge alpha via 3-fold inner CV (subsampled to 15k if larger)."""
    if X_tr.shape[0] > 15000:
        cv_idx = np.random.default_rng(0).choice(X_tr.shape[0], size=15000, replace=False)
        X_cv, y_cv = X_tr[cv_idx], y_tr[cv_idx]
    else:
        X_cv, y_cv = X_tr, y_tr

    alphas = (0.1, 1.0, 10.0, 100.0)
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    best_a, best_s = 1.0, -1e18
    for a in alphas:
        scores = []
        for tr, va in kf.split(X_cv):
            m = Ridge(alpha=a, solver="lsqr", tol=1e-3)
            m.fit(X_cv[tr], y_cv[tr])
            pred = m.predict(X_cv[va])
            ss_res = float(np.sum((y_cv[va] - pred) ** 2))
            ss_tot = float(np.sum((y_cv[va] - y_cv[va].mean()) ** 2))
            scores.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        ms = float(np.mean(scores))
        if ms > best_s:
            best_s = ms
            best_a = a
    return best_a


def fit_ridge_cv(X_tr: csr_matrix, y_tr: np.ndarray, X_te: csr_matrix, fixed_alpha: float | None = None) -> tuple[np.ndarray, float]:
    """Fit sparse Ridge regression on 100% of X_tr (selecting alpha once via inner CV if needed)."""
    alpha = select_alpha_cv(X_tr, y_tr) if fixed_alpha is None else fixed_alpha
    m = Ridge(alpha=alpha, solver="lsqr", tol=1e-3)
    m.fit(X_tr, y_tr)
    return m.predict(X_te), alpha


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return float("nan")
    rx = rankdata(y_true)
    ry = rankdata(y_pred)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0 else float("nan")


def eval_stratified(
    y: np.ndarray,
    pred: np.ndarray,
    near_mask: np.ndarray,
    seed: int,
) -> dict:
    n_tot = len(y)
    n_near = int(near_mask.sum())
    n_far = n_tot - n_near
    f_h1_pct = 100.0 * float(near_mask.mean())
    rho_all = safe_spearman(y, pred)

    n_boot = 0
    if n_near >= MIN_STRATUM and n_far >= MIN_STRATUM:
        y_n, p_n = y[near_mask], pred[near_mask]
        y_f, p_f = y[~near_mask], pred[~near_mask]
        rho_near = safe_spearman(y_n, p_n)
        rho_far = safe_spearman(y_f, p_f)
        delta = (
            float(rho_near - rho_far)
            if not (np.isnan(rho_near) or np.isnan(rho_far))
            else None
        )
        ci_lo = ci_hi = None
        if delta is not None:
            n_boot = 200 if max(n_near, n_far) > 25000 else 1000
            rng = np.random.default_rng(seed)
            gs = []
            for _ in range(n_boot):
                i1 = rng.integers(0, n_near, n_near)
                i2 = rng.integers(0, n_far, n_far)
                s1 = safe_spearman(y_n[i1], p_n[i1])
                s2 = safe_spearman(y_f[i2], p_f[i2])
                if not (np.isnan(s1) or np.isnan(s2)):
                    gs.append(float(s1 - s2))
            if gs:
                ci_lo = round(float(np.percentile(gs, 2.5)), 4)
                ci_hi = round(float(np.percentile(gs, 97.5)), 4)
    else:
        rho_near = rho_far = None
        delta = ci_lo = ci_hi = None

    return {
        "n_eval": n_tot,
        "f_H1_pct": round(f_h1_pct, 2),
        "n_near": n_near,
        "n_far": n_far,
        "rho_overall": round(rho_all, 4) if not np.isnan(rho_all) else None,
        "rho_near": round(rho_near, 4) if (rho_near is not None and not np.isnan(rho_near)) else None,
        "rho_far": round(rho_far, 4) if (rho_far is not None and not np.isnan(rho_far)) else None,
        "delta_rho": round(delta, 4) if delta is not None else None,
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
        "n_boot": n_boot,
    }


def summarize_scheme(entries: list[dict], scheme_key: str) -> dict:
    sub = [e[scheme_key] for e in entries]
    f_vals = np.array([s["f_H1_pct"] for s in sub], dtype=np.float64)
    rhos = np.array([s["rho_overall"] for s in sub if s["rho_overall"] is not None], dtype=np.float64)

    strat = [
        s for s in sub
        if s["delta_rho"] is not None and s["rho_near"] is not None and s["rho_far"] is not None
    ]
    deltas = np.array([s["delta_rho"] for s in strat], dtype=np.float64)
    r_near = np.array([s["rho_near"] for s in strat], dtype=np.float64)
    r_far = np.array([s["rho_far"] for s in strat], dtype=np.float64)
    ci_pos = sum(1 for s in strat if s["ci_95_lo"] is not None and s["ci_95_lo"] > 0.0)
    near_gt_far = int((deltas > 0).sum())

    if len(deltas) >= 10:
        w_stat = float(wilcoxon(deltas, alternative="two-sided").pvalue)
    else:
        w_stat = None

    n_assays = len(sub)
    n_over_5 = int((f_vals > 5.0).sum())
    return {
        "n_assays": n_assays,
        "n_over_5pct": n_over_5,
        "pct_over_5pct": round(100.0 * n_over_5 / n_assays, 1) if n_assays else 0.0,
        "med_f_H1_pct": round(float(np.median(f_vals)), 2),
        "iqr_lo_f_H1_pct": round(float(np.percentile(f_vals, 25)), 2),
        "iqr_hi_f_H1_pct": round(float(np.percentile(f_vals, 75)), 2),
        "min_f_H1_pct": round(float(np.min(f_vals)), 2),
        "max_f_H1_pct": round(float(np.max(f_vals)), 2),
        "n_strat": len(strat),
        "n_near_gt_far": near_gt_far,
        "pct_near_gt_far": round(100.0 * near_gt_far / len(strat), 1) if strat else 0.0,
        "n_ci_pos": ci_pos,
        "med_rho_overall": round(float(np.median(rhos)), 4) if len(rhos) else None,
        "med_rho_near": round(float(np.median(r_near)), 4) if len(r_near) else None,
        "med_rho_far": round(float(np.median(r_far)), 4) if len(r_far) else None,
        "med_delta_rho": round(float(np.median(deltas)), 4) if len(deltas) else None,
        "mean_delta_rho": round(float(np.mean(deltas)), 4) if len(deltas) else None,
        "wilcoxon_p": w_stat,
    }


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    per_assay: dict[str, dict] = {}
    csv_rows: list[dict] = []
    total_rows = 0

    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        for idx, member in enumerate(names):
            assay = Path(member).stem
            df = pd.read_csv(io.BytesIO(zf.read(member)))
            n_rows = len(df)
            total_rows += n_rows
            mut_strs = df["mutant"].astype(str).tolist()
            seqs = df["mutated_sequence"].astype(str).tolist()
            muts = [parse_mutant(m) for m in mut_strs]
            verify_assay_hamming(muts, seqs, assay)

            y = df["DMS_score"].to_numpy(dtype=np.float64)
            depths = df["mutation_depth"].to_numpy(dtype=np.int32)
            folds = df["fold_rand_multiples"].to_numpy(dtype=np.int32)
            X = build_sparse_onehot(muts)

            # Scheme 1: Official 5-fold random CV (fold_rand_multiples)
            oof_pred = np.empty(n_rows, dtype=np.float64)
            oof_near = np.zeros(n_rows, dtype=bool)
            fold_f_h1 = []
            rand_alpha = None
            for f in sorted(np.unique(folds).tolist()):
                tr_mask = folds != f
                te_mask = folds == f
                tr_i = np.where(tr_mask)[0]
                te_i = np.where(te_mask)[0]
                oof_pred[te_i], rand_alpha = fit_ridge_cv(X[tr_i], y[tr_i], X[te_i], rand_alpha)
                tr_muts = [muts[i] for i in tr_i]
                te_muts = [muts[i] for i in te_i]
                tiers = classify_mut_dH1(tr_muts, te_muts)
                near_f = tiers <= 1
                oof_near[te_i] = near_f
                fold_f_h1.append(100.0 * float(near_f.mean()))

            res_rand = eval_stratified(y, oof_pred, oof_near, SEED_BOOT + idx * 2)
            res_rand["mean_fold_f_H1_pct"] = round(float(np.mean(fold_f_h1)), 2)

            # Scheme 2: Mutational-depth extrapolation (depth == 1 -> depth >= 2)
            tr_d1 = np.where(depths == 1)[0]
            te_dm = np.where(depths >= 2)[0]
            pred_dm, _ = fit_ridge_cv(X[tr_d1], y[tr_d1], X[te_dm])
            tiers_dm = classify_mut_dH1([muts[i] for i in tr_d1], [muts[i] for i in te_dm])
            res_depth = eval_stratified(y[te_dm], pred_dm, tiers_dm <= 1, SEED_BOOT + idx * 2 + 1)
            res_depth["n_train_d1"] = int(len(tr_d1))

            entry = {
                "assay": assay,
                "n_rows": n_rows,
                "seq_len": len(seqs[0]),
                "max_depth": int(depths.max()),
                "n_depth1": int(len(tr_d1)),
                "n_depth_ge2": int(len(te_dm)),
                "n_features": int(X.shape[1]),
                "fold_rand_multiples": res_rand,
                "depth_1_vs_multi": res_depth,
            }
            per_assay[assay] = entry
            csv_rows.append({
                "assay": assay,
                "n_rows": n_rows,
                "seq_len": len(seqs[0]),
                "max_depth": int(depths.max()),
                "n_depth1": int(len(tr_d1)),
                "n_depth_ge2": int(len(te_dm)),
                "rand_f_H1_pct": res_rand["f_H1_pct"],
                "rand_rho_all": res_rand["rho_overall"],
                "rand_rho_near": res_rand["rho_near"],
                "rand_rho_far": res_rand["rho_far"],
                "rand_delta_rho": res_rand["delta_rho"],
                "rand_ci_lo": res_rand["ci_95_lo"],
                "rand_ci_hi": res_rand["ci_95_hi"],
                "depth_f_H1_pct": res_depth["f_H1_pct"],
                "depth_rho_all": res_depth["rho_overall"],
                "depth_rho_near": res_depth["rho_near"],
                "depth_rho_far": res_depth["rho_far"],
                "depth_delta_rho": res_depth["delta_rho"],
                "depth_ci_lo": res_depth["ci_95_lo"],
                "depth_ci_hi": res_depth["ci_95_hi"],
            })
            print(
                f"[{idx + 1:2d}/{len(names)}] {assay:36s} n={n_rows:6d} | "
                f"rand f_H1={res_rand['f_H1_pct']:6.2f}% d={res_rand['delta_rho']} | "
                f"depth f_H1={res_depth['f_H1_pct']:6.2f}% d={res_depth['delta_rho']}",
                flush=True,
            )

    entries_list = list(per_assay.values())
    summary = {
        "n_assays": len(entries_list),
        "n_total_rows": total_rows,
        "fold_rand_multiples": summarize_scheme(entries_list, "fold_rand_multiples"),
        "depth_1_vs_multi": summarize_scheme(entries_list, "depth_1_vs_multi"),
    }

    payload = {
        "_run_id": "R-PGYM_AUDIT",
        "_script": "pipeline/proteingym_audit.py",
        "_git_commit": commit,
        "_git_dirty": dirty,
        "_timestamp_utc": t0.isoformat(),
        "_wall_seconds": round(time.perf_counter() - wall, 2),
        "summary": summary,
        "per_assay": per_assay,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)
    print(f"\nSummary: {json.dumps(summary, indent=2)}")
    print(f"Wrote {OUT} and {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
