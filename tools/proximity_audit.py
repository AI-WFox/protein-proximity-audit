#!/usr/bin/env python3
"""
proximity_audit.py — Standalone dynamic train-test sequence proximity (f_H1 / f_E1),
plate-capacity ratio (kappa = N_near / K), 5-bin nearest-neighbor distance (d = 0,1,2,3,>=4),
and distance-stratified accuracy (Delta rho) diagnostic for DMS benchmark splits.

Companion CLI tool for:
  "Dynamic Train-Test Sequence Proximity in Low-Budget Protein Fitness Prediction"

Examples:
  python tools/proximity_audit.py --train train.csv --test test.csv \\
      --seq-col sequence --label-col target --pred-col ridge_pred --pred-col hgb_pred \\
      --plate-size 96

  python tools/proximity_audit.py --data split.csv --split-col split \\
      --train-val train --test-val test --metric edit --pred-col pred

  python tools/proximity_audit.py --train train.csv --test test.csv \\
      --make-clean-split clean_train.csv --clean-mode filter_train

  python tools/proximity_audit.py --train train.csv --test test.csv \\
      --make-clean-split clean_test.csv --clean-mode filter_test

  python tools/proximity_audit.py --data all_variants.csv --metric auto \\
      --make-clean-split clean_cluster_split.csv --clean-mode cluster_split --test-frac 0.2

  python tools/proximity_audit.py --train src.csv --pool pool.csv --test test.csv \\
      --budget-eval 500 --budget-seeds 50 --plate-size 96
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _build_index(train_seqs: list[str], metric: str) -> dict:
    """Build exact hash + pigeonhole half-string index for d = 0 and d = 1 lookup."""
    uniq = list(dict.fromkeys(train_seqs))
    exact = set(uniq)
    by_len: dict[int, list[str]] = defaultdict(list)
    for s in uniq:
        by_len[len(s)].append(s)

    left_map: dict[tuple[int, str], list[str]] = defaultdict(list)
    right_map: dict[tuple[int, str], list[str]] = defaultdict(list)
    for L, seqs in by_len.items():
        mid = L // 2
        for s in seqs:
            left_map[(L, s[:mid])].append(s)
            right_map[(L, s[mid:])].append(s)

    del1: set[str] = set()
    if metric == "edit":
        for s in uniq:
            for i in range(len(s)):
                del1.add(s[:i] + s[i + 1:])

    return {
        "metric": metric,
        "exact": exact,
        "left": left_map,
        "right": right_map,
        "del1": del1,
    }


def _classify_distances(test_seqs: list[str], index: dict) -> np.ndarray:
    """Return integer distance tier per test sequence: 0 (exact), 1 (d=1), or 2 (d>=2)."""
    exact = index["exact"]
    left = index["left"]
    right = index["right"]
    del1 = index["del1"]
    metric = index["metric"]

    tiers = np.full(len(test_seqs), 2, dtype=np.int8)
    for idx, q in enumerate(test_seqs):
        if q in exact:
            tiers[idx] = 0
            continue
        L = len(q)
        mid = L // 2
        hit = False
        for t in left.get((L, q[:mid]), ()):
            diffs = 0
            for a, b in zip(q, t):
                if a != b:
                    diffs += 1
                    if diffs > 1:
                        break
            if diffs == 1:
                hit = True
                break
        if not hit:
            for t in right.get((L, q[mid:]), ()):
                diffs = 0
                for a, b in zip(q, t):
                    if a != b:
                        diffs += 1
                        if diffs > 1:
                            break
                if diffs == 1:
                    hit = True
                    break
        if not hit and metric == "edit":
            if q in del1:
                hit = True
            else:
                for i in range(L):
                    if (q[:i] + q[i + 1:]) in exact:
                        hit = True
                        break
        if hit:
            tiers[idx] = 1
    return tiers


def _exact_min_hamming_array(test_seqs: list[str], train_seqs: list[str], chunk: int = 512) -> np.ndarray:
    """Vectorized exact minimum Hamming distance per test sequence for equal-length sequences."""
    if not test_seqs or not train_seqs:
        return np.full(len(test_seqs), 4, dtype=np.int32)
    L = len(test_seqs[0])
    A_te = np.frombuffer("".join(test_seqs).encode("ascii"), dtype=np.uint8).reshape(len(test_seqs), L)
    A_tr = np.frombuffer("".join(train_seqs).encode("ascii"), dtype=np.uint8).reshape(len(train_seqs), L)
    # Remove duplicate train rows for speed
    A_tr = np.unique(A_tr, axis=0)
    # Keep only variable columns across union
    ref = A_tr[0]
    var_mask = (A_tr != ref[None, :]).any(axis=0) | (A_te != ref[None, :]).any(axis=0)
    V_te = A_te[:, var_mask]
    V_tr = A_tr[:, var_mask]
    if V_te.shape[1] == 0:
        return np.zeros(len(test_seqs), dtype=np.int32)
    # Use sparse match algebra when sequence count * length is sizable, else direct broadcast
    n_te, n_tr, d = V_te.shape[0], V_tr.shape[0], V_te.shape[1]
    if n_tr <= 4000 and d <= 60:
        d_min = np.full(n_te, d, dtype=np.int32)
        for s in range(0, n_te, chunk):
            e = min(n_te, s + chunk)
            dists = (V_te[s:e, None, :] != V_tr[None, :, :]).sum(axis=2)
            d_min[s:e] = dists.min(axis=1)
        return d_min
    # Sparse WT-relative exact algebra: d_H(a,b) = m_a + m_b - M_a @ M_b.T - X_a @ X_b.T
    from scipy.sparse import csr_matrix
    ref_v = V_tr[0]
    mut_tr = V_tr != ref_v[None, :]
    mut_te = V_te != ref_v[None, :]
    m_tr = mut_tr.sum(axis=1).astype(np.int32)
    m_te = mut_te.sum(axis=1).astype(np.int32)
    M_tr_T = csr_matrix(mut_tr.astype(np.float32)).T.tocsr()
    # One-hot encode non-ref symbols per column
    uniq_vals = np.unique(np.concatenate([V_tr, V_te], axis=0))
    val_map = {int(v): k for k, v in enumerate(uniq_vals)}
    n_sym = len(uniq_vals)
    tr_r, tr_c = np.nonzero(mut_tr)
    tr_s = np.array([val_map[int(v)] for v in V_tr[tr_r, tr_c]], dtype=np.int32)
    X_tr_T = csr_matrix(
        (np.ones(len(tr_r), dtype=np.float32), (tr_r, tr_c * n_sym + tr_s)),
        shape=(n_tr, d * n_sym),
    ).T.tocsr()
    te_r, te_c = np.nonzero(mut_te)
    te_s = np.array([val_map[int(v)] for v in V_te[te_r, te_c]], dtype=np.int32)
    X_te = csr_matrix(
        (np.ones(len(te_r), dtype=np.float32), (te_r, te_c * n_sym + te_s)),
        shape=(n_te, d * n_sym),
    )
    M_te = csr_matrix(mut_te.astype(np.float32))
    d_min = np.full(n_te, d, dtype=np.int32)
    for s in range(0, n_te, chunk):
        e = min(n_te, s + chunk)
        pos_ov = (M_te[s:e] @ M_tr_T).toarray()
        sym_ov = (X_te[s:e] @ X_tr_T).toarray()
        dists = (m_te[s:e, None] + m_tr[None, :]) - pos_ov - sym_ov
        d_min[s:e] = np.rint(dists.min(axis=1)).astype(np.int32)
    return d_min


def _classify_distance_bins(
    test_seqs: list[str],
    train_seqs: list[str],
    metric: str,
    index: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Return distance array and 5-bin summary (d=0, 1, 2, 3, >=4 for Hamming; 3-tier for edit)."""
    n_test = len(test_seqs)
    if metric == "hamming":
        dists = _exact_min_hamming_array(test_seqs, train_seqs)
        c0 = int((dists == 0).sum())
        c1 = int((dists == 1).sum())
        c2 = int((dists == 2).sum())
        c3 = int((dists == 3).sum())
        c4p = int((dists >= 4).sum())
        bins = {
            "bin_mode": "5-bin",
            "d0": c0, "d0_pct": 100.0 * c0 / n_test if n_test else 0.0,
            "d1": c1, "d1_pct": 100.0 * c1 / n_test if n_test else 0.0,
            "d2": c2, "d2_pct": 100.0 * c2 / n_test if n_test else 0.0,
            "d3": c3, "d3_pct": 100.0 * c3 / n_test if n_test else 0.0,
            "d_ge4": c4p, "d_ge4_pct": 100.0 * c4p / n_test if n_test else 0.0,
        }
        return dists, bins
    idx = index if index is not None else _build_index(train_seqs, metric)
    tiers = _classify_distances(test_seqs, idx)
    c0 = int((tiers == 0).sum())
    c1 = int((tiers == 1).sum())
    c2p = int((tiers >= 2).sum())
    bins = {
        "bin_mode": "3-tier",
        "d0": c0, "d0_pct": 100.0 * c0 / n_test if n_test else 0.0,
        "d1": c1, "d1_pct": 100.0 * c1 / n_test if n_test else 0.0,
        "d_ge2": c2p, "d_ge2_pct": 100.0 * c2p / n_test if n_test else 0.0,
    }
    return tiers, bins


def _spearman(y: np.ndarray, p: np.ndarray) -> float:
    valid = np.isfinite(y) & np.isfinite(p)
    yv, pv = y[valid], p[valid]
    if len(yv) < 3 or np.std(yv) == 0.0 or np.std(pv) == 0.0:
        return float("nan")
    return float(spearmanr(yv, pv).statistic)


def _stratified_eval(
    y: np.ndarray,
    pred: np.ndarray,
    tiers: np.ndarray,
    min_stratum: int,
    n_boot: int,
    seed: int,
) -> dict:
    valid = np.isfinite(y) & np.isfinite(pred)
    n_dropped_nan = int((~valid).sum())
    yv, pv, tv = y[valid], pred[valid], tiers[valid]
    near_mask = tv <= 1
    far_mask = tv >= 2
    n_near = int(near_mask.sum())
    n_far = int(far_mask.sum())

    rho_all = _spearman(yv, pv)
    rho_near = _spearman(yv[near_mask], pv[near_mask]) if n_near >= min_stratum else None
    rho_far = _spearman(yv[far_mask], pv[far_mask]) if n_far >= min_stratum else None

    delta = None
    ci_lo = None
    ci_hi = None
    if (
        rho_near is not None
        and rho_far is not None
        and not np.isnan(rho_near)
        and not np.isnan(rho_far)
    ):
        delta = float(rho_near - rho_far)
        if n_boot > 0:
            rng = np.random.default_rng(seed)
            y_n, p_n = yv[near_mask], pv[near_mask]
            y_f, p_f = yv[far_mask], pv[far_mask]
            boots = []
            for _ in range(n_boot):
                in_ = rng.integers(0, n_near, size=n_near)
                if_ = rng.integers(0, n_far, size=n_far)
                rn = _spearman(y_n[in_], p_n[in_])
                rf = _spearman(y_f[if_], p_f[if_])
                if not (np.isnan(rn) or np.isnan(rf)):
                    boots.append(rn - rf)
            if boots:
                ci_lo = float(np.percentile(boots, 2.5))
                ci_hi = float(np.percentile(boots, 97.5))

    return {
        "n_test": int(len(yv)),
        "n_dropped_nonfinite": n_dropped_nan,
        "n_near": n_near,
        "n_far": n_far,
        "rho_overall": None if np.isnan(rho_all) else rho_all,
        "rho_near": None if rho_near is None or np.isnan(rho_near) else rho_near,
        "rho_far": None if rho_far is None or np.isnan(rho_far) else rho_far,
        "delta_rho": delta,
        "ci_95_lo": ci_lo,
        "ci_95_hi": ci_hi,
    }


def _paired_diff_ci(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_boot: int, seed: int) -> dict:
    valid = np.isfinite(y) & np.isfinite(p1) & np.isfinite(p2)
    yv, p1v, p2v = y[valid], p1[valid], p2[valid]
    r1 = _spearman(yv, p1v)
    r2 = _spearman(yv, p2v)
    if np.isnan(r1) or np.isnan(r2):
        return {"diff": None, "ci_95_lo": None, "ci_95_hi": None, "sig": False}
    diff = float(r1 - r2)
    if n_boot <= 0:
        return {"diff": diff, "ci_95_lo": None, "ci_95_hi": None, "sig": False}
    rng = np.random.default_rng(seed)
    n = len(yv)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s1 = _spearman(yv[idx], p1v[idx])
        s2 = _spearman(yv[idx], p2v[idx])
        if not (np.isnan(s1) or np.isnan(s2)):
            boots.append(s1 - s2)
    if not boots:
        return {"diff": diff, "ci_95_lo": None, "ci_95_hi": None, "sig": False}
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return {"diff": diff, "ci_95_lo": lo, "ci_95_hi": hi, "sig": bool(lo > 0 or hi < 0)}


def _ranking_summary(
    models: dict[str, dict],
    y: np.ndarray | None = None,
    preds: dict[str, np.ndarray] | None = None,
    tiers: np.ndarray | None = None,
    min_stratum: int = 20,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Summarize winner shifts across overall, near (d<=1), and far (d>=2) strata
    with optional paired bootstrap CIs for top-1 and pairwise reversals."""
    def _pick(key: str) -> tuple[str | None, dict[str, float]]:
        vals = {
            m: float(res[key])
            for m, res in models.items()
            if res.get(key) is not None and not np.isnan(res[key])
        }
        if len(vals) < 2:
            return None, vals
        return max(vals, key=lambda m: vals[m]), vals

    w_ov, s_ov = _pick("rho_overall")
    w_nr, s_nr = _pick("rho_near")
    w_fr, s_fr = _pick("rho_far")
    comparable = (w_nr is not None) and (w_fr is not None)
    nf_flip = bool(comparable and w_nr != w_fr)
    of_flip = bool(comparable and w_ov != w_fr)
    simpson = bool(comparable and w_nr == w_fr and w_ov != w_nr)

    pairwise_cis: dict[str, dict] = {}
    any_pairwise_supported = False
    pair_lookup: dict[frozenset[str], dict] = {}
    if y is not None and preds is not None and tiers is not None and len(preds) >= 2:
        near_mask = tiers <= 1
        far_mask = tiers >= 2
        names = list(preds.keys())
        pair_i = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                m1, m2 = names[i], names[j]
                p1, p2 = preds[m1], preds[m2]
                ov_ci = _paired_diff_ci(y, p1, p2, n_boot, seed + 100 + pair_i)
                nr_ci = (
                    _paired_diff_ci(y[near_mask], p1[near_mask], p2[near_mask], n_boot, seed + 200 + pair_i)
                    if int(near_mask.sum()) >= min_stratum else None
                )
                fr_ci = (
                    _paired_diff_ci(y[far_mask], p1[far_mask], p2[far_mask], n_boot, seed + 300 + pair_i)
                    if int(far_mask.sum()) >= min_stratum else None
                )
                if nr_ci and fr_ci and nr_ci["diff"] is not None and fr_ci["diff"] is not None:
                    pt_flip = (nr_ci["diff"] > 0 and fr_ci["diff"] < 0) or (nr_ci["diff"] < 0 and fr_ci["diff"] > 0)
                    sig_flip = bool(pt_flip and nr_ci["sig"] and fr_ci["sig"])
                    ov_diff = ov_ci["diff"] if ov_ci else None
                    simpson_pair = (
                        ov_diff is not None
                        and not pt_flip
                        and ((ov_diff > 0 and nr_ci["diff"] < 0 and fr_ci["diff"] < 0)
                             or (ov_diff < 0 and nr_ci["diff"] > 0 and fr_ci["diff"] > 0))
                    )
                    simpson_sig = bool(simpson_pair and ov_ci["sig"] and nr_ci["sig"] and fr_ci["sig"])
                    if sig_flip or simpson_sig:
                        status = "statistically_supported"
                        any_pairwise_supported = True
                    elif pt_flip or simpson_pair:
                        status = "point_estimate_only"
                    else:
                        status = "no_reversal"
                else:
                    status = "not_comparable"
                entry = {
                    "overall": ov_ci,
                    "near": nr_ci,
                    "far": fr_ci,
                    "reversal_status": status,
                }
                pairwise_cis[f"{m1}_minus_{m2}"] = entry
                pair_lookup[frozenset((m1, m2))] = entry
                pair_i += 1

    # Headline top-1 classification checks the actual winning pair(s), never an unrelated non-winning pair
    top1_supported = False
    if nf_flip and w_nr is not None and w_fr is not None:
        pe = pair_lookup.get(frozenset((w_nr, w_fr)))
        if pe and pe["near"] and pe["far"] and pe["near"]["sig"] and pe["far"]["sig"]:
            top1_supported = True
    elif simpson and w_ov is not None and w_fr is not None:
        pe = pair_lookup.get(frozenset((w_ov, w_fr)))
        if pe and pe["overall"] and pe["far"] and pe["overall"]["sig"] and pe["far"]["sig"]:
            top1_supported = True
    elif of_flip and w_ov is not None and w_fr is not None:
        pe = pair_lookup.get(frozenset((w_ov, w_fr)))
        if pe and pe["overall"] and pe["far"] and pe["overall"]["sig"] and pe["far"]["sig"]:
            top1_supported = True

    any_top1_reversal = bool(nf_flip or of_flip)
    return {
        "n_models": len(models),
        "winner_overall": w_ov,
        "winner_near": w_nr,
        "winner_far": w_fr,
        "both_strata_comparable": comparable,
        "near_vs_far_winner_flip": nf_flip,
        "overall_vs_far_winner_flip": of_flip,
        "simpson_reversal": simpson,
        "any_reversal": any_top1_reversal,
        "any_pairwise_supported_reversal": any_pairwise_supported,
        "reversal_classification": (
            "statistically_supported" if top1_supported
            else ("point_estimate_only" if any_top1_reversal else "no_reversal")
        ),
        "pairwise_paired_bootstrap_cis": pairwise_cis,
        "scores_overall": s_ov,
        "scores_near": s_nr,
        "scores_far": s_fr,
    }


def _build_clean_split_filter_test(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    train_seqs: list[str],
    test_seqs: list[str],
    tiers: np.ndarray,
    metric: str,
) -> tuple[pd.DataFrame, dict]:
    """Keep all training rows and drop near (d<=1) test rows."""
    keep_mask = tiers >= 2
    clean_test_seqs = [s for s, k in zip(test_seqs, keep_mask) if k]
    idx = _build_index(train_seqs, metric)
    verify_tiers = _classify_distances(clean_test_seqs, idx) if clean_test_seqs else np.empty(0, dtype=np.int8)
    near_after = int((verify_tiers <= 1).sum())
    if near_after != 0:
        raise RuntimeError(f"Clean filter_test verification failed: {near_after} near rows remain")

    tr_out = tr.copy()
    tr_out["clean_split"] = "train"
    te_out = te.copy()
    te_out["clean_split"] = np.where(keep_mask, "test_clean", "test_dropped_near")
    combined = pd.concat([tr_out, te_out], ignore_index=True)

    meta = {
        "mode": "filter_test",
        "metric": metric,
        "n_train_kept": int(len(tr_out)),
        "n_test_original": int(len(te_out)),
        "n_test_clean": int(keep_mask.sum()),
        "n_test_dropped_near": int((~keep_mask).sum()),
        "retained_pct": 100.0 * float(keep_mask.mean()) if len(te_out) else 0.0,
        "verified_near_pct_after": 0.0,
    }
    return combined, meta


def _build_clean_split_filter_train(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    train_seqs: list[str],
    test_seqs: list[str],
    metric: str,
) -> tuple[pd.DataFrame, dict]:
    """Keep the test set 100% unchanged and drop training rows within d<=1 of any test variant."""
    te_idx = _build_index(test_seqs, metric)
    tr_tiers = _classify_distances(train_seqs, te_idx)
    keep_tr = tr_tiers >= 2
    clean_train_seqs = [s for s, k in zip(train_seqs, keep_tr) if k]

    # Verify symmetry: zero test rows have a d<=1 neighbor in the kept training set
    if clean_train_seqs:
        verify_idx = _build_index(clean_train_seqs, metric)
        verify_tiers = _classify_distances(test_seqs, verify_idx)
        near_after = int((verify_tiers <= 1).sum())
        if near_after != 0:
            raise RuntimeError(f"Clean filter_train verification failed: {near_after} near rows remain")
    else:
        near_after = 0

    tr_out = tr.copy()
    tr_out["clean_split"] = np.where(keep_tr, "train_clean", "train_dropped_near")
    te_out = te.copy()
    te_out["clean_split"] = "test_unchanged"
    combined = pd.concat([tr_out, te_out], ignore_index=True)

    meta = {
        "mode": "filter_train",
        "metric": metric,
        "n_train_original": int(len(tr_out)),
        "n_train_clean": int(keep_tr.sum()),
        "n_train_dropped_near": int((~keep_tr).sum()),
        "train_retained_pct": 100.0 * float(keep_tr.mean()) if len(tr_out) else 0.0,
        "n_test_unchanged": int(len(te_out)),
        "verified_near_pct_after": 0.0,
        "verified_near_count_after": near_after,
    }
    return combined, meta


def _build_clean_split_cluster(
    df_all: pd.DataFrame,
    seqs_all: list[str],
    metric: str,
    test_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Partition sequences into connected components at d<=1 so cross-split d<=1 is 0%."""
    uniq = list(dict.fromkeys(seqs_all))
    seq_to_id = {s: i for i, s in enumerate(uniq)}
    n = len(uniq)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_len: dict[int, list[str]] = defaultdict(list)
    for s in uniq:
        by_len[len(s)].append(s)

    left_map: dict[tuple[int, str], list[str]] = defaultdict(list)
    right_map: dict[tuple[int, str], list[str]] = defaultdict(list)
    for L, group in by_len.items():
        mid = L // 2
        for s in group:
            left_map[(L, s[:mid])].append(s)
            right_map[(L, s[mid:])].append(s)

    for bucket_map in (left_map, right_map):
        for (_, _), bucket in bucket_map.items():
            if len(bucket) < 2:
                continue
            for i in range(len(bucket)):
                sa = bucket[i]
                ia = seq_to_id[sa]
                for j in range(i + 1, len(bucket)):
                    sb = bucket[j]
                    diffs = 0
                    for a, b in zip(sa, sb):
                        if a != b:
                            diffs += 1
                            if diffs > 1:
                                break
                    if diffs == 1:
                        union(ia, seq_to_id[sb])

    if metric == "edit":
        for s in uniq:
            is_ = seq_to_id[s]
            for pos in range(len(s)):
                sub = s[:pos] + s[pos + 1:]
                j = seq_to_id.get(sub)
                if j is not None:
                    union(is_, j)

    comp_rows: dict[int, list[int]] = defaultdict(list)
    for row_idx, s in enumerate(seqs_all):
        comp_rows[find(seq_to_id[s])].append(row_idx)

    roots = sorted(comp_rows)
    if not (0.0 < test_frac < 1.0):
        raise SystemExit(f"--test-frac must be strictly between 0 and 1 (got {test_frac})")
    if len(roots) < 2:
        raise SystemExit(
            f"cluster_split requires at least 2 d<=1 connected components (found {len(roots)}); "
            "all sequences belong to a single d<=1 component so a d>=2 partition is impossible."
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(roots))
    target_n = int(round(test_frac * len(seqs_all)))
    test_indices: set[int] = set()
    n_test_comps = 0
    for idx_pos in perm:
        r = roots[int(idx_pos)]
        rows = comp_rows[r]
        # Never assign the last remaining component to test (would leave train empty)
        if n_test_comps + 1 >= len(roots):
            break
        if len(test_indices) < target_n or not test_indices:
            test_indices.update(rows)
            n_test_comps += 1
        if len(test_indices) >= target_n:
            break

    is_test = np.array([i in test_indices for i in range(len(seqs_all))], dtype=bool)
    tr_seqs = [s for s, t in zip(seqs_all, is_test) if not t]
    te_seqs = [s for s, t in zip(seqs_all, is_test) if t]
    if not tr_seqs or not te_seqs:
        raise SystemExit(
            f"cluster_split produced an empty side (train={len(tr_seqs)}, test={len(te_seqs)}); "
            "adjust --test-frac or dataset."
        )
    verify_idx = _build_index(tr_seqs, metric)
    verify_tiers = _classify_distances(te_seqs, verify_idx) if te_seqs else np.empty(0, dtype=np.int8)
    near_after = int((verify_tiers <= 1).sum())
    if near_after != 0:
        raise RuntimeError(f"Clean cluster_split verification failed: {near_after} near rows")

    out_df = df_all.copy()
    out_df["clean_split"] = np.where(is_test, "test_clean", "train")
    out_df["near_component_id"] = [find(seq_to_id[s]) for s in seqs_all]
    meta = {
        "mode": "cluster_split",
        "metric": metric,
        "n_total": int(len(seqs_all)),
        "n_unique": n,
        "n_components": len(roots),
        "n_test_components": n_test_comps,
        "n_train": int(len(tr_seqs)),
        "n_test_clean": int(len(te_seqs)),
        "test_frac_realized": float(len(te_seqs) / len(seqs_all)) if seqs_all else 0.0,
        "verified_near_pct_after": 0.0,
    }
    return out_df, meta


def _load_inputs(args: argparse.Namespace):
    if args.data:
        df = pd.read_csv(args.data)
        if args.clean_mode == "cluster_split" and args.make_clean_split and args.split_col not in df.columns:
            return df, df.iloc[0:0].copy(), None
        if args.split_col not in df.columns:
            raise SystemExit(f"Missing split column '{args.split_col}' in {args.data}")
        tr = df[df[args.split_col].astype(str) == args.train_val].copy()
        te = df[df[args.split_col].astype(str) == args.test_val].copy()
        pool = (
            df[df[args.split_col].astype(str) == args.pool_val].copy()
            if args.pool_val
            else None
        )
    else:
        if not (args.train and args.test):
            raise SystemExit("Provide either --data or both --train and --test")
        tr = pd.read_csv(args.train)
        te = pd.read_csv(args.test)
        pool = pd.read_csv(args.pool) if args.pool else None

    for name, frame in [("train", tr), ("test", te)]:
        if name == "test" and args.clean_mode == "cluster_split" and args.make_clean_split and len(te) == 0:
            continue
        if len(frame) == 0:
            raise SystemExit(f"{name} split is empty")
        if args.seq_col not in frame.columns:
            raise SystemExit(f"Missing sequence column '{args.seq_col}' in {name}")
    if args.seq_col not in tr.columns:
        raise SystemExit(f"Missing sequence column '{args.seq_col}' in train/data")
    return tr, te, pool


def _extract_seqs(frame: pd.DataFrame, seq_col: str, name: str) -> list[str]:
    raw = frame[seq_col]
    if raw.isna().any():
        n_bad = int(raw.isna().sum())
        raise SystemExit(f"Found {n_bad} missing (NaN) sequence(s) in {name}['{seq_col}']")
    seqs = raw.astype(str).str.strip().tolist()
    if any(len(s) == 0 for s in seqs):
        raise SystemExit(f"Found empty sequence string(s) in {name}['{seq_col}']")
    return seqs


def _resolve_metric(
    train_seqs: list[str],
    test_seqs: list[str],
    requested: str,
    pool_seqs: list[str] | None = None,
) -> str:
    lengths = {len(s) for s in train_seqs} | {len(s) for s in test_seqs}
    if pool_seqs:
        lengths |= {len(s) for s in pool_seqs}
    if requested == "auto":
        return "hamming" if len(lengths) == 1 else "edit"
    if requested == "hamming" and len(lengths) > 1:
        raise SystemExit(
            f"Sequences have {len(lengths)} distinct lengths {sorted(lengths)[:5]}; "
            "use --metric edit (or --metric auto) for indel-aware evaluation."
        )
    return requested


def _summarize_rates(arr: np.ndarray, plate_size: int, n_eval: int, threshold: float) -> dict:
    n_near_arr = arr * n_eval / 100.0
    kappa_arr = n_near_arr / float(plate_size) if plate_size > 0 else np.zeros_like(arr)
    return {
        "mean_near_pct": float(arr.mean()),
        "median_near_pct": float(np.median(arr)),
        "q25_near_pct": float(np.percentile(arr, 25)),
        "q75_near_pct": float(np.percentile(arr, 75)),
        "max_near_pct": float(arr.max()),
        "mean_kappa": float(kappa_arr.mean()),
        "median_kappa": float(np.median(kappa_arr)),
        "n_over_threshold": int((arr > threshold).sum()),
        "pct_over_threshold": 100.0 * float((arr > threshold).mean()),
    }


def _simulate_budget(
    train_seqs: list[str],
    test_seqs: list[str],
    pool_seqs: list[str] | None,
    metric: str,
    budget: int,
    n_seeds: int,
    threshold: float,
    plate_size: int,
    seed: int,
) -> dict:
    """Compute dynamic single-step proximity & kappa separately for T_S, T_b, and T_S U T_b."""
    rng = np.random.default_rng(seed)
    source_label = "pool"
    if pool_seqs is None:
        source_label = "held-out subset of test (no --pool supplied)"
        if len(test_seqs) <= budget:
            raise SystemExit(
                f"--budget-eval {budget} requires more than {budget} sequences when "
                "sampling from a held-out split of test; pass --pool explicitly."
            )

    if budget <= 0:
        raise SystemExit(f"--budget-eval must be positive (got {budget})")
    if n_seeds <= 0:
        raise SystemExit(f"--budget-seeds must be positive (got {n_seeds})")
    if plate_size <= 0:
        raise SystemExit(f"--plate-size must be positive (got {plate_size})")

    src_idx = _build_index(train_seqs, metric)
    src_tiers_full = _classify_distances(test_seqs, src_idx)

    rates_src = []
    rates_tb = []
    rates_un = []
    n_eval_last = len(test_seqs)
    for _ in range(n_seeds):
        if pool_seqs is not None:
            if budget > len(pool_seqs):
                raise SystemExit(f"--budget-eval {budget} exceeds pool size {len(pool_seqs)}")
            pick = rng.choice(len(pool_seqs), size=budget, replace=False)
            draw = [pool_seqs[i] for i in pick]
            eval_set = test_seqs
            src_near = src_tiers_full <= 1
        else:
            perm = rng.permutation(len(test_seqs))
            draw = [test_seqs[i] for i in perm[:budget]]
            eval_idx = perm[budget:]
            eval_set = [test_seqs[i] for i in eval_idx]
            src_near = src_tiers_full[eval_idx] <= 1
        n_eval_last = len(eval_set)
        tb_idx = _build_index(draw, metric)
        tb_near = _classify_distances(eval_set, tb_idx) <= 1
        un_near = src_near | tb_near
        rates_src.append(100.0 * float(src_near.mean()))
        rates_tb.append(100.0 * float(tb_near.mean()))
        rates_un.append(100.0 * float(un_near.mean()))

    src_arr = np.asarray(rates_src, dtype=float)
    src_mean_f = float(src_arr.mean())
    src_mean_kappa = float((src_arr * n_eval_last / 100.0).mean()) / float(plate_size)
    return {
        "budget": int(budget),
        "n_seeds": int(n_seeds),
        "n_eval": int(n_eval_last),
        "plate_size": int(plate_size),
        "pool_source": source_label,
        "source_T_S": {"near_pct": src_mean_f, "kappa": src_mean_kappa},
        "target_T_b": _summarize_rates(np.asarray(rates_tb, dtype=float), plate_size, n_eval_last, threshold),
        "union_T_S_U_T_b": _summarize_rates(np.asarray(rates_un, dtype=float), plate_size, n_eval_last, threshold),
    }


def _fmt_num(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit static/dynamic sequence proximity (f_H1 5-bin Hamming / f_E1 3-tier edit, kappa) "
                    "and distance-stratified accuracy with paired bootstrap reversal CIs."
    )
    ap.add_argument("--data", help="Combined CSV containing a split column.")
    ap.add_argument("--split-col", default="split", help="Split column name (with --data).")
    ap.add_argument("--train-val", default="train", help="Train split label (with --data).")
    ap.add_argument("--test-val", default="test", help="Test split label (with --data).")
    ap.add_argument("--pool-val", default=None, help="Optional target budget pool label (with --data).")
    ap.add_argument("--train", help="Training CSV path.")
    ap.add_argument("--test", help="Test CSV path.")
    ap.add_argument("--pool", help="Optional target budget pool CSV path.")
    ap.add_argument("--seq-col", default="sequence", help="Protein sequence column.")
    ap.add_argument("--label-col", default="target", help="Ground-truth numeric target column.")
    ap.add_argument("--pred-col", action="append", default=[], help="Prediction column (repeatable).")
    ap.add_argument("--metric", choices=("auto", "hamming", "edit"), default="auto")
    ap.add_argument("--threshold", type=float, default=5.0, help="Operational near-neighbor reference threshold (%%).")
    ap.add_argument("--plate-size", type=int, default=96, help="Screening plate capacity K for kappa = N_near / K.")
    ap.add_argument("--min-stratum", type=int, default=20, help="Min rows in near/far stratum.")
    ap.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for Delta rho and paired reversal CIs.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed.")
    ap.add_argument("--budget-eval", type=int, default=None, help="Optional target budget size to simulate.")
    ap.add_argument("--budget-seeds", type=int, default=50, help="Number of budget draws to simulate.")
    ap.add_argument("--make-clean-split", help="Optional CSV path to write a d>=2-separated split.")
    ap.add_argument(
        "--clean-mode",
        choices=("filter_test", "filter_train", "cluster_split"),
        default="filter_test",
        help="Writes a combined CSV annotated via column 'clean_split': "
             "filter_test tags d<=1 test rows as test_dropped_near; "
             "filter_train tags d<=1 train rows as train_dropped_near (test unchanged); "
             "cluster_split partitions d<=1 connected components.",
    )
    ap.add_argument("--test-frac", type=float, default=0.2, help="Target test fraction for cluster_split.")
    ap.add_argument("--json-out", "--out-json", dest="json_out", help="Optional path to write JSON report.")
    args = ap.parse_args(argv)

    if args.plate_size <= 0:
        raise SystemExit(f"--plate-size must be positive (got {args.plate_size})")
    if args.budget_eval is not None and args.budget_eval <= 0:
        raise SystemExit(f"--budget-eval must be positive (got {args.budget_eval})")
    if args.budget_seeds <= 0:
        raise SystemExit(f"--budget-seeds must be positive (got {args.budget_seeds})")

    tr, te, pool = _load_inputs(args)
    train_seqs = _extract_seqs(tr, args.seq_col, "train")
    test_seqs = _extract_seqs(te, args.seq_col, "test") if len(te) else []
    pool_seqs = _extract_seqs(pool, args.seq_col, "pool") if pool is not None else None
    metric = _resolve_metric(train_seqs, test_seqs, args.metric, pool_seqs=pool_seqs)

    if args.clean_mode == "cluster_split" and args.make_clean_split and len(te) == 0:
        clean_df, clean_meta = _build_clean_split_cluster(
            tr, train_seqs, metric, args.test_frac, args.seed
        )
        out_csv = pathlib.Path(args.make_clean_split)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(out_csv, index=False)
        print(
            f"=== Clean Split Built (cluster_split, {metric}) ===\n"
            f"Components = {clean_meta['n_components']:,} | "
            f"Train = {clean_meta['n_train']:,} | Clean test = {clean_meta['n_test_clean']:,} "
            f"({100.0 * clean_meta['test_frac_realized']:.1f}%) | "
            f"Verified cross-split d<=1: {clean_meta['verified_near_pct_after']:.2f}%\n"
            f"Wrote clean split -> {out_csv}"
        )
        if args.json_out:
            out_path = pathlib.Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"clean_split": clean_meta}, indent=2) + "\n", encoding="utf-8")
        return 0

    index = _build_index(train_seqs, metric)
    dists, dist_bins = _classify_distance_bins(test_seqs, train_seqs, metric, index=index)
    tiers = np.minimum(dists, 2).astype(np.int8)

    n_test = len(test_seqs)
    n_exact = int((tiers == 0).sum())
    n_d1 = int((tiers == 1).sum())
    n_near = n_exact + n_d1
    n_far = int((tiers >= 2).sum())
    exact_pct = 100.0 * n_exact / n_test
    near_pct = 100.0 * n_near / n_test
    f_plate_pct = 100.0 * float(args.plate_size) / n_test
    kappa = float(n_near) / float(args.plate_size) if args.plate_size > 0 else 0.0
    metric_tag = "f_H1 (Hamming <= 1)" if metric == "hamming" else "f_E1 (Edit <= 1)"

    report: dict = {
        "metric": metric,
        "metric_label": metric_tag,
        "n_train": len(train_seqs),
        "n_test": n_test,
        "distance_bins": dist_bins,
        "n_exact_d0": n_exact,
        "n_d1": n_d1,
        "n_near": n_near,
        "n_far": n_far,
        "exact_pct": exact_pct,
        "near_pct": near_pct,
        "plate_size": int(args.plate_size),
        "f_plate_pct": f_plate_pct,
        "kappa": kappa,
        "threshold_pct": args.threshold,
        "exceeds_threshold": bool(near_pct > args.threshold),
        "models": {},
    }

    print(f"=== Proximity Audit ({metric_tag}) ===")
    print(f"Train n = {len(train_seqs):,} | Test n = {n_test:,}")
    if dist_bins["bin_mode"] == "5-bin":
        print(
            f"Distance bins: d=0: {dist_bins['d0']:,} ({dist_bins['d0_pct']:.2f}%) | "
            f"d=1: {dist_bins['d1']:,} ({dist_bins['d1_pct']:.2f}%) | "
            f"d=2: {dist_bins['d2']:,} ({dist_bins['d2_pct']:.2f}%) | "
            f"d=3: {dist_bins['d3']:,} ({dist_bins['d3_pct']:.2f}%) | "
            f"d>=4: {dist_bins['d_ge4']:,} ({dist_bins['d_ge4_pct']:.2f}%)"
        )
    else:
        print(
            f"Distance tiers: d=0: {n_exact:,} ({exact_pct:.2f}%) | "
            f"d=1: {n_d1:,} ({100.0 * n_d1 / n_test:.2f}%) | "
            f"d>=2: {n_far:,} ({100.0 - near_pct:.2f}%)"
        )
    print(
        f"Plate capacity (K={args.plate_size}): f_plate = {f_plate_pct:.2f}%, "
        f"kappa = {kappa:.2f} plates ({n_near:,} near variants)"
    )
    verdict = "EXCEEDS" if near_pct > args.threshold else "WITHIN"
    print(f"Operational threshold check ({args.threshold:.1f}%): {verdict} ({near_pct:.2f}%)")

    if args.pred_col:
        if args.label_col not in te.columns:
            raise SystemExit(f"Missing label column '{args.label_col}' in test data")
        y = te[args.label_col].to_numpy(dtype=float)
        preds_map: dict[str, np.ndarray] = {}
        print("\n| Model | Overall rho | Near rho (d<=1) | Far rho (d>=2) | Delta rho [95% CI] |")
        print("|---|---|---|---|---|")
        for col in args.pred_col:
            if col not in te.columns:
                raise SystemExit(f"Missing prediction column '{col}' in test data")
            pred = te[col].to_numpy(dtype=float)
            preds_map[col] = pred
            res = _stratified_eval(y, pred, tiers, args.min_stratum, args.bootstrap, args.seed)
            report["models"][col] = res
            if res["delta_rho"] is not None and res["ci_95_lo"] is not None:
                d_str = f"{res['delta_rho']:+.3f} [{res['ci_95_lo']:+.3f}, {res['ci_95_hi']:+.3f}]"
            else:
                d_str = _fmt_num(res["delta_rho"])
            print(
                f"| `{col}` | {_fmt_num(res['rho_overall'])} | {_fmt_num(res['rho_near'])} "
                f"| {_fmt_num(res['rho_far'])} | {d_str} |"
            )

        if len(args.pred_col) >= 2:
            rs = _ranking_summary(
                report["models"],
                y=y,
                preds=preds_map,
                tiers=tiers,
                min_stratum=args.min_stratum,
                n_boot=args.bootstrap,
                seed=args.seed,
            )
            report["ranking_summary"] = rs
            print(
                f"\nRanking winners: overall = `{rs['winner_overall'] or '—'}`, "
                f"near (d<=1) = `{rs['winner_near'] or '—'}`, "
                f"far (d>=2) = `{rs['winner_far'] or '—'}` "
                f"[{rs['reversal_classification']}]"
            )
            for pk, pval in rs["pairwise_paired_bootstrap_cis"].items():
                if pval["near"] and pval["near"]["ci_95_lo"] is not None:
                    nr_s = f"{pval['near']['diff']:+.3f} [{pval['near']['ci_95_lo']:+.3f}, {pval['near']['ci_95_hi']:+.3f}]"
                elif pval["near"] and pval["near"]["diff"] is not None:
                    nr_s = f"{pval['near']['diff']:+.3f}"
                else:
                    nr_s = "—"
                if pval["far"] and pval["far"]["ci_95_lo"] is not None:
                    fr_s = f"{pval['far']['diff']:+.3f} [{pval['far']['ci_95_lo']:+.3f}, {pval['far']['ci_95_hi']:+.3f}]"
                elif pval["far"] and pval["far"]["diff"] is not None:
                    fr_s = f"{pval['far']['diff']:+.3f}"
                else:
                    fr_s = "—"
                print(f"  Pair `{pk}`: near {nr_s} | far {fr_s} -> {pval['reversal_status']}")

    if args.make_clean_split:
        if args.clean_mode == "filter_test":
            clean_df, clean_meta = _build_clean_split_filter_test(
                tr, te, train_seqs, test_seqs, tiers, metric
            )
            print(
                f"\nClean split (filter_test): kept {clean_meta['n_train_kept']:,} train + "
                f"{clean_meta['n_test_clean']:,}/{clean_meta['n_test_original']:,} "
                f"({clean_meta['retained_pct']:.1f}%) d>=2 test rows; "
                f"verified near share = {clean_meta['verified_near_pct_after']:.2f}%"
            )
        elif args.clean_mode == "filter_train":
            clean_df, clean_meta = _build_clean_split_filter_train(
                tr, te, train_seqs, test_seqs, metric
            )
            print(
                f"\nClean split (filter_train): kept {clean_meta['n_train_clean']:,}/"
                f"{clean_meta['n_train_original']:,} ({clean_meta['train_retained_pct']:.1f}%) "
                f"train rows (dropped {clean_meta['n_train_dropped_near']:,} d<=1 rows); "
                f"test UNCHANGED (n={clean_meta['n_test_unchanged']:,}); "
                f"verified near share = {clean_meta['verified_near_pct_after']:.2f}%"
            )
            if clean_meta["n_train_clean"] == 0:
                print("WARNING: 0 training rows remain after d<=1 removal.")
        else:
            if args.data:
                combined_in = pd.read_csv(args.data)
                all_seqs = _extract_seqs(combined_in, args.seq_col, "data")
            else:
                combined_in = pd.concat([tr, te], ignore_index=True)
                all_seqs = train_seqs + test_seqs
            clean_df, clean_meta = _build_clean_split_cluster(
                combined_in, all_seqs, metric, args.test_frac, args.seed
            )
            print(
                f"\nClean split (cluster_split): {clean_meta['n_components']:,} d<=1 components -> "
                f"{clean_meta['n_train']:,} train + {clean_meta['n_test_clean']:,} clean test "
                f"({100.0 * clean_meta['test_frac_realized']:.1f}%); "
                f"verified near share = {clean_meta['verified_near_pct_after']:.2f}%"
            )
        clean_out = pathlib.Path(args.make_clean_split)
        clean_out.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(clean_out, index=False)
        report["clean_split"] = clean_meta
        print(f"Wrote clean split -> {clean_out}")

    if args.budget_eval is not None:
        dyn = _simulate_budget(
            train_seqs,
            test_seqs,
            pool_seqs,
            metric,
            args.budget_eval,
            args.budget_seeds,
            args.threshold,
            args.plate_size,
            args.seed,
        )
        report["dynamic_budget"] = dyn
        print(
            f"\nDynamic budget audit (B={dyn['budget']}, {dyn['n_seeds']} draws, K={dyn['plate_size']}, {dyn['pool_source']}):"
        )
        print(
            f"  Static source (T_S):      f={dyn['source_T_S']['near_pct']:.2f}% "
            f"(kappa={dyn['source_T_S']['kappa']:.2f} plates)"
        )
        tb = dyn["target_T_b"]
        un = dyn["union_T_S_U_T_b"]
        print(
            f"  Target draw (T_b):        median={tb['median_near_pct']:.2f}% "
            f"(IQR {tb['q25_near_pct']:.2f}%-{tb['q75_near_pct']:.2f}%, mean={tb['mean_near_pct']:.2f}%, "
            f"kappa={tb['median_kappa']:.2f} plates)"
        )
        print(
            f"  Union (T_S U T_b):        median={un['median_near_pct']:.2f}% "
            f"(IQR {un['q25_near_pct']:.2f}%-{un['q75_near_pct']:.2f}%, mean={un['mean_near_pct']:.2f}%, "
            f"kappa={un['median_kappa']:.2f} plates)"
        )

    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report -> {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
