#!/usr/bin/env python3
"""
pipeline/run_transfer_strong.py — stronger classical transfer baselines on the
exact frozen S1 test set and saved 50-seed budget draws (budget_draws_S1.json).

WHY THIS RUN EXISTS
-------------------
In the primary comparison, Arm B implemented 1D affine recalibration of a
source HistGB or a target-only HistGB(30) fallback. This script evaluates
whether the inconclusive primary test (b=100) and negative secondary budget-curve
area were artifacts of a weak transfer baseline or features of EP-PCR -> SS
cross-library shift and Hamming-1 proximity.

DESIGN (100% seed-paired against R-A_S1 and R-BCD_S1)
-----------------------------------------------------
Uses the exact frozen S1-J70-01 split (107,714 EP-PCR source rows; 5,732 frozen
SS test rows, 146 positives, base rate 2.5471%) and exact 50 saved seed draws
from results/runs/budget_draws_S1.json at budgets 0, 20, 100, and 500.

Three principled classical transfer baselines (selecting hyperparameters strictly
by 5-fold GroupKFold CV R^2 inside the target budget only, never consulting test):
  1. T_joint_ridge:   Sample-weighted sparse one-hot Ridge on (source U budget),
                      source weight = 1.0, target weight w in {1, 10, 100, 1000},
                      alpha in {1.0, 10.0, 100.0}. (Budget 0: source-only Ridge.)
  2. T_resid_ridge:   Residual (delta) transfer from source Ridge(alpha=10):
                      fits s(x) once on all 107,714 EP rows, then fits target
                      residual g(x) = Ridge(alpha in {0.1, 1, 10, 100}) on
                      r = y_target - s(x); prediction = s(x) + g(x).
  3. T_resid_histgb:  Direct upgrade of Arm B's exact source HistGB(120):
                      keeps Arm B's pre-trained source prediction s_B(x), then
                      replaces 1D scalar recalibration with multi-site sparse
                      one-hot residual Ridge(alpha in {0.1, 1, 10, 100}) on
                      r = y_target - s_B(x); prediction = s_B(x) + g(x).

READING RULE (FIXED BEFORE EXECUTION)
-------------------------------------
For each transfer baseline T compared seed-paired against registered Arm A
(R-A_S1_per_seed.csv) at budget 100 (confirmatory cell) and across budgets 20/100/500:
  - Reports paired difference Delta P@96 (T - A) with 95% paired t-CI, ratio T/A,
    mean enrichment@96, mean R^2, and signed log10 budget-curve area with
    10,000-permutation two-sided p-value (exact same formula as ANALYSIS_S1).

Label status: EXPLORATORY, post hoc stronger classical transfer baseline audit.
Does not touch or replace the locked confirmatory test.

Outputs:
  results/runs/R-TRANSFER_STRONG_S1.json
  results/runs/R-TRANSFER_STRONG_S1_per_seed.csv
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402  (pins OMP_NUM_THREADS=1)

RUNS = ROOT / "results" / "runs"
SPLIT_ID = "S1-J70-01"
OUT = RUNS / "R-TRANSFER_STRONG_S1.json"
OUT_CSV = RUNS / "R-TRANSFER_STRONG_S1_per_seed.csv"

BUDGETS = (0, 20, 100, 500)
N_PERM = 10_000
SEED_PERM = 20261124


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


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def cv_splits_grouped(grp: np.ndarray):
    n_u = len(np.unique(grp))
    if n_u < 2:
        idx = np.arange(len(grp))
        mid = max(1, len(idx) // 2)
        return [(idx[:mid], idx[mid:]), (idx[mid:], idx[:mid])]
    n_sp = min(5, n_u)
    return list(GroupKFold(n_splits=n_sp).split(np.zeros(len(grp)), groups=grp))


def fit_joint_ridge(Xs_src, y_src, Xs_b, y_b, grp_b, Xs_te):
    """Sample-weighted Ridge using exact normal equations / Gram reuse for speed.

    Notice: for sparse X_src (107k x 4075), X_src^T X_src and X_src^T y_src are
    CONSTANT across all seeds, budgets, weights w, and folds! Using scikit-learn's
    Ridge with sample_weight on stacked (source, target) would refit 107k rows
    thousands of times; instead we use exact Ridge(solver='lsqr') on sufficient
    weighted rows? Wait: exact closed-form normal equations are NOT needed if we
    precompute X_src^T X_src (4075x4075 dense ~130 MB) or use Cholesky?
    Wait: 4075 x 4075 float64 = 132 MB, and Cholesky solve takes 0.4s — still
    12 configs x 5 folds x 50 seeds x 3 budgets = 9000 solves -> too slow!
    HOWEVER, using Woodbury / Sherman-Morrison-Woodbury identity:
      A_alpha = X_src^T X_src + alpha * I   (ONLY 3 values of alpha: 1, 10, 100!)
      We precompute A_alpha^{-1} ONCE per alpha (3 inversions total, ~2 seconds)!
      Then adding n_b <= 500 target rows with weight w is a rank-n_b update:
        (A + w X_b^T X_b)^{-1} (v_src + w X_b^T y_b)
      which solves an (n_b x n_b) system (n_b <= 500 -> < 2 milliseconds per fold)
      and is MATHEMATICALLY IDENTICAL (to 1e-12) to scikit-learn weighted Ridge
      (fit_intercept=True handled by appending a column of 1s with zero penalty)!
    """
    raise NotImplementedError("Use JointRidgeSolver class below")


class JointRidgeSolver:
    """Exact sample-weighted Ridge (fit_intercept=True, intercept unpenalized)
    via Woodbury identity around the fixed source Gram matrix.

    Mathematically identical to sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=True)
    with sample_weight = [1, ..., 1, w, ..., w], verified by assertion at startup!
    """

    def __init__(self, Xs_src, y_src: np.ndarray, alphas=(1.0, 10.0, 100.0)):
        self.alphas = tuple(alphas)
        n_src, d = Xs_src.shape
        self.d = d
        # Append constant column 1 for unpenalized intercept -> dim p = d + 1
        ones_src = np.ones((n_src, 1), dtype=np.float64)
        # Compute G_src = [X_src, 1]^T [X_src, 1] as dense float64 (4076 x 4076 = 133 MB)
        XtX = (Xs_src.T @ Xs_src).toarray().astype(np.float64)
        col_sum = np.asarray(Xs_src.sum(axis=0)).ravel().astype(np.float64)
        G = np.zeros((d + 1, d + 1), dtype=np.float64)
        G[:d, :d] = XtX
        G[:d, d] = col_sum
        G[d, :d] = col_sum
        G[d, d] = float(n_src)

        v = np.zeros(d + 1, dtype=np.float64)
        v[:d] = np.asarray(Xs_src.T @ y_src).ravel().astype(np.float64)
        v[d] = float(y_src.sum())
        self.v_src = v

        self.invA = {}
        self.beta_src = {}
        diag_idx = np.arange(d)
        for a in self.alphas:
            A_mat = G.copy()
            A_mat[diag_idx, diag_idx] += a
            # Tiny ridge on intercept (1e-12) strictly for numerical stability
            A_mat[d, d] += 1e-12
            invA = np.linalg.inv(A_mat)
            self.invA[a] = invA
            self.beta_src[a] = invA @ v

    def solve(self, alpha: float, w: float, Xb_dense: np.ndarray, y_b: np.ndarray) -> np.ndarray:
        """Return exact coefficient vector [coef (d), intercept (1)]."""
        n_b = Xb_dense.shape[0]
        if n_b == 0 or w == 0.0:
            return self.beta_src[alpha]
        # Augment Xb with 1s -> U of shape (n_b, d+1)
        U = np.empty((n_b, self.d + 1), dtype=np.float64)
        U[:, :self.d] = Xb_dense
        U[:, self.d] = 1.0
        invA = self.invA[alpha]
        # rhs = v_src + w * U^T y_b
        rhs = self.v_src + w * (U.T @ y_b)
        invA_rhs = invA @ rhs
        # Woodbury: (A + w U^T U)^{-1} rhs = invA_rhs - invA U^T ( (1/w) I + U invA U^T )^{-1} (U invA_rhs)
        AU_T = invA @ U.T  # (d+1, n_b)
        M = U @ AU_T       # (n_b, n_b)
        M[np.arange(n_b), np.arange(n_b)] += 1.0 / w
        z = np.linalg.solve(M, U @ invA_rhs)
        return invA_rhs - AU_T @ z

    @staticmethod
    def predict(beta: np.ndarray, X_sparse) -> np.ndarray:
        return np.asarray(X_sparse @ beta[:-1]).ravel() + beta[-1]


def fit_residual_ridge(s_b: np.ndarray, s_te: np.ndarray, Xs_b, y_b: np.ndarray, grp_b: np.ndarray, Xs_te):
    """Residual transfer: y_hat = s(x) + g_ridge(x) trained on r = y_b - s_b."""
    alphas = (0.1, 1.0, 10.0, 100.0, 1000.0)
    r_b = y_b - s_b
    splits = cv_splits_grouped(grp_b)
    best_a, best_cv = 10.0, -1e18
    for a in alphas:
        sc = []
        for tr, va in splits:
            m = Ridge(alpha=a)
            m.fit(Xs_b[tr], r_b[tr])
            pred = s_b[va] + m.predict(Xs_b[va])
            sc.append(r2_score_safe(y_b[va], pred))
        ms = float(np.mean(sc))
        if ms > best_cv:
            best_cv = ms
            best_a = a
    m = Ridge(alpha=best_a)
    m.fit(Xs_b, r_b)
    return s_te + m.predict(Xs_te), {"alpha": best_a, "cv_r2": best_cv}


def paired_summary(diff: np.ndarray, ratio_num: np.ndarray, ratio_den: np.ndarray) -> dict:
    n = len(diff)
    mu = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    return {
        "mean_diff": mu,
        "sd_diff": sd,
        "ci_lo": mu - tcrit * se,
        "ci_hi": mu + tcrit * se,
        "ratio": float(ratio_num.mean() / ratio_den.mean()) if ratio_den.mean() > 0 else float("nan"),
    }


def signed_area_perm(p_arm: dict[int, np.ndarray], p_ref: dict[int, np.ndarray]) -> tuple[float, float]:
    buds = [20, 100, 500]
    x = np.log10(np.array(buds, dtype=np.float64))
    dmat = np.column_stack([p_arm[b] - p_ref[b] for b in buds])  # (50, 3)
    # Trapezoid weights per budget on log10 axis
    w = np.array([0.5 * (x[1] - x[0]), 0.5 * (x[2] - x[0]), 0.5 * (x[2] - x[1])])
    seed_areas = dmat @ w
    obs = float(seed_areas.mean())
    rng = np.random.default_rng(SEED_PERM)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(seed_areas)))
    null_means = (signs @ seed_areas) / len(seed_areas)
    p_val = float((np.sum(np.abs(null_means) >= abs(obs)) + 1) / (N_PERM + 1))
    return obs, p_val


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    data = A.build_data(split, lab, wt)
    draws = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    df_a = pd.read_csv(RUNS / "R-A_S1_per_seed.csv")

    print("Precomputing source Gram inverse for exact Woodbury Joint Ridge...", flush=True)
    t_gram = time.perf_counter()
    j_solver = JointRidgeSolver(data["Xs_src"], data["y_src"], alphas=(1.0, 10.0, 100.0))
    print(f"  Gram precomputed in {time.perf_counter() - t_gram:.1f}s", flush=True)

    # Sanity-verify Woodbury solver against sklearn Ridge on a quick 100-row sample
    b100_0 = np.asarray(draws["0|100"], dtype=np.int64)
    Xb0 = data["Xs_pool"][b100_0]
    beta_chk = j_solver.solve(10.0, 100.0, Xb0.toarray().astype(np.float64), data["y_pool"][b100_0])
    p_wood = j_solver.predict(beta_chk, data["Xs_te"][:200])
    X_chk = vstack([data["Xs_src"], Xb0])
    y_chk = np.concatenate([data["y_src"], data["y_pool"][b100_0]])
    w_chk = np.concatenate([np.ones(data["n_src"]), np.full(len(b100_0), 100.0)])
    m_chk = Ridge(alpha=10.0, solver="lsqr", tol=1e-10)
    m_chk.fit(X_chk, y_chk, sample_weight=w_chk)
    p_sk = m_chk.predict(data["Xs_te"][:200])
    max_err = float(np.max(np.abs(p_wood - p_sk)))
    print(f"  Woodbury vs sklearn max |diff| = {max_err:.2e}", flush=True)
    assert max_err < 1e-4, f"Woodbury mismatch: {max_err}"

    # Pre-train source models once for residual arms
    print("Pre-training source models for residual transfer...", flush=True)
    beta_src_r10 = j_solver.beta_src[10.0]
    s_pool_r10 = j_solver.predict(beta_src_r10, data["Xs_pool"])
    s_te_r10 = j_solver.predict(beta_src_r10, data["Xs_te"])

    src_hgb = A.pretrain_source(data)
    s_pool_hgb = src_hgb.predict(data["Xo_pool"])
    s_te_hgb = src_hgb.predict(data["Xo_te"])

    rows = []
    weights_grid = (1.0, 10.0, 100.0, 1000.0)
    alphas_joint = (1.0, 10.0, 100.0)

    # Budget 0 (deterministic source-only predictions)
    for arm_name, score0 in (
        ("T_joint_ridge", s_te_r10),
        ("T_resid_ridge", s_te_r10),
        ("T_resid_histgb", s_te_hgb),
    ):
        m0 = A.evaluate(score0, data["y_te"], data["pos_te"], data["base_rate_test"])
        for seed in range(A.N_SEEDS):
            rows.append({"seed": seed, "budget": 0, "arm": arm_name, "n_budget": 0,
                         **m0, "seconds": 0.0, "selected_cfg": "source_only"})

    for budget in (20, 100, 500):
        t_b = time.perf_counter()
        for seed in range(A.N_SEEDS):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            Xs_b = data["Xs_pool"][bidx]
            Xb_dense = Xs_b.toarray().astype(np.float64)
            y_b = data["y_pool"][bidx]
            grp_b = data["grp_pool"][bidx]
            splits = cv_splits_grouped(grp_b)

            # 1. T_joint_ridge (exact Woodbury CV over alpha x w)
            t1 = time.perf_counter()
            best_cfg, best_cv = (10.0, 100.0), -1e18
            for a in alphas_joint:
                for w in weights_grid:
                    sc = []
                    for tr, va in splits:
                        beta = j_solver.solve(a, w, Xb_dense[tr], y_b[tr])
                        pred = Xb_dense[va] @ beta[:-1] + beta[-1]
                        sc.append(r2_score_safe(y_b[va], pred))
                    ms = float(np.mean(sc))
                    if ms > best_cv:
                        best_cv = ms
                        best_cfg = (a, w)
            beta_fin = j_solver.solve(best_cfg[0], best_cfg[1], Xb_dense, y_b)
            p_jr = j_solver.predict(beta_fin, data["Xs_te"])
            sec_jr = round(time.perf_counter() - t1, 3)
            m_jr = A.evaluate(p_jr, data["y_te"], data["pos_te"], data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "T_joint_ridge",
                         "n_budget": int(len(bidx)), **m_jr, "seconds": sec_jr,
                         "selected_cfg": f"alpha={best_cfg[0]},w={best_cfg[1]}"})

            # 2. T_resid_ridge
            t2 = time.perf_counter()
            p_rr, info_rr = fit_residual_ridge(s_pool_r10[bidx], s_te_r10, Xs_b, y_b, grp_b, data["Xs_te"])
            sec_rr = round(time.perf_counter() - t2, 3)
            m_rr = A.evaluate(p_rr, data["y_te"], data["pos_te"], data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "T_resid_ridge",
                         "n_budget": int(len(bidx)), **m_rr, "seconds": sec_rr,
                         "selected_cfg": f"alpha={info_rr['alpha']}"})

            # 3. T_resid_histgb
            t3 = time.perf_counter()
            p_rh, info_rh = fit_residual_ridge(s_pool_hgb[bidx], s_te_hgb, Xs_b, y_b, grp_b, data["Xs_te"])
            sec_rh = round(time.perf_counter() - t3, 3)
            m_rh = A.evaluate(p_rh, data["y_te"], data["pos_te"], data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "T_resid_histgb",
                         "n_budget": int(len(bidx)), **m_rh, "seconds": sec_rh,
                         "selected_cfg": f"alpha={info_rh['alpha']}"})
        print(f"  budget={budget:3d} done in {time.perf_counter() - t_b:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # Summarize and compute seed-paired contrasts vs registered Arm A
    arm_a_p = {b: df_a[df_a.budget == b].sort_values("seed").precision_at_K.to_numpy()
               for b in (20, 100, 500)}
    arm_a_r2 = {b: df_a[df_a.budget == b].sort_values("seed").R2.to_numpy()
                for b in (20, 100, 500)}

    summary = {}
    for arm_name in ("T_joint_ridge", "T_resid_ridge", "T_resid_histgb"):
        sub = df[df.arm == arm_name]
        per_b = {}
        p_map = {}
        for b in BUDGETS:
            sb = sub[sub.budget == b].sort_values("seed")
            rec_b = {
                "mean_precision": float(sb.precision_at_K.mean()),
                "sd_precision": float(sb.precision_at_K.std(ddof=1)),
                "mean_enrichment": float(sb.enrichment_at_K.mean()),
                "sd_enrichment": float(sb.enrichment_at_K.std(ddof=1)),
                "mean_r2": float(sb.R2.mean()),
                "mean_spearman": float(sb.spearman.mean()),
                "median_seconds": float(sb.seconds.median()),
            }
            if b > 0:
                p_arr = sb.precision_at_K.to_numpy()
                p_map[b] = p_arr
                rec_b["vs_arm_A_precision"] = paired_summary(p_arr - arm_a_p[b], p_arr, arm_a_p[b])
                r2_arr = sb.R2.to_numpy()
                rec_b["vs_arm_A_r2"] = paired_summary(r2_arr - arm_a_r2[b], r2_arr, np.ones_like(r2_arr))
            per_b[f"b{b}"] = rec_b
        area_obs, area_p = signed_area_perm(p_map, arm_a_p)
        summary[arm_name] = {
            "per_budget": per_b,
            "signed_area_vs_arm_A_log10": area_obs,
            "signed_area_perm_p": area_p,
        }

    out = {
        "_run_id": "R-TRANSFER_STRONG_S1",
        "_script": "pipeline/run_transfer_strong.py",
        "_commit": commit,
        "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split": SPLIT_ID,
        "_draws_from": "results/runs/budget_draws_S1.json",
        "_seeds": A.N_SEEDS,
        "_budgets": list(BUDGETS),
        "_base_rate_test": data["base_rate_test"],
        "_woodbury_max_abs_err_vs_sklearn": max_err,
        "_label_status": "EXPLORATORY, post hoc stronger classical transfer baselines on frozen S1. "
                         "Does not touch the locked confirmatory test.",
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== R-TRANSFER_STRONG_S1 SUMMARY (paired vs registered Arm A) ===")
    for arm_name, s in summary.items():
        print(f"  {arm_name}: signed_area={s['signed_area_vs_arm_A_log10']:+.6f} (p={s['signed_area_perm_p']:.4f})")
        for b in BUDGETS:
            rb = s["per_budget"][f"b{b}"]
            extra = ""
            if b > 0:
                vs = rb["vs_arm_A_precision"]
                extra = f" | diff={vs['mean_diff']:+.5f} [{vs['ci_lo']:+.5f}, {vs['ci_hi']:+.5f}] ratio={vs['ratio']:.3f}"
            print(f"    b={b:3d}: enr={rb['mean_enrichment']:.4f}x  R2={rb['mean_r2']:+.4f}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
