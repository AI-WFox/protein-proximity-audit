#!/usr/bin/env python3
"""
pipeline/run_gate_ablation.py — QC-gate and binary-target ablation on frozen S1.

WHY THIS RUN EXISTS
-------------------
In the registered pipeline, variants failing the assay usability gate
(69,297 / 110,274 = 62.8% of EP-PCR and 19,837 / 40,042 = 49.5% of SS) are
masked as certain negatives for binary Precision@96 while retaining their raw
continuous selectivity margins for regression fitting and R^2 evaluation.

This ablation tests whether negative R^2 across all arms and weak low-budget
Precision@96 were caused by training regressors on noisy, QC-failed continuous
margins rather than by cross-library shift itself.

DESIGN (100% seed-paired against R-A_S1 on budget_draws_S1.json)
----------------------------------------------------------------
Tests four clean target/gating regimes on the exact frozen S1-J70-01 split and
saved 50-seed draws (budgets 20, 100, 500):
  1. G_binary_A:      L2-regularized LogisticRegression trained directly on the
                      clean gated binary label (positive in {0, 1}), target-only.
                      (When a budget draw has 0 positives, emits constant score.)
  2. G_binary_joint:  Sample-weighted L2 LogisticRegression on (source U budget)
                      trained directly on clean gated binary labels (source
                      weight = 1, target weight w in {1, 10, 100}, C in {0.1, 1, 10}).
  3. G_qc_reg_A:      Sparse one-hot Ridge trained ONLY on budget rows passing
                      the usability gate (usable_1S-TIQ == True), dropping
                      QC-failed noise from training. Reports BOTH R^2 on the
                      QC-passing subset of the frozen test set (R2_qc_test) AND
                      Precision@96 / Enrichment@96 on the FULL frozen test set.
  4. G_qc_reg_joint:  Exact sample-weighted Ridge on QC-passing source rows U
                      QC-passing budget rows (using Woodbury solver), reporting
                      both R2_qc_test and full-library Precision@96 / Enrichment@96.

Label status: EXPLORATORY, post hoc QC-gate and binary-target ablation on frozen S1.
Does not touch the locked confirmatory test.

Outputs:
  results/runs/R-GATE_ABLATION_S1.json
  results/runs/R-GATE_ABLATION_S1_per_seed.csv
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
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import arms as A  # noqa: E402
from run_transfer_strong import JointRidgeSolver, cv_splits_grouped, r2_score_safe  # noqa: E402

RUNS = ROOT / "results" / "runs"
SPLIT_ID = "S1-J70-01"
OUT = RUNS / "R-GATE_ABLATION_S1.json"
OUT_CSV = RUNS / "R-GATE_ABLATION_S1_per_seed.csv"

BUDGETS = (20, 100, 500)
K = 96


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


def eval_full_and_qc(score: np.ndarray, y_te: np.ndarray, pos_te: np.ndarray,
                     usable_te: np.ndarray, base_rate: float) -> dict:
    order = np.argsort(-score, kind="stable")[:K]
    prec = float(pos_te[order].mean())
    enr = prec / base_rate
    r2_all = r2_score_safe(y_te, score)
    r2_qc = r2_score_safe(y_te[usable_te], score[usable_te])
    sp_all = float(spearmanr(y_te, score).statistic) if np.ptp(score) > 0 else 0.0
    sp_qc = float(spearmanr(y_te[usable_te], score[usable_te]).statistic) if np.ptp(score[usable_te]) > 0 else 0.0
    return {
        "precision_at_K": prec,
        "enrichment_at_K": enr,
        "R2_all_test": r2_all,
        "R2_qc_test": r2_qc,
        "spearman_all_test": sp_all,
        "spearman_qc_test": sp_qc,
        "constant_score": bool(np.ptp(score) == 0),
    }


def paired_ci(diff: np.ndarray) -> dict:
    n = len(diff)
    mu = float(diff.mean())
    se = float(diff.std(ddof=1)) / np.sqrt(n)
    tc = float(student_t.ppf(0.975, df=n - 1))
    return {"mean_diff": mu, "ci_lo": mu - tc * se, "ci_hi": mu + tc * se}


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    RUNS.mkdir(parents=True, exist_ok=True)

    lab = A.load_labels()
    # Group-level usability flag: any copy usable (consistent with positive_raw)
    g = lab.groupby("dup_group", sort=False)
    lab["usable_grp"] = (lab.dup_group.map(g[f"usable_{A.PRIMARY}"].mean()) >= 0.5).to_numpy()

    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    data = A.build_data(split, lab, wt)

    i_src = np.asarray(split["_train_idx"], dtype=np.int64)
    i_te = np.asarray(split["_test_idx"], dtype=np.int64)
    i_pool = np.asarray(split["_budget_pool_idx"], dtype=np.int64)

    pos_src = lab["positive"].to_numpy()[i_src].astype(np.int32)
    pos_pool = lab["positive"].to_numpy()[i_pool].astype(np.int32)
    usable_src = lab["usable_grp"].to_numpy()[i_src]
    usable_te = lab["usable_grp"].to_numpy()[i_te]
    usable_pool = lab["usable_grp"].to_numpy()[i_pool]

    print(f"QC-passing counts: src={int(usable_src.sum())}/{len(usable_src)} "
          f"({100*usable_src.mean():.1f}%), test={int(usable_te.sum())}/{len(usable_te)} "
          f"({100*usable_te.mean():.1f}%), pool={int(usable_pool.sum())}/{len(usable_pool)} "
          f"({100*usable_pool.mean():.1f}%)", flush=True)

    draws = json.loads((RUNS / "budget_draws_S1.json").read_text(encoding="utf-8"))["draws"]
    df_a = pd.read_csv(RUNS / "R-A_S1_per_seed.csv")

    # Precompute QC-gated source Woodbury solver (40k usable EP rows only!)
    print("Precomputing QC-gated source Gram inverse...", flush=True)
    qc_solver = JointRidgeSolver(
        data["Xs_src"][usable_src], data["y_src"][usable_src], alphas=(1.0, 10.0, 100.0)
    )

    # Also evaluate source-only baselines at budget 0
    src_qc_score = qc_solver.predict(qc_solver.beta_src[10.0], data["Xs_te"])
    m_src_qc = eval_full_and_qc(src_qc_score, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
    print(f"  b=0 QC-gated source Ridge: enr={m_src_qc['enrichment_at_K']:.4f}x  "
          f"R2_all={m_src_qc['R2_all_test']:+.4f}  R2_qc={m_src_qc['R2_qc_test']:+.4f}", flush=True)

    clf_src = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", class_weight="balanced")
    clf_src.fit(data["Xs_src"], pos_src)
    p_src_bin = clf_src.predict_proba(data["Xs_te"])[:, 1]
    m_src_bin = eval_full_and_qc(p_src_bin, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
    print(f"  b=0 Binary source LogReg:  enr={m_src_bin['enrichment_at_K']:.4f}x", flush=True)

    rows = []
    for budget in BUDGETS:
        tb = time.perf_counter()
        for seed in range(A.N_SEEDS):
            bidx = np.asarray(draws[f"{seed}|{budget}"], dtype=np.int64)
            Xs_b = data["Xs_pool"][bidx]
            y_b = data["y_pool"][bidx]
            p_b = pos_pool[bidx]
            u_b = usable_pool[bidx]
            grp_b = data["grp_pool"][bidx]

            # 1. G_binary_A (target-only binary LogReg)
            if p_b.sum() == 0 or p_b.sum() == len(p_b):
                sc_ba = np.zeros(data["n_te"], dtype=np.float64)
            else:
                clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", class_weight="balanced")
                clf.fit(Xs_b, p_b)
                sc_ba = clf.predict_proba(data["Xs_te"])[:, 1]
            m_ba = eval_full_and_qc(sc_ba, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "G_binary_A",
                         "n_budget_used": int(len(bidx)), "n_pos_budget": int(p_b.sum()), **m_ba})

            # 2. G_binary_joint (source + upweighted target binary LogReg, w=100)
            X_jb = vstack([data["Xs_src"], Xs_b])
            y_jb = np.concatenate([pos_src, p_b])
            w_jb = np.concatenate([np.ones(len(pos_src)), np.full(len(p_b), 100.0)])
            clf_j = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", class_weight="balanced")
            clf_j.fit(X_jb, y_jb, sample_weight=w_jb)
            sc_bj = clf_j.predict_proba(data["Xs_te"])[:, 1]
            m_bj = eval_full_and_qc(sc_bj, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "G_binary_joint",
                         "n_budget_used": int(len(bidx)), "n_pos_budget": int(p_b.sum()), **m_bj})

            # 3. G_qc_reg_A (target-only Ridge trained ONLY on QC-passing budget rows)
            n_u = int(u_b.sum())
            if n_u < 2:
                sc_qa = np.zeros(data["n_te"], dtype=np.float64)
            else:
                Xs_bu = Xs_b[u_b]
                y_bu = y_b[u_b]
                grp_bu = grp_b[u_b]
                splits = cv_splits_grouped(grp_bu)
                best_a, best_cv = 10.0, -1e18
                for a in (0.1, 1.0, 10.0, 100.0):
                    sc = []
                    for tr, va in splits:
                        m = Ridge(alpha=a)
                        m.fit(Xs_bu[tr], y_bu[tr])
                        sc.append(r2_score_safe(y_bu[va], m.predict(Xs_bu[va])))
                    ms = float(np.mean(sc))
                    if ms > best_cv:
                        best_cv = ms
                        best_a = a
                m = Ridge(alpha=best_a)
                m.fit(Xs_bu, y_bu)
                sc_qa = m.predict(data["Xs_te"])
            m_qa = eval_full_and_qc(sc_qa, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "G_qc_reg_A",
                         "n_budget_used": n_u, "n_pos_budget": int(p_b.sum()), **m_qa})

            # 4. G_qc_reg_joint (QC-passing source U QC-passing budget via Woodbury)
            if n_u < 2:
                sc_qj = src_qc_score.copy()
            else:
                Xb_u_dense = Xs_b[u_b].toarray().astype(np.float64)
                y_bu = y_b[u_b]
                grp_bu = grp_b[u_b]
                splits = cv_splits_grouped(grp_bu)
                best_cfg, best_cv = (10.0, 100.0), -1e18
                for a in (1.0, 10.0, 100.0):
                    for w in (1.0, 10.0, 100.0, 1000.0):
                        sc = []
                        for tr, va in splits:
                            beta = qc_solver.solve(a, w, Xb_u_dense[tr], y_bu[tr])
                            pred = Xb_u_dense[va] @ beta[:-1] + beta[-1]
                            sc.append(r2_score_safe(y_bu[va], pred))
                        ms = float(np.mean(sc))
                        if ms > best_cv:
                            best_cv = ms
                            best_cfg = (a, w)
                beta_fin = qc_solver.solve(best_cfg[0], best_cfg[1], Xb_u_dense, y_bu)
                sc_qj = qc_solver.predict(beta_fin, data["Xs_te"])
            m_qj = eval_full_and_qc(sc_qj, data["y_te"], data["pos_te"], usable_te, data["base_rate_test"])
            rows.append({"seed": seed, "budget": budget, "arm": "G_qc_reg_joint",
                         "n_budget_used": n_u, "n_pos_budget": int(p_b.sum()), **m_qj})
        print(f"  budget={budget:3d} done in {time.perf_counter() - tb:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    arm_a_p = {b: df_a[df_a.budget == b].sort_values("seed").precision_at_K.to_numpy() for b in BUDGETS}
    summary = {}
    for arm_name in ("G_binary_A", "G_binary_joint", "G_qc_reg_A", "G_qc_reg_joint"):
        sub = df[df.arm == arm_name]
        per_b = {}
        for b in BUDGETS:
            sb = sub[sub.budget == b].sort_values("seed")
            p_arr = sb.precision_at_K.to_numpy()
            per_b[f"b{b}"] = {
                "mean_precision": float(p_arr.mean()),
                "mean_enrichment": float(sb.enrichment_at_K.mean()),
                "sd_enrichment": float(sb.enrichment_at_K.std(ddof=1)),
                "mean_r2_all_test": float(sb.R2_all_test.mean()),
                "mean_r2_qc_test": float(sb.R2_qc_test.mean()),
                "mean_spearman_qc_test": float(sb.spearman_qc_test.mean()),
                "pct_constant": float(100.0 * sb.constant_score.mean()),
                "mean_n_budget_used": float(sb.n_budget_used.mean()),
                "vs_arm_A_precision": paired_ci(p_arr - arm_a_p[b]),
            }
        summary[arm_name] = per_b

    out = {
        "_run_id": "R-GATE_ABLATION_S1",
        "_script": "pipeline/run_gate_ablation.py",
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
        "_qc_passing_counts": {
            "source_usable": int(usable_src.sum()), "source_total": int(len(usable_src)),
            "test_usable": int(usable_te.sum()), "test_total": int(len(usable_te)),
            "pool_usable": int(usable_pool.sum()), "pool_total": int(len(usable_pool)),
        },
        "_label_status": "EXPLORATORY, post hoc QC-gate and binary-target ablation on frozen S1. "
                         "Does not touch the locked confirmatory test.",
        "source_only_b0": {
            "G_qc_reg_joint_b0": m_src_qc,
            "G_binary_joint_b0": m_src_bin,
        },
        "summary": summary,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== R-GATE_ABLATION_S1 SUMMARY ===")
    for arm_name, per_b in summary.items():
        print(f"  {arm_name}:")
        for b in BUDGETS:
            rb = per_b[f"b{b}"]
            vs = rb["vs_arm_A_precision"]
            print(f"    b={b:3d}: enr={rb['mean_enrichment']:.4f}x  R2_qc={rb['mean_r2_qc_test']:+.4f}  "
                  f"R2_all={rb['mean_r2_all_test']:+.4f}  const={rb['pct_constant']:.0f}%  "
                  f"diff_vs_A={vs['mean_diff']:+.5f} [{vs['ci_lo']:+.5f}, {vs['ci_hi']:+.5f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
