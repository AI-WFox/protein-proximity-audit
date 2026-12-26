#!/usr/bin/env python3
"""
pipeline/run_s5.py — S5 leave-one-triplet-out (§P3.4, exploratory).

The question S5 answers: **is the enrichment within SS mostly INTERPOLATION WITHIN THE
SAME TRIPLET?** If it is, then "the model is good on SS" is narrow to the point of being
about one cluster of three positions.

The measurement used to answer it is **the within-library ceiling in two modes**, not a
budget sweep:
  - S0 (already run in run_arm_a.py, S0-TRIP-01): train and test MAY share a triplet;
  - S5 here: train on 5 triplets, test on the REMAINING triplet — disjoint positions.
The gap between the two is the part of the enrichment that comes from within-triplet
interpolation.

Because this is a question about the CEILING and not about the budget, each fold needs only
ONE fit on the whole of that fold's train set. There is no seed axis => no across-seed CI; the
per-fold values are reported as they stand, exactly as §P4(a) item 1 requires for a small
number of clusters.

The §P4(b) floor of >= 96 real positives APPLIES TO EVERY FOLD. A fold that does not meet it
is reported as **not runnable**, and is NOT run and then concluded to support H0.

Out: results/runs/R-S5.json
"""
from __future__ import annotations
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from joblib import parallel_backend

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPLIT_ID = "S5-LOTO-01"
POSITIVE_FLOOR = 96


def git_state():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip()[:7]
        por = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                             capture_output=True, text=True, timeout=20).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l[3:].strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def main() -> int:
    commit, dirty = git_state()
    null = json.loads((RUNS / "R-NULL.json").read_text(encoding="utf-8"))
    if not null.get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass")
    t0 = datetime.now(timezone.utc)

    lab = A.load_labels()
    split = A.load_split(SPLIT_ID)
    wt = A.wild_type_seq()
    seqs = lab.seq.to_numpy()
    y_all = lab["margin"].to_numpy()
    pos_all = lab["positive"].to_numpy()

    folds = []
    for f in split["folds"]:
        tr = np.asarray(f["train_idx"], dtype=np.int64)
        te = np.asarray(f["test_idx"], dtype=np.int64)
        n_pos = int(pos_all[te].sum())
        base = float(pos_all[te].mean())
        row = {"fold": f["fold"], "held_out_triplet": f["held_out_triplet"],
               "n_train": int(len(tr)), "n_test": int(len(te)),
               "n_positive_test": n_pos, "base_rate_test": base,
               "meets_positive_floor": bool(n_pos >= POSITIVE_FLOOR)}
        if not row["meets_positive_floor"]:
            # DATA, NOT PROSE — do not translate. Written into results/runs/R-S5.json;
            # means "NOT RUNNABLE — {n_pos} real positives < the floor of {POSITIVE_FLOOR}
            # (§P4(b)). Not run and then concluded to support H0."
            row["status"] = (f"KHONG CHAY DUOC — {n_pos} positive that < san {POSITIVE_FLOOR} "
                             "(§P4(b)). Khong chay roi ket luan H0.")
            folds.append(row)
            print(f"  fold {f['fold']} {f['held_out_triplet']}: SKIPPED — {n_pos} positives")
            continue

        Xs_tr, Xo_tr, _ = A.encode(list(seqs[tr]), wt)
        Xs_te, Xo_te, _ = A.encode(list(seqs[te]), wt)
        A.assert_wt_rows(Xs_tr, int((seqs[tr] == wt).sum()), f"S5 fold {f['fold']} train")
        A.assert_wt_rows(Xs_te, int((seqs[te] == wt).sum()), f"S5 fold {f['fold']} test")

        t = time.time()
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_iter=120, max_depth=None, random_state=0)
        m.fit(Xo_tr.astype(np.float64), y_all[tr])
        score = m.predict(Xo_te.astype(np.float64))
        row["HistGB"] = A.evaluate(score, y_all[te], pos_all[te], base)
        row["HistGB"]["seconds"] = round(time.time() - t, 2)
        # A MANDATORY diagnostic here: an enrichment of 0 can be an ARTEFACT OF TIED
        # SCORES (the model returns a nearly constant score on a triplet it has never seen =>
        # the top-K is decided by the ordering) rather than a correlation effect. Record
        # enough to tell the two apart.
        thr = float(np.partition(score, -A.K_TOPK)[-A.K_TOPK])
        above, tied = score > thr, score == thr
        row["HistGB"]["tie_diagnostic"] = {
            "n_unique_predictions": int(np.unique(score).size),
            "n_test": int(len(te)),
            "threshold_topK": thr,
            "n_strictly_above": int(above.sum()),
            "n_tied_at_threshold": int(tied.sum()),
            "n_positive_strictly_above": int(pos_all[te][above].sum()),
            "n_positive_tied": int(pos_all[te][tied].sum()),
            # DATA, NOT PROSE — do not translate. Written into results/runs/R-S5.json;
            # means "an enrichment of 0 is only meaningful when the group ABOVE the threshold
            # also has no positive; if the tied-score group is large then that figure is an
            # ordering artefact".
            "note": ("enrichment 0 chi co nghia khi nhom TREN nguong cung khong co "
                     "positive; neu nhom hoa diem lon thi con so do la hien vat sap xep")}

        from sklearn.linear_model import Ridge
        t = time.time()
        rg = Ridge(alpha=1.0).fit(Xs_tr, y_all[tr])
        row["Ridge"] = A.evaluate(rg.predict(Xs_te), y_all[te], pos_all[te], base)
        row["Ridge"]["seconds"] = round(time.time() - t, 2)

        # DATA, NOT PROSE — do not translate. "da chay" = "has run"; it is written into
        # results/runs/R-S5.json and compared literally below (`f.get("status") == "da chay"`).
        row["status"] = "da chay"
        print(f"  fold {f['fold']} {f['held_out_triplet']}: n_test {len(te):,} "
              f"({n_pos} pos, p0 {base:.3%})  HistGB enr "
              f"{row['HistGB']['enrichment_at_K']:.3f}x  Ridge enr "
              f"{row['Ridge']['enrichment_at_K']:.3f}x", flush=True)
        folds.append(row)

    ran = [f for f in folds if f.get("status") == "da chay"]
    res = {"_run_id": "R-S5", "_script": "pipeline/run_s5.py",
           "_commit": commit, "_dirty_files_at_start": dirty,
           "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "_split": SPLIT_ID, "_split_hash": split["16_hash_of_this_file"],
           "_label_version": split["2_label_version"], "_K": A.K_TOPK,
           # DATA, NOT PROSE — do not translate "_design", "_role" and "_floor_note".
           # They are written into results/runs/R-S5.json. _design means "the within-library
           # ceiling with DISJOINT positions: train on 5 triplets, test on the remaining
           # triplet. ONE fit per fold — this is a question about the CEILING, not about the
           # budget, so there is no seed axis and no CI." _role means "EXPLORATORY (§P3.4) —
           # NOT a LOO; each fold holds back thousands of variants." _floor_note means "N/M
           # folds are below the floor of 96 real positives => reported as NOT RUNNABLE
           # (§P4(b)). This is the measured consequence of the positive-count disparity
           # across the six triplets that §P4 had already warned about."
           "_design": ("tran trong-library voi vi tri ROI NHAU: train 5 triplet, test "
                       "triplet con lai. MOT lan khop moi fold — day la cau hoi ve TRAN, "
                       "khong phai ve ngan sach, nen khong co truc seed va khong co CI."),
           "_role": "THAM DO (§P3.4) — KHONG phai LOO; moi fold giu hang nghin bien the",
           "_n_folds_total": len(folds), "_n_folds_run": len(ran),
           "_floor_note": (f"{len(folds) - len(ran)}/{len(folds)} fold duoi san "
                           f"{POSITIVE_FLOOR} positive that => bao cao la KHONG CHAY DUOC "
                           "(§P4(b)). Day la he qua do duoc cua chenh lech positive giua "
                           "sau triplet ma §P4 da canh bao."),
           "folds": folds}
    (RUNS / "R-S5.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=> {len(ran)}/{len(folds)} folds runnable; output: results/runs/R-S5.json")
    return 0


if __name__ == "__main__":
    with parallel_backend("sequential"):
        sys.exit(main())
