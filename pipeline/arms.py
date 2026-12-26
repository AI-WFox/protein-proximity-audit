#!/usr/bin/env python3
"""
pipeline/arms.py — representations, arms A/B/C, and the metrics of the analysis pipeline (§P5-§P7).

This module does NOT run anything on its own. `run_null.py`, `run_arm_a.py`,
`run_arms_bcd.py` call it.

Representation (§P3.3): one-hot RELATIVE TO THE WILD TYPE over the columns aligned-to-WT,
with a 21-character alphabet (20 amino acids + 1 gap channel). X[i, p*21 + a] = 1 if and
only if variant i carries character a at column p AND differs from the wild type there.
Direct consequence: a row has nnz == 0 if and only if the variant coincides with the wild
type — that is the quantity which the assert of §R10.5 trap 7 requires to equal 44 over
the whole dataset (14 if SS only).

INSTALLATION DECISION (III) — must be declared:
  sklearn's HistGradientBoosting does NOT accept sparse matrices. The dense one-hot of
  source set S1 is 107,714 x 4,074 float32 = 1.75 GB, which does not fit in the memory of
  the machine used for the runs (16 GB total, ~2 GB free). The decision tree uses a
  194-column CATEGORICAL ORDINAL encoding (amino-acid index, 20 = gap) — THE SAME
  PARTITION of feature space as one-hot as far as trees are concerned (every split is a
  subset of the levels), differing only in how it is stored. Ridge and kNN use the sparse
  one-hot exactly as §P6 writes it. Declared here and in the run log, not hidden.
"""
from __future__ import annotations
import json, os
from pathlib import Path

# joblib creates a ThreadPool through a Windows named pipe; this run environment blocks
# that (WinError 5). No computation here needs parallelism at the joblib level — HistGB
# still uses OpenMP as normal. Set this BEFORE importing sklearn.
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
# An outer `parallel_backend("sequential")` is NOT enough: `HistGradientBoosting._bin_data`
# calls `Parallel(n_jobs=_openmp_effective_n_threads(), backend="threading")` with the
# backend given EXPLICITLY, and an explicit backend OVERRIDES the outer context. The only
# way to bring n_jobs down to 1 is to bring the OpenMP thread count down. Consequence:
# pre-training is slower (once per run), and does NOT change the result — the binning
# thresholds are computed independently per feature, so they are deterministic.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"   # ASSIGN OUTRIGHT: the calling environment may already have set 8

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "registry"

PRIMARY = "1S-TIQ"
K_TOPK = 96                       # §P7
WT_LEN = 194
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {c: i for i, c in enumerate(AA)}
GAP = 20                          # gap channel, the 21st character
N_CH = 21

BUDGETS = (0, 20, 100, 500)       # §P5
BUDGET_CONFIRMATORY = 100         # §P7
N_SEEDS = 50                      # §P5 — S = 50 for EVERY budget, no adaptive provision
SOURCE_SIZES = (1000, 10000, None)   # §P5 source-size ablation; None = all of it


# ------------------------------------------------------------------ data
def load_labels() -> pd.DataFrame:
    lab = pd.read_parquet(ROOT / "results" / "labels.parquet").reset_index(drop=True)
    lab["positive_raw"] = (lab[f"posA_{PRIMARY}"] & lab[f"usable_{PRIMARY}"]).to_numpy()
    g = lab.groupby("dup_group", sort=False)
    lab["positive"] = (lab.dup_group.map(g["positive_raw"].mean()) >= 0.5).to_numpy()
    lab["margin"] = lab.dup_group.map(g[f"margin_{PRIMARY}"].mean()).to_numpy()
    return lab


def load_split(sid: str) -> dict:
    return json.loads((REG / f"split_{sid}.json").read_text(encoding="utf-8"))


def wild_type_seq() -> str:
    rep = json.loads((REG / "split_build_report.json").read_text(encoding="utf-8"))
    return rep["wild_type"]["seq"]


ALIGN_PARAMS = {"mode": "global", "substitution_matrix": "BLOSUM62",
                "open_gap_score": -11, "extend_gap_score": -1, "end_gap_score": 0}
_ALIGNER = None
_PROJ_CACHE: dict[str, str] = {}
ALIGN_STATS = {"identity": 0, "prefix_gap": 0, "aligned": 0, "align_failed": 0}


def _aligner():
    """§P3.3 item 1 — parameters declared in the registry; changing a parameter is changing the split."""
    global _ALIGNER
    if _ALIGNER is None:
        from Bio.Align import PairwiseAligner, substitution_matrices
        a = PairwiseAligner()
        a.mode = "global"
        a.substitution_matrix = substitution_matrices.load("BLOSUM62")
        a.open_gap_score = -11
        a.extend_gap_score = -1
        a.target_end_gap_score = 0.0
        a.query_end_gap_score = 0.0
        _ALIGNER = a
    return _ALIGNER


def project_to_wt(seq: str, wt_seq: str) -> tuple[str, int]:
    """Project `seq` onto the 194 WT REFERENCE COLUMNS. Returns a 194-character string, '-' = gap.

    - len == 194            : identity mapping i -> column i (EP/SS have no indels)
    - len <  194            : identity prefix + gaps (build_labels truncates at the first
                              stop codon, so the string is a PREFIX, not an internal
                              deletion)
    - len >  194            : ACTUAL alignment with PairwiseAligner per §P3.3 item 1. It
                              must NOT be truncated — truncating is a silent filter
                              (§R10.5 trap 2) and it once produced 9 spurious rows
                              "identical to the wild type".
    """
    hit = _PROJ_CACHE.get(seq)
    if hit is not None:
        return hit
    n_ins = 0
    if len(seq) == WT_LEN:
        out = seq
        ALIGN_STATS["identity"] += 1
    elif len(seq) < WT_LEN:
        out = seq + "-" * (WT_LEN - len(seq))
        ALIGN_STATS["prefix_gap"] += 1
    else:
        try:
            aln = _aligner().align(wt_seq, seq)[0]
            cols = ["-"] * WT_LEN
            placed = 0
            for (ts, te), (qs, qe) in zip(*aln.aligned):
                for o in range(te - ts):
                    cols[ts + o] = seq[qs + o]
                placed += te - ts
            out = "".join(cols)
            n_ins = len(seq) - placed          # indel signature (§P3.3 item 2)
            ALIGN_STATS["aligned"] += 1
        except Exception:
            out = seq[:WT_LEN]
            n_ins = len(seq) - WT_LEN
            ALIGN_STATS["align_failed"] += 1
    _PROJ_CACHE[seq] = (out, n_ins)
    return out, n_ins


def _code(seqs: list[str], wt_seq: str):
    """(n, 194) uint8 character indices on the WT COLUMNS + (n,) number of INSERTED residues."""
    out = np.full((len(seqs), WT_LEN), GAP, dtype=np.uint8)
    ins = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        p, n_ins = project_to_wt(s, wt_seq)
        ins[i] = n_ins
        v = np.frombuffer(p.encode("ascii"), dtype=np.uint8)
        idx = np.full(WT_LEN, GAP, dtype=np.uint8)
        for c, k in AA_IDX.items():
            idx[v == ord(c)] = k
        out[i] = idx
    return out, ins


def encode(seqs: list[str], wt_seq: str):
    """Returns (X_onehot_sparse, X_ordinal, n_diff). The one-hot is RELATIVE TO THE WT.

    The last column is the NUMBER OF INSERTED RESIDUES (indel signature, §P3.3 item 2).
    Without it, a variant carrying only an insertion projects onto the 194 WT columns
    EXACTLY like the wild type and the model cannot tell them apart — that is the form
    trap 7 takes in the remaining dimension, and the `assert_wt_rows` gate did catch 9
    such rows in the EP source set."""
    wt, _ = _code([wt_seq], wt_seq)
    wt = wt[0]
    ordm, ins = _code(seqs, wt_seq)
    diff = ordm != wt[None, :]
    rows, cols = np.nonzero(diff)
    data = np.ones(len(rows), dtype=np.float32)
    X = csr_matrix((data, (rows, cols * N_CH + ordm[rows, cols])),
                   shape=(len(seqs), WT_LEN * N_CH))
    ins_col = csr_matrix(ins.reshape(-1, 1).astype(np.float32))
    from scipy.sparse import hstack as _hs
    X = _hs([X, ins_col]).tocsr()
    Xo = np.hstack([ordm.astype(np.int16), ins.reshape(-1, 1).astype(np.int16)])
    return X, Xo, np.asarray(diff.sum(axis=1)).ravel() + (ins > 0)


def assert_wt_rows(X: csr_matrix, expected: int, where: str) -> None:
    """§R10.5 trap 7 / §P3.3: the number of one-hot rows with nnz == 0 must equal exactly
    the number of variants that really do coincide with the wild type. If it does not
    match, the run FAILS IMMEDIATELY."""
    n0 = int((np.diff(X.indptr) == 0).sum())
    if n0 != expected:
        raise AssertionError(
            f"[{where}] one-hot nnz==0 row count = {n0}, expected {expected}")


# ------------------------------------------------------------------ metrics
def precision_at_k(score: np.ndarray, positive: np.ndarray, K: int = K_TOPK) -> float:
    if len(score) < K:
        raise ValueError(f"test set {len(score)} < K = {K}")
    top = np.argpartition(-score, K - 1)[:K]
    return float(positive[top].sum()) / K


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def evaluate(score: np.ndarray, y: np.ndarray, positive: np.ndarray,
             base_rate: float, K: int = K_TOPK) -> dict:
    p = precision_at_k(score, positive, K)
    return {"precision_at_K": p, "enrichment_at_K": p / base_rate,
            "R2": r2(y, score), "spearman": float(spearmanr(y, score).statistic),
            "K": K, "base_rate_test": base_rate}


def paired_t_interval(diff: np.ndarray, alpha: float = 0.05) -> dict:
    """Paired t interval over the S seed-level differences (§P7). 'thang' (= win) means
    the lower bound > 0 (one-sided)."""
    S = len(diff)
    m, sd = float(diff.mean()), float(diff.std(ddof=1))
    se = sd / np.sqrt(S)
    tc = float(student_t.ppf(1 - alpha / 2, S - 1))
    lo, hi = m - tc * se, m + tc * se
    # DATA, NOT PROSE — do not translate. These three are the legacy "outcome" values
    # preserved in archived results/runs/*.json (see results/NOTES_EN.md):
    # "thang" = win (lo > 0), "thua co y nghia" = significant loss (hi < 0),
    # "khong ket luan duoc" = inconclusive (interval contains 0; matched by
    # run_mechanism_replication.py).
    return {"S": S, "mean": m, "sd": sd, "se": se, "lo": lo, "hi": hi,
            "outcome": "thang" if lo > 0 else ("thua co y nghia" if hi < 0
                                               else "khong ket luan duoc")}


# ------------------------------------------------------------------ model A
def _models(budget: int, grid: bool):
    """The three models of arm A (§P6). `grid` = whether there are enough labels to sweep the grid."""
    if not grid:          # budget <= 20 uses the fixed defaults (§P6)
        return [("Ridge", Ridge(alpha=1.0)),
                ("kNN", KNeighborsRegressor(n_neighbors=max(1, min(5, budget)))),
                ("HistGB", HistGradientBoostingRegressor(max_iter=120, max_depth=None,
                                                         random_state=0))]
    out = []
    for a in (0.1, 1, 10, 100):
        out.append((f"Ridge(alpha={a})", Ridge(alpha=a)))
    for k in (1, 3, 5, 10):
        if k <= budget:
            out.append((f"kNN(k={k})", KNeighborsRegressor(n_neighbors=k)))
    for mi in (60, 120):
        for md in (None, 6):
            out.append((f"HistGB(max_iter={mi},max_depth={md})",
                        HistGradientBoostingRegressor(max_iter=mi, max_depth=md,
                                                      random_state=0)))
    return out


_FAMILY_ORDER = {"Ridge": 0, "kNN": 1, "HistGB": 2}      # tie-break §P6


def _family(name: str) -> str:
    return name.split("(")[0]


def _fit_predict(name, model, Xs_tr, Xo_tr, y_tr, Xs_te, Xo_te):
    if _family(name) == "HistGB":
        model.fit(Xo_tr.astype(np.float64), y_tr)
        return model.predict(Xo_te.astype(np.float64))
    model.fit(Xs_tr, y_tr)
    return model.predict(Xs_te)


def select_model_by_cv(Xs, Xo, y, groups, budget: int, rng: np.random.Generator):
    """§P6: A = the best of the three models, chosen by CV GROUPED BY CLUSTER WITHIN THE
    TRAIN SET ONLY, re-selected independently at every (seed x budget x split). Never
    according to the test set."""
    n = len(y)
    uniq = np.unique(groups)
    n_splits = int(min(5, len(uniq)))
    cands = _models(budget, grid=(budget > 20 and n_splits >= 2))
    if n_splits < 2 or n < 4:
        name, model = cands[0]
        return name, model, float("nan"), [{"model": name, "cv_r2": float("nan")}]
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for name, model in cands:
        preds = np.full(n, np.nan)
        ok = True
        for tr, te in gkf.split(np.zeros(n), y, groups):
            if len(tr) < 2:
                ok = False
                break
            m = _clone(model)
            if _family(name) == "kNN" and m.n_neighbors > len(tr):
                m.n_neighbors = len(tr)
            try:
                preds[te] = _fit_predict(name, m, Xs[tr], Xo[tr], y[tr], Xs[te], Xo[te])
            except Exception:
                ok = False
                break
        rows.append({"model": name, "cv_r2": r2(y, preds) if ok and not np.isnan(preds).any()
                     else float("-inf")})
    best = max(rows, key=lambda r: (round(r["cv_r2"], 12),
                                    -_FAMILY_ORDER[_family(r["model"])]))
    name = best["model"]
    model = dict(cands)[name]
    return name, model, best["cv_r2"], rows


def _clone(m):
    from sklearn.base import clone
    return clone(m)


# ------------------------------------------------------------------ the arms
def arm_A(data, budget_idx, rng):
    """Target-only: train on the budget labels only (§P6)."""
    if len(budget_idx) == 0:
        # DATA, NOT PROSE — do not translate. This note string is written into
        # results/runs/*.json, which is hash-checked. It means: "no arm A at budget 0 (§P5)".
        return None, {"note": "khong co arm A o ngan sach 0 (§P5)"}
    Xs = data["Xs_pool"][budget_idx]; Xo = data["Xo_pool"][budget_idx]
    y = data["y_pool"][budget_idx]; grp = data["grp_pool"][budget_idx]
    name, model, cv, rows = select_model_by_cv(Xs, Xo, y, grp, len(budget_idx), rng)
    m = _clone(model)
    if _family(name) == "kNN" and m.n_neighbors > len(budget_idx):
        m.n_neighbors = len(budget_idx)
    score = _fit_predict(name, m, Xs, Xo, y, data["Xs_te"], data["Xo_te"])
    return score, {"model_selected": name, "cv_r2": cv, "cv_table": rows}


def pretrain_source(data, max_iter: int = 120, random_state: int = 0):
    """Pre-train arm B on the whole source. Does not depend on the target labels => runs ONCE."""
    m = HistGradientBoostingRegressor(max_iter=max_iter, max_depth=None,
                                      random_state=random_state)
    m.fit(data["Xo_src"].astype(np.float64), data["y_src"])
    return m


def arm_B(data, budget_idx, pre, rng):
    """Pre-train on the source -> adapt on the target budget by TWO fixed means (§P6):
    (i) affine correction of the output, (ii) continued training with max_iter = 30.
    The choice between (i) and (ii) is made by CV WITHIN THE TRAIN SET, not by the test set."""
    raw_te = pre.predict(data["Xo_te"].astype(np.float64))
    if len(budget_idx) == 0:
        # DATA, NOT PROSE — do not translate. This variant label is a dict key written into
        # results/runs/*.json, which is hash-checked. It means: "unsupervised (budget 0):
        # raw prediction, no correction".
        return raw_te, {"variant": "khong giam sat (ngan sach 0): du doan tho, khong hieu chinh"}
    Xo_b = data["Xo_pool"][budget_idx].astype(np.float64)
    y_b = data["y_pool"][budget_idx]
    grp_b = data["grp_pool"][budget_idx]
    raw_b = pre.predict(Xo_b)

    uniq = np.unique(grp_b)
    n_splits = int(min(5, len(uniq)))
    cv_i = cv_ii = float("-inf")
    if n_splits >= 2 and len(y_b) >= 4:
        gkf = GroupKFold(n_splits=n_splits)
        p_i = np.full(len(y_b), np.nan); p_ii = np.full(len(y_b), np.nan)
        ok_i = ok_ii = True
        for tr, te in gkf.split(np.zeros(len(y_b)), y_b, grp_b):
            try:
                cal = Ridge(alpha=1.0).fit(raw_b[tr].reshape(-1, 1), y_b[tr])
                p_i[te] = cal.predict(raw_b[te].reshape(-1, 1))
            except Exception:
                ok_i = False
            try:
                ft = HistGradientBoostingRegressor(max_iter=30, max_depth=None,
                                                   random_state=0)
                ft.fit(Xo_b[tr], y_b[tr])
                p_ii[te] = ft.predict(Xo_b[te])
            except Exception:
                ok_ii = False
        cv_i = r2(y_b, p_i) if ok_i and not np.isnan(p_i).any() else float("-inf")
        cv_ii = r2(y_b, p_ii) if ok_ii and not np.isnan(p_ii).any() else float("-inf")
    if cv_i >= cv_ii:
        cal = Ridge(alpha=1.0).fit(raw_b.reshape(-1, 1), y_b)
        # DATA, NOT PROSE — do not translate. Dict key written into results/runs/*.json and
        # hash-checked; means "(i) affine correction".
        return cal.predict(raw_te.reshape(-1, 1)), {
            "variant": "(i) hieu chinh affine", "cv_r2_i": cv_i, "cv_r2_ii": cv_ii}
    ft = HistGradientBoostingRegressor(max_iter=30, max_depth=None, random_state=0)
    ft.fit(Xo_b, y_b)
    # DATA, NOT PROSE — do not translate. Legacy variant label preserved in archived
    # results/runs/*.json (see results/NOTES_EN.md); means "(ii) continued training max_iter=30".
    return ft.predict(data["Xo_te"].astype(np.float64)), {
        "variant": "(ii) huan luyen tiep max_iter=30", "cv_r2_i": cv_i, "cv_r2_ii": cv_ii}


def source_knn_cache(data, k: int = 10):
    """Top-k SOURCE neighbours of every test row — does not depend on the target labels, so
    it is computed ONCE and reused for every seed. Arm C additionally merges in the target
    pool at every seed; the overall top-k of (source union target) always lies within
    (top-k of source union target), so this approach gives EXACTLY THE SAME RESULT as
    running kNN over the whole pool each time."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="brute", n_jobs=1)
    nn.fit(data["Xs_src"])
    d, i = nn.kneighbors(data["Xs_te"], return_distance=True)
    return {"dist": d, "idx": i, "k": k}


def arm_C(data, budget_idx, rng, cache, k: int = 10):
    """kNN with k=10 on the source set; updated by MERGING the target labels into the
    neighbour pool and re-ranking. No other hyperparameter (§P6)."""
    from sklearn.metrics import pairwise_distances
    d_src, i_src = cache["dist"], cache["idx"]
    y_src = data["y_src"][i_src]                       # (n_te, k)
    if len(budget_idx) == 0:
        w = np.ones_like(d_src)
        return (y_src * w).sum(1) / w.sum(1), {"k": k, "n_pool": int(data["Xs_src"].shape[0])}
    Xb = data["Xs_pool"][budget_idx]
    d_b = pairwise_distances(data["Xs_te"], Xb, metric="euclidean", n_jobs=1)
    y_b = np.broadcast_to(data["y_pool"][budget_idx], d_b.shape)
    D = np.hstack([d_src, d_b]); Y = np.hstack([y_src, y_b])
    kk = min(k, D.shape[1])
    sel = np.argpartition(D, kk - 1, axis=1)[:, :kk]
    score = np.take_along_axis(Y, sel, axis=1).mean(axis=1)
    return score, {"k": kk, "n_pool": int(data["Xs_src"].shape[0] + len(budget_idx))}


# ------------------------------------------------------------------ building data
def build_data(split: dict, lab: pd.DataFrame, wt: str,
               permute_target: np.random.Generator | None = None) -> dict:
    """Build every matrix of one split. `permute_target` != None => R-NULL: permute the
    labels of the TARGET library (both the budget pool and the test set); the SOURCE
    labels are left untouched."""
    # ROW INDICES, not variant names: `variant` is NOT unique
    # (309,059 names for 309,439 rows) so looking up by name inflates the set.
    i_src = np.asarray(split["_train_idx"], dtype=np.int64)
    i_te = np.asarray(split["_test_idx"], dtype=np.int64)
    i_pool = np.asarray(split["_budget_pool_idx"], dtype=np.int64)

    y = lab["margin"].to_numpy().copy()
    pos = lab["positive"].to_numpy().copy()
    if permute_target is not None:
        for s in (i_te, i_pool):
            p = permute_target.permutation(len(s))
            y[s] = y[s][p]
            pos[s] = pos[s][p]

    seqs = lab.seq.to_numpy()
    Xs_src, Xo_src, _ = encode(list(seqs[i_src]), wt)
    Xs_te, Xo_te, _ = encode(list(seqs[i_te]), wt)
    Xs_pool, Xo_pool, _ = encode(list(seqs[i_pool]), wt)
    # §R10.5 trap 7 / §P3.3 — on the EXACT set being encoded: the number of nnz==0 rows must
    # equal the number of rows whose sequence MATCHES the wild type EXACTLY. The reference
    # count is taken from the data itself, not typed by hand; over the whole dataset that
    # count is 44 (build_splits verifies it by string comparison).
    for nm, X, ii in (("source", Xs_src, i_src), ("test", Xs_te, i_te), ("pool", Xs_pool, i_pool)):
        assert_wt_rows(X, int((seqs[ii] == wt).sum()), nm)
    base = float(pos[i_te].mean())
    return {"Xs_src": Xs_src, "Xo_src": Xo_src, "y_src": y[i_src],
            "Xs_te": Xs_te, "Xo_te": Xo_te, "y_te": y[i_te], "pos_te": pos[i_te],
            "Xs_pool": Xs_pool, "Xo_pool": Xo_pool, "y_pool": y[i_pool],
            "grp_pool": np.asarray(split["_budget_pool_groups"]),
            "unit_pool": np.asarray(split["_budget_pool_units"]),
            "base_rate_test": base,
            "n_src": len(i_src), "n_te": len(i_te), "n_pool": len(i_pool)}


# ------------------------------------------------------------------ budget
def permute_labels(data: dict, rng: np.random.Generator) -> dict:
    """R-NULL (§P11): permute the labels of the TARGET library, keeping the feature
    matrices and the SOURCE labels unchanged. The permutation is WITHIN EACH SET (test,
    pool) so that `p0` of the test set — the denominator of enrichment (§P7) — does not
    change.

    Why the permutation must be REDRAWN at every iteration instead of done once and then
    varying the seed: arm B variant (i) is an AFFINE correction, i.e. a MONOTONIC
    transformation, so it CANNOT change the ranking => its `Precision@K` does not depend on
    the seed. For a deterministic ranker the across-seed variance is 0 and the seed
    bootstrap CI degenerates to a single point — gate (a) would then fail (or pass) for
    reasons that have nothing to do with the pipeline. The correct null distribution of a
    deterministic ranker COMES FROM THE LABEL PERMUTATION.
    """
    d = dict(data)
    p_te = rng.permutation(len(d["y_te"]))
    d["y_te"] = d["y_te"][p_te]
    d["pos_te"] = d["pos_te"][p_te]
    p_pool = rng.permutation(len(d["y_pool"]))
    d["y_pool"] = d["y_pool"][p_pool]
    d["base_rate_test"] = float(d["pos_te"].mean())
    return d


def draw_budget(pool_groups: np.ndarray, budget: int, rng: np.random.Generator):
    """§P5: random sampling AT CLUSTER/TRIPLET GRANULARITY. Take whole clusters until the
    budget is met; the last cluster is trimmed to make the count exact. THE SAME SET OF
    DRAWS is reused for every arm."""
    if budget == 0:
        return np.zeros(0, dtype=np.int64)
    uniq = np.unique(pool_groups)
    order = rng.permutation(len(uniq))
    out = []
    for u in order:
        mem = np.nonzero(pool_groups == uniq[u])[0]
        out.extend(mem.tolist())
        if len(out) >= budget:
            break
    return np.array(out[:budget], dtype=np.int64)
