#!/usr/bin/env python3
"""
pipeline/run_mechanism_plm.py — the position-cluster mechanism measured again with a
representation that is NOT blind to unseen positions.

  python pipeline/run_mechanism_plm.py

--------------------------------------------------------------------------------
MOTIVATION — representation control for unseen mutated positions
--------------------------------------------------------------------------------
R-MECH_S1 and R-MECH2_T135 show enrichment@96 rising with `g`, the number of
budget labels lying inside the test set's mutated-position cluster.

Under wild-type-relative one-hot encoding, any position never mutated in the
training draw is an all-zero column: Ridge assigns zero weight and tree models
cannot split on it, so test variants differing only at unseen positions receive
tied scores (accounting for the 24.2% constant-score fits in R-MECH_S1). Arm D
changes both the representation and the supervision regime simultaneously.

This control holds the entire R-MECH_S1 design fixed and replaces only the
feature representation with frozen ESM-2 embeddings, which encode every residue
in sequence context regardless of whether it was mutated in training. Comparing
the resulting enrichment-vs-g trend isolates whether the dependence on local
label coverage persists beyond one-hot feature sparsity.

--------------------------------------------------------------------------------
PRE-SPECIFIED READING RULES
--------------------------------------------------------------------------------
Primary quantity: Spearman correlation of mean enrichment@96 against `g`, per
filler (matching the +0.9643 trend measured in R-MECH_S1).

  (R1) TREND SURVIVES — Spearman >= +0.70 for the SS_other series.
       The local-coverage trend persists under dense PLM embeddings and is not
       solely an artifact of one-hot feature sparsity.

  (R2) TREND DIES — Spearman <= +0.30 for the SS_other series, while the
       embedding arm is non-degenerate (see R3).
       The trend is specific to sparse one-hot encoding under a fixed label
       budget rather than a representation-independent property of the landscape.

  (R3) DOES NOT RESOLVE — the embedding arm sits at or below the 1x chance line
       across all `g`, or emits constant scores in a majority of cells.
       The representation is uninformative at this budget, so neither R1 nor R2
       can be concluded from the contrast.

Spearman between +0.30 and +0.70 is deliberately left as "partial": report the
number, state that it neither confirms nor refutes, and do not round it into
either bin.

Secondary, declared here so it cannot be chosen afterwards: the per-seed PAIRED
difference (embedding - one-hot) in enrichment@96 at each (g, filler). This is a
true paired contrast because SEED_BASE and every candidate-index construction are
identical to run_mechanism.py, so cell (g, filler, seed) trains on exactly the
same 100 variants in both runs. It is reported for description; the verdict above
rests on the Spearman trend, not on which representation wins.

--------------------------------------------------------------------------------
WHAT IS HELD FIXED, AND THE ONE THING THAT CHANGES
--------------------------------------------------------------------------------
Held: test set (S1-J70-01, 5,732 rows, 146 positives), budget (100), arm A's
model-selection procedure (§P6: the same three families, the same grid, CV grouped
by cluster inside train only), the metric (Precision@K=96 and enrichment), the
seeds (50) and SEED_BASE (20261112 — identical to run_mechanism.py, on purpose),
the gold/SS_other/EP candidate sets and their CV groups.

Changed: the feature matrix. One-hot relative to wild type (3,881 sparse columns)
becomes a 480-dimensional frozen ESM-2 embedding, mean-pooled over residues.

--------------------------------------------------------------------------------
CHOICES THE PROTOCOL DOES NOT COVER — FIXED HERE, BEFORE THE RUN
--------------------------------------------------------------------------------
1. CHECKPOINT. `esm2_t12_35M_UR50D`, the checkpoint §P6 registers and arm D used,
   from Meta's Hugging Face repository (the declared channel change of
   2026-11-12: channel, not checkpoint). Loaded as EsmForMaskedLM so the
   parameter count still matches §R3's attestation exactly, then only the encoder
   (`model.esm`) is used. Layer count and hidden size are checked and the run
   aborts on mismatch.

2. POOLING. Mean over residue positions, excluding the BOS and EOS tokens and any
   padding. This is the field default for frozen ESM features. No per-position
   features, no attention pooling, no fine-tuning: a tuned pooling scheme would be
   a second degree of freedom and would make a negative result unreadable.

3. SCALING. StandardScaler fit on the 100 TRAINING rows only, applied to the test
   set. One-hot columns are 0/1 and need no scaling; embedding coordinates have
   arbitrary scale, so without this the fixed Ridge alpha grid (0.1, 1, 10, 100)
   and the kNN distance metric would mean something different from what they mean
   in the one-hot run. Fitting the scaler on train only keeps the test set
   untouched; fitting it on everything would leak.

4. SEQUENCE INPUT. The embedding consumes the sequence as stored, whereas the
   one-hot path projects onto the 194 wild-type columns plus an insertion-count
   column (§P3.3). This is a real difference between the two arms and it FAVOURS
   the embedding arm, which therefore cannot explain away an R2 outcome.

5. LABEL STATUS. EXPLORATORY and post hoc, like the experiment it re-measures. It
   does not touch the locked confirmatory test (§P7) and does not change any
   number already in the manuscript.

--------------------------------------------------------------------------------
DEVIATIONS INHERITED FROM run_mechanism.py, RESTATED
--------------------------------------------------------------------------------
Budgets drawn by ROW rather than by cluster (§P5), because the controlled variable
is the number of gold rows; at g = 100 the two fillers coincide and the cell is run
once with filler '-'; EP rows have no cluster ids in the split file so each forms
its own CV group.

--------------------------------------------------------------------------------
COST, MEASURED NOT GUESSED
--------------------------------------------------------------------------------
Only the rows actually drawn are embedded, found by replaying the draw RNG before
loading the model: 47,475 unique sequences (test 5,732 + gold 1,434 + SS_other
17,084 drawn of 28,424 + EP 23,225 drawn of 107,714). Measured throughput on this
machine is 5.7 sequences/s, so embedding is about 2.3 hours, plus roughly 20
minutes of fitting. Embeddings are cached to results/cache/ every 4,096 sequences, so an
interruption costs at most that much work and a rerun costs only the fitting.

Outputs: results/runs/R-MECHPLM_S1.json · results/runs/R-MECHPLM_S1_per_seed.csv
"""
from __future__ import annotations
import hashlib, json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A                      # sets OMP_NUM_THREADS=1 on import

import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
CACHE = ROOT / "results" / "cache"
SPLIT_S1 = "S1-J70-01"
SPLIT_S0 = "S0-TRIP-01"
BUDGET = 100
GOLD_LEVELS = (0, 2, 5, 10, 20, 40, 100)
FILLERS = ("SS_other", "EP")
N_SEEDS = 50
SEED_BASE = 20261112                  # IDENTICAL to run_mechanism.py — makes the
                                      # comparison paired cell by cell
CHECKPOINT = "esm2_t12_35M_UR50D"
HF_REPO = "facebook/esm2_t12_35M_UR50D"
EXPECTED_LAYERS = 12
EXPECTED_HIDDEN = 480
EXPECTED_PARAMS = 33501394            # §R3 attestation, with the LM head
BATCH = 64
SAVE_EVERY = 4096                     # flush the embedding cache this often (resumable)
TREND_SURVIVES = 0.70                 # R1 threshold, fixed before the run
TREND_DIES = 0.30                     # R2 threshold, fixed before the run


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


def require_null_pass() -> None:
    p = RUNS / "R-NULL.json"
    if not p.exists():
        raise SystemExit("STOP: R-NULL.json missing — §P11")
    if not json.loads(p.read_text(encoding="utf-8")).get("PASS"):
        raise SystemExit("STOP: R-NULL did not pass (§P11)")


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidate_sets():
    """Rebuilt with exactly run_mechanism.py's code so the draws are identical."""
    s1 = A.load_split(SPLIT_S1)
    s0 = A.load_split(SPLIT_S0)
    i_te = np.asarray(s1["_test_idx"], dtype=np.int64)
    pool1 = np.asarray(s1["_budget_pool_idx"], dtype=np.int64)
    pool0 = np.asarray(s0["_budget_pool_idx"], dtype=np.int64)
    i_ep = np.asarray(s1["_train_idx"], dtype=np.int64)
    held = list(s1["_held_back_variants"])
    pv = np.asarray(s1["_budget_pool_variants"], dtype=object)
    gold_mask = np.zeros(len(pool1), dtype=bool)
    gold_mask[:len(held)] = True
    assert list(pv[gold_mask]) == held, "_budget_pool_variants order does not match"
    i_gold = pool1[gold_mask]
    i_ss = np.setdiff1d(pool0, i_gold, assume_unique=False)
    for nm, arr in (("gold", i_gold), ("SS_other", i_ss), ("EP", i_ep)):
        assert len(np.intersect1d(arr, i_te)) == 0, f"{nm} overlaps the test set"
    g1 = np.asarray(s1["_budget_pool_groups"], dtype=np.int64)
    g0 = np.asarray(s0["_budget_pool_groups"], dtype=np.int64)
    grp_of = {int(i): int(g) for i, g in zip(pool0, g0)}
    grp_of.update({int(i): int(g) for i, g in zip(pool1, g1)})
    OFF = int(max(g1.max(), g0.max())) + 1
    grp = {"gold": np.array([grp_of[int(i)] for i in i_gold], dtype=np.int64),
           "SS_other": np.array([grp_of[int(i)] for i in i_ss], dtype=np.int64),
           "EP": OFF + np.arange(len(i_ep), dtype=np.int64)}
    return s1, s0, i_te, {"gold": i_gold, "SS_other": i_ss, "EP": i_ep}, grp


def draw(g: int, fill: str, s: int, cand):
    """The draw of run_mechanism.py, reproduced exactly (same rng, same order)."""
    rng = np.random.default_rng(SEED_BASE + 1000 * g + 17 * s +
                                (0 if fill in ("-", "SS_other") else 7))
    picks = []
    if g:
        p = rng.choice(len(cand["gold"]), size=g, replace=False)
        picks.append(("gold", p))
    nf = BUDGET - g
    if nf:
        key = "SS_other" if fill in ("-", "SS_other") else "EP"
        p = rng.choice(len(cand[key]), size=nf, replace=False)
        picks.append((key, p))
    return picks


def needed_indices(cand, i_te) -> np.ndarray:
    need = set(int(i) for i in i_te)
    for g in GOLD_LEVELS:
        for fill in (("-",) if g == BUDGET else FILLERS):
            for s in range(N_SEEDS):
                for key, p in draw(g, fill, s, cand):
                    need.update(int(x) for x in cand[key][p])
    return np.array(sorted(need), dtype=np.int64)


def embed(idx: np.ndarray, seqs: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mean-pooled final-layer ESM-2 embeddings for lab-row indices `idx`.

    RESUMABLE ON PURPOSE. Two and a half hours of forward passes is long enough
    that an interruption is likely, and the first version of this function wrote
    its cache only on completion, so any interruption threw the whole thing away.
    Progress is now flushed every SAVE_EVERY rows, keyed to a digest of the exact
    index list, and a restart continues from the first unfilled row. Resuming
    changes no number: the embedding of a sequence does not depend on which other
    sequences were in the batch (no cross-sequence attention, no batch norm), and
    rows are always written at their own position in the output array.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    stem = CACHE / f"plm_emb_{SPLIT_S1}_{CHECKPOINT}"
    arr_p, meta_p = stem.with_suffix(".npy"), stem.with_suffix(".meta.json")
    idx_sha = hashlib.sha256(idx.tobytes()).hexdigest()

    out, start = None, 0
    if arr_p.exists() and meta_p.exists():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        if m.get("idx_sha256") == idx_sha and m.get("n_total") == len(idx):
            out = np.load(arr_p)
            start = int(m.get("n_done", 0))
            if start >= len(idx):
                print(f"  cache complete: {arr_p.name}", flush=True)
                return out, {"from_cache": True, "cache_sha256": sha256_of(arr_p),
                             "resumed_from_row": None}
            print(f"  resuming from row {start}/{len(idx)}", flush=True)
        else:
            print("  cache present but index set differs — recomputing", flush=True)
    if out is None:
        out = np.zeros((len(idx), EXPECTED_HIDDEN), dtype=np.float32)

    def flush(n_done: int) -> None:
        np.save(arr_p, out)
        meta_p.write_text(json.dumps(
            {"idx_sha256": idx_sha, "n_done": int(n_done), "n_total": int(len(idx)),
             "checkpoint": CHECKPOINT, "split": SPLIT_S1}, indent=2), encoding="utf-8")

    print(f"loading {CHECKPOINT} from {HF_REPO} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(HF_REPO)
    full = EsmForMaskedLM.from_pretrained(HF_REPO).eval()
    cfg = full.config
    if cfg.num_hidden_layers != EXPECTED_LAYERS or cfg.hidden_size != EXPECTED_HIDDEN:
        raise SystemExit(f"STOP: checkpoint identity check failed — §R3 attests "
                         f"{EXPECTED_LAYERS} layers / hidden {EXPECTED_HIDDEN}, loaded "
                         f"{cfg.num_hidden_layers} / {cfg.hidden_size}")
    n_param = int(sum(p.numel() for p in full.parameters()))
    if n_param != EXPECTED_PARAMS:
        raise SystemExit(f"STOP: parameter count {n_param:,} != §R3's {EXPECTED_PARAMS:,}")
    enc = full.esm
    wf = sorted(Path(torch.hub.get_dir()).parent.glob(
        "**/models--facebook--esm2_t12_35M_UR50D/**/*.safetensors"))
    if not wf:
        from huggingface_hub import constants as hf_const
        wf = sorted(Path(hf_const.HF_HUB_CACHE).glob(
            "models--facebook--esm2_t12_35M_UR50D/**/*.safetensors"))
    meta = {"from_cache": False, "n_parameters": n_param,
            "n_layers": int(cfg.num_hidden_layers), "hidden_size": int(cfg.hidden_size),
            "weight_file": str(wf[0]) if wf else None,
            "weight_sha256": sha256_of(wf[0]) if wf else None}
    print(f"  {n_param:,} parameters · sha256 {meta['weight_sha256']}", flush=True)

    t0 = time.perf_counter()
    since_flush = 0
    with torch.no_grad():
        for b0 in range(start, len(idx), BATCH):
            chunk = [str(x) for x in seqs[idx[b0:b0 + BATCH]]]
            bt = tok(chunk, return_tensors="pt", padding=True)
            hs = enc(**bt).last_hidden_state                    # (B, L, 480)
            m = bt["attention_mask"].clone()
            m[:, 0] = 0                                          # drop BOS
            last = bt["attention_mask"].sum(1) - 1
            m[torch.arange(len(chunk)), last] = 0                 # drop EOS
            mf = m.unsqueeze(-1).float()
            out[b0:b0 + len(chunk)] = ((hs * mf).sum(1) / mf.sum(1)).numpy()
            done = b0 + len(chunk)
            since_flush += len(chunk)
            if since_flush >= SAVE_EVERY:
                flush(done)
                since_flush = 0
                rate = (done - start) / max(1e-9, time.perf_counter() - t0)
                print(f"  embedded {done}/{len(idx)} ({rate:.1f}/s, "
                      f"{(len(idx)-done)/max(rate,1e-9)/60:.0f} min left)", flush=True)
    flush(len(idx))
    meta["cache_sha256"] = sha256_of(arr_p)
    meta["embed_seconds"] = round(time.perf_counter() - t0, 1)
    meta["resumed_from_row"] = start if start else None
    return out, meta


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    require_null_pass()
    torch.set_num_threads(8)

    s1, s0, i_te, cand, grp = candidate_sets()
    lab = A.load_labels()
    seqs = lab["seq"].to_numpy()
    y = lab["margin"].to_numpy()
    pos = lab["positive"].to_numpy()
    base = float(pos[i_te].mean())
    assert abs(base - float(s1["base_rate_test"])) < 1e-12

    idx = needed_indices(cand, i_te)
    print(f"test {len(i_te)} · gold {len(cand['gold'])} · SS_other {len(cand['SS_other'])} "
          f"· EP {len(cand['EP'])} · unique to embed {len(idx)}", flush=True)
    emb, emb_meta = embed(idx, seqs)
    row_of = {int(v): k for k, v in enumerate(idx)}
    E_te = emb[[row_of[int(i)] for i in i_te]]

    rows = []
    for g in GOLD_LEVELS:
        for fill in (("-",) if g == BUDGET else FILLERS):
            for s in range(N_SEEDS):
                parts, ytr, groups = [], [], []
                for key, p in draw(g, fill, s, cand):
                    sel = cand[key][p]
                    parts.append(emb[[row_of[int(i)] for i in sel]])
                    ytr.append(y[sel]); groups.append(grp[key][p])
                X_tr = np.vstack(parts)
                y_tr = np.concatenate(ytr)
                gp = np.concatenate(groups)

                sc = StandardScaler().fit(X_tr)          # TRAIN ONLY (choice 3)
                Xs_tr = sc.transform(X_tr)
                Xs_te = sc.transform(E_te)

                t_fit = time.perf_counter()
                # arm A's procedure (§P6) unchanged; the dense matrix is handed to
                # both slots so every family sees the embedding
                name, model, cv_r2, _tbl = A.select_model_by_cv(
                    Xs_tr, Xs_tr, y_tr, gp, BUDGET, np.random.default_rng(s))
                m = A._clone(model)
                if A._family(name) == "kNN" and m.n_neighbors > len(y_tr):
                    m.n_neighbors = len(y_tr)
                score = A._fit_predict(name, m, Xs_tr, Xs_tr, y_tr, Xs_te, Xs_te)
                ev = A.evaluate(score, y[i_te], pos[i_te], base)
                rows.append({"gold": g, "filler": fill, "seed": s, "model": name,
                             "cv_r2": cv_r2,
                             "precision_at_K": ev["precision_at_K"],
                             "enrichment_at_K": ev["enrichment_at_K"],
                             "R2": ev["R2"], "spearman": ev["spearman"],
                             "constant_score": bool(np.ptp(score) == 0),
                             "seconds": time.perf_counter() - t_fit})
            print(f"  g={g:3d} filler={fill:9s} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RUNS / "R-MECHPLM_S1_per_seed.csv", index=False)

    def mean_at(g, fill):
        sub = df[(df.gold == g) & (df.filler == fill)]
        return float(sub.enrichment_at_K.mean()) if len(sub) else None

    summary = []
    for (g, fill), sub in df.groupby(["gold", "filler"], sort=True):
        e = sub.enrichment_at_K.to_numpy()
        summary.append({"gold": int(g), "filler": fill, "S": len(sub),
                        "mean_enrichment": float(e.mean()),
                        "sd_enrichment": float(e.std(ddof=1)),
                        "se_enrichment": float(e.std(ddof=1) / np.sqrt(len(e))),
                        "mean_precision_at_K": float(sub.precision_at_K.mean()),
                        "n_constant_score": int(sub.constant_score.sum()),
                        "model_counts": sub.model.map(A._family).value_counts().to_dict()})

    trend = {}
    for fill in FILLERS:
        xs, ys = [], []
        for g in GOLD_LEVELS:
            v = mean_at(g, fill) if g != BUDGET else mean_at(g, "-")
            if v is not None:
                xs.append(g); ys.append(v)
        trend[fill] = {"gold_levels": xs, "mean_enrichment": ys,
                       "spearman_vs_gold": float(spearmanr(xs, ys).statistic)}

    # --- paired against the one-hot run, cell by cell (secondary, declared above)
    paired = {}
    oh_path = RUNS / "R-MECH_S1_per_seed.csv"
    if oh_path.exists():
        oh = pd.read_csv(oh_path)
        for g in GOLD_LEVELS:
            for fill in (("-",) if g == BUDGET else FILLERS):
                a = df[(df.gold == g) & (df.filler == fill)].sort_values("seed")
                b = oh[(oh.gold == g) & (oh.filler == fill)].sort_values("seed")
                if len(a) == len(b) == N_SEEDS:
                    d = a.enrichment_at_K.to_numpy() - b.enrichment_at_K.to_numpy()
                    paired[f"g={g},{fill}"] = A.paired_t_interval(d)

    sp_ss = trend["SS_other"]["spearman_vs_gold"]
    all_at_or_below_chance = all(v <= 1.0 for v in trend["SS_other"]["mean_enrichment"])
    frac_constant = float(df.constant_score.mean())
    if all_at_or_below_chance or frac_constant > 0.5:
        verdict = ("R3 DOES NOT RESOLVE — the embedding arm is unusable at this budget "
                   "(at or below chance across all g, or constant in a majority of "
                   "cells). Claim NEITHER reading.")
    elif sp_ss >= TREND_SURVIVES:
        verdict = ("R1 TREND SURVIVES — a representation that is not blind to unseen "
                   "positions shows the same dependence on g. The mechanism is not an "
                   "artefact of one-hot encoding.")
    elif sp_ss <= TREND_DIES:
        verdict = ("R2 TREND DIES — the dependence on g is specific to sparse one-hot "
                   "encoding under a fixed label budget rather than dense PLM embeddings.")
    else:
        verdict = (f"PARTIAL — Spearman {sp_ss:+.4f} falls between the pre-fixed "
                   f"thresholds {TREND_DIES} and {TREND_SURVIVES}. It neither confirms "
                   f"nor refutes; report the number and do not round it into a bin.")

    res = {
        "_run_id": "R-MECHPLM_S1", "_script": "pipeline/run_mechanism_plm.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_split_test_from": SPLIT_S1, "_split_hash": s1["16_hash_of_this_file"],
        "_label_version": s1["2_label_version"],
        "_K": A.K_TOPK, "_budget": BUDGET, "_seeds": N_SEEDS, "_seed_base": SEED_BASE,
        "_base_rate_test": base, "_n_positive_test": int(pos[i_te].sum()),
        "_n_test": int(len(i_te)), "_n_embedded": int(len(idx)),
        "_representation": {
            "kind": "frozen ESM-2 mean-pooled final-layer embedding",
            "checkpoint": CHECKPOINT, "hf_repo": HF_REPO,
            "pooling": "mean over residues, BOS/EOS/padding excluded",
            "scaling": "StandardScaler fit on the 100 training rows only",
            "dimension": EXPECTED_HIDDEN, **emb_meta},
        "_label_status": "EXPLORATORY, post hoc — re-measures R-MECH_S1 with a different "
                         "representation. Does not touch the locked confirmatory test (§P7) "
                         "and changes no number already in the manuscript.",
        "_question": "Is the dependence of ranking on position overlap a fact about the "
                     "landscape, or arithmetic about one-hot encoding relative to wild type?",
        "_reading_rule_fixed_before_run": {
            "primary_quantity": "Spearman of mean enrichment@96 against g, SS_other series",
            "R1_trend_survives": f"spearman >= {TREND_SURVIVES}",
            "R2_trend_dies": f"spearman <= {TREND_DIES} (trend specific to sparse one-hot encoding)",
            "R3_does_not_resolve": "at or below 1x across all g, or constant score in a "
                                   "majority of cells — claim neither reading",
            "partial": f"between {TREND_DIES} and {TREND_SURVIVES} — report, do not bin"},
        "_choices_not_covered_by_protocol": [
            "checkpoint: the §P6 checkpoint via the declared HF channel; identity checked "
            "against §R3 (layers, hidden size, parameter count) with abort on mismatch",
            "pooling: mean over residues excluding BOS/EOS — the field default, untuned",
            "scaling: StandardScaler fit on train only (one-hot needs none; embeddings do)",
            "sequence input: consumed as stored, not projected onto the 194 wild-type "
            "columns — a difference that favours the embedding arm"],
        "_deviations_from_protocol": [
            "budgets drawn by ROW rather than by cluster (§P5), as in run_mechanism.py",
            "at g = 100 the fillers coincide — run once, filler '-'",
            "EP rows have no cluster ids, so each forms its own CV group"],
        "VERDICT": verdict,
        "trend_vs_gold": trend,
        "fraction_constant_score": frac_constant,
        "per_cell": summary,
        "paired_vs_onehot_by_seed": paired,
    }
    (RUNS / "R-MECHPLM_S1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n--- mechanism re-measured on frozen ESM-2 embeddings (exploratory) ---")
    for s in summary:
        print(f"  g={s['gold']:3d} filler={s['filler']:9s} enrichment "
              f"{s['mean_enrichment']:.4f} (se {s['se_enrichment']:.4f})  "
              f"P@96 {s['mean_precision_at_K']:.4f}  const {s['n_constant_score']:2d}/50")
    for fill, tr in trend.items():
        print(f"  trend vs g, filler {fill}: spearman {tr['spearman_vs_gold']:+.4f}")
    print(f"  constant-score fraction overall: {frac_constant:.4f}")
    print(f"\n  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
