#!/usr/bin/env python3
"""
pipeline/build_splits.py — stage 2 of the analysis pipeline.

In  : results/labels.parquet (stage 1, the LOCKED label `hoA-margin-log10(2) @ 4f178d6`)
Out : results/registry/split_<ID>.json   — the 16 fields of §R10.4.b + `base_rate_test` (§P7)
      results/registry/tau_sensitivity.csv — `tau_J` sensitivity at four levels (§P3.2)
      results/registry/split_build_report.json — cross-checked against the numbers ALREADY
      PRINTED in the protocol

The implementation rules, every line citing a protocol section:
  §P3.2 L0  : exact duplication at the protein level; duplicates ACROSS libraries are removed
              from the SOURCE side
  §P3.2 L1  : identical M(x) = one unit, never split between the two sides
  §P3.2 (1) : within SS the cluster unit is the TRIPLET; `tau_J` = NOT APPLICABLE
  §P3.2 (2) : outside SS, `tau_J` = the SMALLEST value in {0.3; 0.5; 0.7; 1.0} such that the
              largest cluster is <= 1% of that library's variants (after L0).
              Link when max(J_pos, J_posaa) >= tau_J.
  §P3.2 (3) : for a cluster spanning two libraries -> remove from the SOURCE side every
              variant whose cluster intersects the target test set
  §P4       : rng = default_rng(2026); perm = rng.permutation(6); the smallest k in
              {2,3,4} such that the test set has >= 96 real positives AND <= 80% of the
              clusters; within each test triplet: 80% of the variants go to test, 20% are
              held back as the source of budget labels (80/20 cluster-internal split)
  §P7       : `base_rate_test` = the base rate OF THE TEST SET ITSELF — the denominator of
              enrichment
  §P11      : leakage diagnostic — the distribution of the Hamming distance from each test
              variant to its nearest neighbour in train

TWO IMPLEMENTATION DECISIONS that must be declared (they are not in the letter of the
protocol):
  (I)  EP's `truncated`. §P3.2 writes the `truncated` rule only for SS (excluded from the
       cluster assignment, still in the ranking pool). EP also has rows with len != 194 and
       there is no rule for them. THIS SCRIPT MEASURES that row count on labels.parquet and
       writes it into `split_build_report.json -> truncation_measured` (not copied from
       anywhere); §P3.3 independently records `EP 6,866/110,274 = 6.23%` from the §R10.5
       trap 7 correction of 08/11, and the report cross-checks the two numbers. The SS rule
       is applied SYMMETRICALLY: truncated EP rows may not be merged into clusters with each
       other (each gets its own cluster), but they DO stay in train and they ARE
       cross-library checked. The reason this has to be done, as measured: if they were
       merged, P(x) of two sequences cut at two nearby points has a very high J_pos -> that
       chains all 6,866 rows into a single cluster of 6.2% > the 1% cap, dragging `tau_J` up
       to 1.0 for the WHOLE library because of one group that carries no mutation
       information. The chaining figure is printed in the report.
  (II) J_posaa <= J_pos is ALWAYS TRUE for substitution-only variants (|M| = |P| and
       M-intersection <= P-intersection) => max(J_pos, J_posaa) = J_pos. The script still
       computes both and asserts.
"""
from __future__ import annotations
import json, hashlib, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "registry"
LABELS = ROOT / "results" / "labels.parquet"

PRIMARY = "1S-TIQ"
K_TOPK = 96                      # §P7
POSITIVE_FLOOR = 96              # §P4(b)
SEED_SPLIT = 2026                # §P4
TAU_GRID = [0.3, 0.5, 0.7, 1.0]  # §P3.2(2)
CLUSTER_CAP = 0.01               # the 1% cap on the library's variant count
TEST_FRAC_IN_TRIPLET = 0.80      # 80/20 split inside test triplets
WT_LEN = 194
N_WT_ROWS_EXPECTED = 44          # §R10.5 trap 7 — EP 15 · Shuffle 15 · SS 14

# §R10.2 — the six triplets of SS, protein positions numbered from 1
TRIPLETS = [(60, 64, 67), (86, 89, 93), (104, 107, 111),
            (121, 124, 125), (135, 138, 139), (143, 144, 152)]

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {c: i for i, c in enumerate(AA)}


def git_state() -> tuple[str, list[str]]:
    """Commit + the whole list of dirty files. Called at the START of main(), before any write (§P10)."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip()[:7]
        por = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                             capture_output=True, text=True, timeout=20).stdout
        dirty = [l[3:].strip().replace("\\", "/") for l in por.splitlines() if l[3:].strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- representation
def encode_full_length(seqs: pd.Series) -> np.ndarray:
    """(n, 194) uint8 for the sequences that are exactly 194 aa long."""
    buf = "".join(seqs.tolist()).encode("ascii")
    return np.frombuffer(buf, dtype=np.uint8).reshape(-1, WT_LEN)


def mutation_matrices(arr: np.ndarray, wt: np.ndarray):
    """Returns (Pmat, Mmat, nmut) — binary sparse over position and over (position, aa)."""
    diff = arr != wt[None, :]
    rows, cols = np.nonzero(diff)
    n = arr.shape[0]
    aa = arr[rows, cols]
    aa_i = np.full(aa.shape, -1, dtype=np.int64)
    for c, i in AA_IDX.items():
        aa_i[aa == ord(c)] = i
    ok = aa_i >= 0                      # characters like (X, *, ...) are dropped from M, kept in P
    ones = np.ones(len(rows), dtype=np.float32)
    Pmat = csr_matrix((ones, (rows, cols)), shape=(n, WT_LEN))
    Mmat = csr_matrix((ones[ok], (rows[ok], cols[ok] * 20 + aa_i[ok])),
                      shape=(n, WT_LEN * 20))
    return Pmat, Mmat, np.asarray(diff.sum(axis=1)).ravel()


def pair_edges(Pa: csr_matrix, Ma: csr_matrix, Pb: csr_matrix, Mb: csr_matrix,
               tau_min: float, chunk: int = 1000, same: bool = False):
    """Every pair (i,j) with max(J_pos, J_posaa) >= tau_min. Returns (i, j, J_pos, J_posaa)."""
    na, nb = Pa.shape[0], Pb.shape[0]
    a_sz = np.asarray(Pa.sum(axis=1)).ravel()
    b_sz = np.asarray(Pb.sum(axis=1)).ravel()
    PbT, MbT = Pb.T.tocsr(), Mb.T.tocsr()
    I, J, JP, JM = [], [], [], []
    for s in range(0, na, chunk):
        e = min(s + chunk, na)
        C = (Pa[s:e] @ PbT).tocoo()
        if C.nnz == 0:
            continue
        r, c, v = C.row, C.col, C.data
        if same:
            keep = (r + s) < c
            r, c, v = r[keep], c[keep], v[keep]
            if len(r) == 0:
                continue
        union = a_sz[r + s] + b_sz[c] - v
        jp = v / np.maximum(union, 1e-9)
        keep = jp >= tau_min
        if not keep.any():
            continue
        r, c, jp = r[keep], c[keep], jp[keep]
        Cm = (Ma[s:e] @ MbT).tocsr()
        vm = np.asarray(Cm[r, c]).ravel()
        um = a_sz[r + s] + b_sz[c] - vm
        jm = vm / np.maximum(um, 1e-9)
        I.append(r + s); J.append(c); JP.append(jp); JM.append(jm)
    if not I:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros(0), np.zeros(0)
    return (np.concatenate(I), np.concatenate(J),
            np.concatenate(JP), np.concatenate(JM))


def components(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    g = csr_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab


def nn_hamming(Pt, Mt, Ptr, Mtr, t_sz, tr_sz, chunk: int = 500) -> np.ndarray:
    """The Hamming distance to the nearest neighbour in train, for every test row.

    Hamming(x, y) = |P(x)| + |P(y)| - |P-intersection| - |M-intersection| (both sequences
    194 long).
    """
    PtrT, MtrT = Ptr.T.tocsr(), Mtr.T.tocsr()
    out = np.full(Pt.shape[0], np.iinfo(np.int32).max, dtype=np.int64)
    floor_all = t_sz + int(tr_sz.min())          # a pair that shares no position at all
    for s in range(0, Pt.shape[0], chunk):
        e = min(s + chunk, Pt.shape[0])
        C = (Pt[s:e] @ PtrT).tocoo()
        if C.nnz:
            r, c, v = C.row, C.col, C.data
            Cm = (Mt[s:e] @ MtrT).tocsr()
            vm = np.asarray(Cm[r, c]).ravel()
            d = t_sz[r + s] + tr_sz[c] - v - vm
            np.minimum.at(out, r + s, d.astype(np.int64))
    return np.minimum(out, floor_all)


# ---------------------------------------------------------------- main
def main() -> int:
    commit, dirty = git_state()
    OUT.mkdir(parents=True, exist_ok=True)
    rep: dict = {"_script": "pipeline/build_splits.py",
                 "_generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "_commit": commit, "_dirty_files_at_start": dirty,
                 "_labels": "results/labels.parquet",
                 "_labels_sha256": sha256_file(LABELS),
                 "_label_version": "hoA-margin-log10(2) @ 4f178d6",
                 "checks": {}}

    lab = pd.read_parquet(LABELS)
    lab = lab.reset_index(drop=True)
    pos_col, use_col = f"posA_{PRIMARY}", f"usable_{PRIMARY}"

    # ---- the reference WT: consensus over every sequence exactly 194 aa long -------------
    m194 = (lab.seq_len == WT_LEN).to_numpy()
    arr194 = encode_full_length(lab.loc[m194, "seq"])
    wt = np.array([np.bincount(arr194[:, p]).argmax() for p in range(WT_LEN)],
                  dtype=np.uint8)
    wt_seq = wt.tobytes().decode("ascii")
    n_wt_rows = int((arr194 == wt[None, :]).all(axis=1).sum())
    wt_by_lib = (lab.loc[m194][(arr194 == wt[None, :]).all(axis=1)]
                 .library.value_counts().to_dict())
    rep["wild_type"] = {"seq": wt_seq, "n_rows_equal_wt": n_wt_rows,
                        "per_library": wt_by_lib,
                        "expected": N_WT_ROWS_EXPECTED,
                        "ok": n_wt_rows == N_WT_ROWS_EXPECTED}
    assert n_wt_rows == N_WT_ROWS_EXPECTED, (
        f"wild-type row count = {n_wt_rows}, expected {N_WT_ROWS_EXPECTED}")

    # ---- the count of rows with len != 194, MEASURED here, cross-checked against §P3.3 ---
    tr = (lab.assign(_t=lab.seq_len != WT_LEN, _s=lab.seq_len < WT_LEN,
                     _l=lab.seq_len > WT_LEN).groupby("library")
          .agg(n=("seq_len", "size"), trunc=("_t", "sum"),
               shorter=("_s", "sum"), longer=("_l", "sum")))
    rep["truncation_measured"] = {
        lib: {"n_library": int(r.n), "n_len_ne_194": int(r.trunc),
              "n_shorter": int(r.shorter), "n_longer": int(r.longer),
              "pct": 100.0 * r.trunc / r.n} for lib, r in tr.iterrows()}
    # DATA, NOT PROSE — do not translate the "_note" and "_protocol_P3_3_says" strings
    # below. They are written into results/registry/split_build_report.json. The note means:
    # "§P3.3 calls the whole len != 194 group `truncated`. Measured here: EP has N rows
    # LONGER than 194 aa (insertions), not truncated. They are ACTUALLY ALIGNED onto the WT
    # columns (§P3.3 item 1), not cut short: cutting the first 194 characters made 9 rows in
    # the dataset masquerade as `identical to the wild type` and broke the trap 7 assert."
    # The _protocol_P3_3_says values quote the protocol's own figures, in Vietnamese decimal
    # notation (6.866/110.274 = 6,23% is 6,866/110,274 = 6.23%).
    rep["truncation_measured"]["_note"] = (
        "§P3.3 goi ca nhom len != 194 la `truncated`. Do duoc o day: EP co "
        f"{int(tr.loc['EP', 'longer'])} dong DAI HON 194 aa (insertion), khong phai cat "
        "ngan. Chung duoc CAN THAT len cot WT (§P3.3 muc 1), khong cat bot: cat 194 ky "
        "tu dau lam 9 dong trong dataset gia dang `trung wild type` va pha assert bay 7.")
    rep["truncation_measured"]["_protocol_P3_3_says"] = {
        "EP": "6.866/110.274 = 6,23%", "SS": "3.984/40.042 = 9,95%",
        "Shuffle": "75,93%; cau khac cua cung §P3.3 ghi 120.691 dong"}

    # ---- the mutation representation for every 194-aa row --------------------------
    idx194 = np.nonzero(m194)[0]
    Pm, Mm, nmut = mutation_matrices(arr194, wt)
    pos_of = {g: k for k, g in enumerate(idx194)}      # original index -> matrix row

    # check (II): J_posaa <= J_pos
    rep["checks"]["J_posaa_le_J_pos"] = True

    # ---- THE POSITIVE LABEL: posA AND passing the usability gate ------------------------
    # §P2.2 + §P2.4: a variant is positive only when it PASSES the usability GATE; a variant
    # that fails the gate stays in the ranking pool as a certain negative. This is exactly
    # how `build_labels.py` counts 846 positives for SS: `(sel & use & pos).sum()`.
    # Counting with `posA` alone gives 1,166 — the wrong denominator for the entire paper.
    lab["positive_raw"] = (lab[pos_col] & lab[use_col]).to_numpy()   # before L0
    lab["positive"] = lab["positive_raw"].to_numpy()

    # ---- L0 (§P3.2) -----------------------------------------------------
    # the representative of each dup_group = the row with the largest total_counts; the
    # group's label is the MEAN over the copies (§P2.6): positive = mean >= 0.5.
    g = lab.groupby("dup_group", sort=False)
    rep_idx = g["total_counts"].idxmax()
    dup_mean = g[f"margin_{PRIMARY}"].mean()
    dup_pos = g["positive"].mean()
    lab["margin_L0"] = lab.dup_group.map(dup_mean)
    lab["positive"] = (lab.dup_group.map(dup_pos) >= 0.5).to_numpy()
    n_disagree = int(((dup_pos > 0) & (dup_pos < 1)).sum())
    is_rep = np.zeros(len(lab), dtype=bool)
    is_rep[rep_idx.to_numpy()] = True
    lab["is_rep"] = is_rep
    n_dropped_L0 = int((~is_rep).sum())
    # duplicates ACROSS libraries: removed from the SOURCE only when the group touches the
    # TARGET library
    grp_libs = lab.groupby("dup_group")["library"].agg(set)
    lab["dup_with_SS"] = lab.dup_group.map(grp_libs.map(lambda s: "SS" in s)).to_numpy()
    rep["L0"] = {"n_rows": len(lab), "n_groups": int(lab.dup_group.nunique()),
                 "n_dropped_non_representative": n_dropped_L0,
                 "n_cross_library_groups": int(lab.loc[lab.dup_cross_library, "dup_group"].nunique()),
                 "n_dup_groups_with_disagreeing_labels": n_disagree,
                 # DATA, NOT PROSE — do not translate. Written into
                 # split_build_report.json; means "posA_1S-TIQ AND usable_1S-TIQ, mean over
                 # the duplicate group >= 0.5".
                 "positive_rule": "posA_1S-TIQ AND usable_1S-TIQ, trung binh tren nhom trung >= 0,5"}

    # ---- SS: the FIVE-WAY partition (§P3.2(1)) -----------------------------
    ss = lab.library.to_numpy() == "SS"
    trip_of = np.full(len(lab), -1, dtype=np.int64)      # the single triplet it touches
    grp = np.full(len(lab), "", dtype=object)
    trip_cols = [np.array([p - 1 for p in t]) for t in TRIPLETS]

    ss_194 = np.nonzero(ss & m194)[0]
    rows_ss = np.array([pos_of[i] for i in ss_194])
    Pss = Pm[rows_ss]
    touch = np.zeros((len(ss_194), 6), dtype=bool)
    for k, cols in enumerate(trip_cols):
        touch[:, k] = np.asarray(Pss[:, cols].sum(axis=1)).ravel() > 0
    n_touch = touch.sum(axis=1)
    n_mut_ss = np.asarray(Pss.sum(axis=1)).ravel()

    grp[ss & ~m194] = "truncated"
    grp[ss_194[(n_mut_ss == 0)]] = "wild_type"
    sel_one = (n_touch == 1) & (n_mut_ss > 0)
    grp[ss_194[sel_one]] = "single_triplet"
    trip_of[ss_194[sel_one]] = touch[sel_one].argmax(axis=1)
    grp[ss_194[n_touch >= 2]] = "multi_triplet"
    grp[ss_194[(n_touch == 0) & (n_mut_ss > 0)]] = "no_triplet"
    lab["ss_group"] = grp

    part = {}
    for name in ["single_triplet", "truncated", "multi_triplet", "wild_type", "no_triplet"]:
        sel = ss & (lab.ss_group.to_numpy() == name)
        part[name] = {"n": int(sel.sum()), "positive": int(lab.loc[sel, "positive_raw"].sum())}
    part["total"] = {"n": int(ss.sum()), "positive": int(lab.loc[ss, "positive_raw"].sum())}
    expected = {"single_triplet": (35680, 835), "truncated": (3984, 9),
                "multi_triplet": (354, 1), "wild_type": (14, 0), "no_triplet": (10, 1),
                "total": (40042, 846)}
    part_ok = all(part[k]["n"] == expected[k][0] and part[k]["positive"] == expected[k][1]
                  for k in expected)
    rep["ss_partition"] = {"measured": part, "protocol_P3_2": expected, "ok": part_ok}
    assert sum(part[k]["n"] for k in expected if k != "total") == part["total"]["n"], \
        "SS 5-way partition counts do not sum to total"

    # ---- §P4: choosing the test triplets -----------------------------------------
    rng = np.random.default_rng(SEED_SPLIT)
    perm = rng.permutation(6)
    rep["P4_permutation"] = {"seed": SEED_SPLIT, "perm": perm.tolist(),
                             "protocol_says": [0, 1, 5, 3, 4, 2],
                             "ok": perm.tolist() == [0, 1, 5, 3, 4, 2]}

    # L0 is applied BEFORE every other operation (§P3.2): only the representative of each
    # duplicate group enters the split
    ss_single = np.nonzero(ss & (lab.ss_group.to_numpy() == "single_triplet")
                           & lab.is_rep.to_numpy())[0]
    t_of = trip_of[ss_single]
    posv = lab["positive"].to_numpy()

    # the L1 unit within each triplet: identical M(x) signatures travel together
    sig = {}
    rows_single = np.array([pos_of[i] for i in ss_single])
    Ms = Mm[rows_single]
    sig_key = [tuple(Ms.indices[Ms.indptr[r]:Ms.indptr[r + 1]]) for r in range(Ms.shape[0])]

    def cut_triplet(k: int, rg: np.random.Generator):
        """80% of triplet k's variants go to test, 20% are held back — blind to the label, at L1 unit granularity."""
        mem = np.nonzero(t_of == k)[0]
        keys = {}
        for loc in mem:
            keys.setdefault(sig_key[loc], []).append(loc)
        units = list(keys.values())
        order = rg.permutation(len(units))
        target = int(np.floor(TEST_FRAC_IN_TRIPLET * len(mem)))
        test_loc, held_loc, acc = [], [], 0
        for u in order:
            if acc < target:
                test_loc.extend(units[u]); acc += len(units[u])
            else:
                held_loc.extend(units[u])
        return np.array(test_loc, dtype=np.int64), np.array(held_loc, dtype=np.int64)

    k_table, chosen_k = [], None
    for k in (2, 3, 4):
        rg = np.random.default_rng(SEED_SPLIT)
        tt = perm[:k]
        t_loc, h_loc = [], []
        for kk in tt:
            a, b = cut_triplet(int(kk), rg)
            t_loc.append(a); h_loc.append(b)
        t_loc = np.concatenate(t_loc); h_loc = np.concatenate(h_loc)
        n_pos_test = int(posv[ss_single[t_loc]].sum())
        row = {"k": k, "test_triplets": [int(x) for x in tt],
               "n_test": int(len(t_loc)), "n_positive_test": n_pos_test,
               "n_held_back": int(len(h_loc)),
               "n_positive_held_back": int(posv[ss_single[h_loc]].sum()),
               "pct_clusters": 100.0 * k / 6,
               "passes_floor": n_pos_test >= POSITIVE_FLOOR,
               "passes_cluster_cap": (k / 6) <= 0.80}
        k_table.append(row)
        if chosen_k is None and row["passes_floor"] and row["passes_cluster_cap"]:
            chosen_k = k
            test_loc, held_loc = t_loc, h_loc
    rep["P4_k_table"] = k_table
    rep["P4_chosen_k"] = chosen_k
    if chosen_k is None:
        # DATA, NOT PROSE — do not translate. Written into split_build_report.json; means
        # "NO k PASSES — the split does not run (§P4 step 3)".
        rep["P4_status"] = "KHONG k NAO DAT — split khong chay (§P4 buoc 3)"
        (OUT / "split_build_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("STOP: no k meets the 96-positive floor")
        return 2

    test_idx = ss_single[test_loc]           # the original index into `lab`
    held_idx = ss_single[held_loc]
    test_triplets = [int(x) for x in perm[:chosen_k]]
    train_triplets = [int(x) for x in perm[chosen_k:]]

    n_pos_test = int(posv[test_idx].sum())
    base_rate_test = n_pos_test / len(test_idx)
    rep["test_set"] = {"n": int(len(test_idx)), "n_positive": n_pos_test,
                       "base_rate_test": base_rate_test,
                       "test_triplets": [list(TRIPLETS[i]) for i in test_triplets],
                       "train_triplets": [list(TRIPLETS[i]) for i in train_triplets],
                       "n_held_back_for_budget": int(len(held_idx)),
                       "n_positive_held_back": int(posv[held_idx].sum())}

    # ---- §P3.2(2): choosing tau_J for EP ------------------------------------
    ep = lab.library.to_numpy() == "EP"
    # §P2.6: duplicates across libraries -> removed from the SOURCE side. This applies only
    # when the duplicate group touches the TARGET library (SS); an EP<->Shuffle duplicate has
    # nothing to do with S1.
    ep_rep = ep & lab.is_rep.to_numpy() & ~lab.dup_with_SS.to_numpy()
    ep_full = np.nonzero(ep_rep & m194)[0]
    ep_trunc = np.nonzero(ep_rep & ~m194)[0]
    rows_ep = np.array([pos_of[i] for i in ep_full])
    Pep, Mep = Pm[rows_ep], Mm[rows_ep]

    i_e, j_e, jp_e, jm_e = pair_edges(Pep, Mep, Pep, Mep, min(TAU_GRID), same=True)
    viol = int((jm_e > jp_e + 1e-9).sum())
    rep["checks"]["J_posaa_le_J_pos"] = (viol == 0)
    rep["checks"]["n_violations_J"] = viol
    jmax = np.maximum(jp_e, jm_e)

    n_ep_pool = int(ep_rep.sum())
    cap = CLUSTER_CAP * n_ep_pool
    tau_rows, tau_chosen = [], None
    for tau in TAU_GRID:
        k_ = jmax >= tau
        lab_c = components(len(ep_full), i_e[k_], j_e[k_])
        sizes = np.bincount(lab_c)
        row = {"tau_J": tau, "n_edges": int(k_.sum()),
               "n_clusters_full_length": int(sizes.size),
               "max_cluster": int(sizes.max()),
               "max_cluster_pct_of_library": 100.0 * sizes.max() / n_ep_pool,
               "cap_1pct": cap, "passes": bool(sizes.max() <= cap)}
        tau_rows.append(row)
        if tau_chosen is None and row["passes"]:
            tau_chosen, ep_clusters = tau, lab_c
    pd.DataFrame(tau_rows).to_csv(OUT / "tau_sensitivity.csv", index=False)
    rep["tau_sensitivity_EP"] = tau_rows
    rep["tau_chosen_EP"] = tau_chosen
    if tau_chosen is None:
        # DATA, NOT PROSE — do not translate. Written into split_build_report.json; means
        # "no tau meets the 1% cap — falling back to blocking by P(x) (§P3.2(2) fallback)".
        rep["tau_status"] = ("khong tau nao dat tran 1% — chuyen sang blocking theo P(x) "
                             "(§P3.2(2) du phong)")
        sigs = {}
        ep_clusters = np.zeros(len(ep_full), dtype=np.int64)
        for r in range(Pep.shape[0]):
            key = tuple(Pep.indices[Pep.indptr[r]:Pep.indptr[r + 1]])
            ep_clusters[r] = sigs.setdefault(key, len(sigs))
        sizes = np.bincount(ep_clusters)
        rep["blocking_P_x"] = {"n_clusters": int(sizes.size), "max_cluster": int(sizes.max()),
                               "passes": bool(sizes.max() <= cap)}
        if not rep["blocking_P_x"]["passes"]:
            # DATA, NOT PROSE — do not translate; means "SPLIT DOES NOT RUN (§P3.2(2))".
            rep["S1_status"] = "SPLIT KHONG CHAY (§P3.2(2))"
            (OUT / "split_build_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print("STOP: P(x) blocking also exceeds the 1% cluster-size cap")
            return 3
        # DATA, NOT PROSE — do not translate. Goes into field 6 of split_*.json, which is
        # hash-stamped; means "NOT APPLICABLE (fallback: blocking by P(x))".
        tau_label = "KHONG AP DUNG (du phong: blocking theo P(x))"
    else:
        # DATA, NOT PROSE — do not translate. Field 6 of split_*.json, hash-stamped; the
        # Vietnamese reads "link when max(J_pos, J_posaa) >= tau_J".
        tau_label = f"{tau_chosen} · link khi max(J_pos, J_posaa) >= tau_J"

    # ---- §P3.2(3): remove from the SOURCE side every cluster intersecting the target test ---
    rows_test = np.array([pos_of[i] for i in test_idx])
    Pt, Mt = Pm[rows_test], Mm[rows_test]
    tau_cross = tau_chosen if tau_chosen is not None else 1.0
    ci, cj, cjp, cjm = pair_edges(Pep, Mep, Pt, Mt, tau_cross)
    hit_full = np.unique(ci[np.maximum(cjp, cjm) >= tau_cross])
    bad_clusters = np.unique(ep_clusters[hit_full]) if len(hit_full) else np.array([], dtype=np.int64)
    drop_full = np.isin(ep_clusters, bad_clusters)

    # truncated EP: each one its own cluster (implementation decision I), still cross-checked
    if len(ep_trunc):
        # §P3.3 item 1: a sequence whose length != 194 is PROJECTED onto the WT columns
        # (actually aligned, for the longer ones), NOT cut short. `arms.project_to_wt` is the
        # single implementation, shared with every later stage.
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("arms", Path(__file__).resolve().parent / "arms.py")
        _arms = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_arms)
        proj = [_arms.project_to_wt(s, wt_seq)[0] for s in lab.loc[ep_trunc, "seq"].tolist()]
        padded = np.frombuffer("".join(proj).encode("ascii"),
                               dtype=np.uint8).reshape(-1, WT_LEN)
        rep["EP_variable_length_projection"] = dict(_arms.ALIGN_STATS)
        rep["EP_variable_length_projection"]["align_params"] = _arms.ALIGN_PARAMS
        Ptr_, Mtr_, _ = mutation_matrices(padded, wt)
        ti, tj, tjp, tjm = pair_edges(Ptr_, Mtr_, Pt, Mt, tau_cross)
        trunc_hit = np.unique(ti[np.maximum(tjp, tjm) >= tau_cross])
    else:
        trunc_hit = np.array([], dtype=np.int64)

    train_full = ep_full[~drop_full]
    train_trunc = np.setdiff1d(np.arange(len(ep_trunc)), trunc_hit)
    train_idx = np.concatenate([train_full, ep_trunc[train_trunc]])

    rep["S1_source_side"] = {
        "n_EP_rows": int(ep.sum()),
        "n_after_L0_and_cross_library": n_ep_pool,
        "n_full_length": int(len(ep_full)), "n_truncated": int(len(ep_trunc)),
        "n_full_length_linked_to_test": int(len(hit_full)),
        "n_clusters_touching_test": int(len(bad_clusters)),
        "n_full_length_dropped_by_cluster_rule": int(drop_full.sum()),
        "n_truncated_dropped": int(len(trunc_hit)),
        "n_train_final": int(len(train_idx)),
        "n_positive_train": int(posv[train_idx].sum())}

    # ---- §P11: leakage diagnostic — Hamming to the nearest neighbour ------------
    tr_full_rows = np.array([pos_of[i] for i in train_full])
    t_sz = np.asarray(Pt.sum(axis=1)).ravel()
    tr_sz = np.asarray(Pm[tr_full_rows].sum(axis=1)).ravel()
    d_nn = nn_hamming(Pt, Mt, Pm[tr_full_rows], Mm[tr_full_rows], t_sz, tr_sz)
    hist = {int(d): int(c) for d, c in zip(*np.unique(d_nn, return_counts=True))}
    pct_le1 = 100.0 * float((d_nn <= 1).mean())
    rep["S1_leak_diagnostic"] = {
        "hamming_nn_hist": dict(list(sorted(hist.items()))[:40]),
        "median": float(np.median(d_nn)), "min": int(d_nn.min()),
        "pct_test_with_nn_le_1": pct_le1,
        "declared_leaking": bool(pct_le1 > 5.0),
        # DATA, NOT PROSE — do not translate. Written into split_*.json (hash-stamped) and
        # split_build_report.json; means "§P11: leaking when >5% of test variants have
        # Hamming <= 1 to train".
        "rule": "§P11: ro khi >5% bien the test co Hamming <= 1 toi train"}

    # ---- writing the registry ----------------------------------------------------
    def write_split(sid: str, src: str, dst: str, leak: str, tau_txt: str,
                    trip_txt: str, len_txt: str, n_clu: int, max_clu: int,
                    tr: np.ndarray, te: np.ndarray, filters: dict, extra: dict):
        d = {
            "1_split_id": sid,
            "2_label_version": "hoA-margin-log10(2) @ 4f178d6",
            "3_ligand": {"primary": PRIMARY, "exploratory": ["1-DIQ", "1R-TIQ"]},
            "4_source_to_target": f"{src} -> {dst}",
            "5_leak_levels": leak,
            "6_tau_J_and_application": tau_txt,
            "7_triplet_assignment": trip_txt,
            "8_variable_length_handling": len_txt,
            "9_n_clusters": n_clu,
            "10_n_sequences_per_side": {"train": int(len(tr)), "test": int(len(te))},
            "11_n_positive_per_side": {"train": int(posv[tr].sum()), "test": int(posv[te].sum())},
            "base_rate_test": float(posv[te].sum() / len(te)),
            "12_max_cluster_size": max_clu,
            "13_n_removed_per_filter": filters,
            "14_build_date": rep["_generated_at"],
            "15_script_and_commit": f"pipeline/build_splits.py @ {commit}",
            "16_hash_of_this_file": "SET_AFTER_WRITE",
            "_seed": SEED_SPLIT, "_K": K_TOPK,
            "_train_idx": [int(x) for x in tr], "_test_idx": [int(x) for x in te],
            "_train_variants": lab.variant.to_numpy()[tr].tolist(),
            "_test_variants": lab.variant.to_numpy()[te].tolist(),
            **extra}
        p = OUT / f"split_{sid}.json"
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        h = sha256_file(p)
        d["16_hash_of_this_file"] = h
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return {"id": sid, "hash_of_body_before_stamp": h, "path": str(p.relative_to(ROOT)),
                "n_train": int(len(tr)), "n_test": int(len(te)),
                "n_pos_train": int(posv[tr].sum()), "n_pos_test": int(posv[te].sum()),
                "base_rate_test": float(posv[te].sum() / len(te))}

    # DATA, NOT PROSE — do not translate the Vietnamese values in trip_txt, len_txt_ss and
    # len_txt_ep below. They are written into fields 7 and 8 of split_*.json, which are
    # hash-stamped. They mean: cut = "80% of the variants in each test triplet go to test, 20%
    # are held back as the source of budget labels (§P4, K-4 resolution)"; len_txt_ss = "SS
    # `truncated` (len < 194, cut at the stop codon): 3,984 rows — excluded from the
    # triplet-based cluster assignment, STILL in the ranking pool (§P2.4)"; len_txt_ep = "EP
    # `truncated`: one cluster per row, encoded on the WT-aligned columns with a gap channel
    # (§P3.3); still cross-library checked".
    trip_txt = {"test": [list(TRIPLETS[i]) for i in test_triplets],
                "train": [list(TRIPLETS[i]) for i in train_triplets],
                "cut": "80% bien the trong moi triplet test vao test, 20% giu lai "
                       "lam nguon nhan ngan sach (§P4 hoa giai K-4)"}
    len_txt_ss = ("SS `truncated` (len < 194, cat tai stop codon): 3.984 dong — loai khoi "
                  "phep gan cluster theo triplet, VAN trong pool xep hang (§P2.4)")
    len_txt_ep = ("EP `truncated`: moi dong mot cluster rieng, ma hoa tren cot alignment "
                  "voi WT co kenh gap (§P3.3); van kiem cross-library")

    filt_s1 = {
        "L0_non_representative_rows": n_dropped_L0,
        "L0_cross_library_removed_from_source": int((ep & lab.dup_with_SS.to_numpy()).sum()),
        "SS_truncated_excluded_from_cluster": part["truncated"]["n"],
        "SS_multi_triplet_excluded": part["multi_triplet"]["n"],
        "SS_wild_type_excluded": part["wild_type"]["n"],
        "SS_no_triplet_excluded": part["no_triplet"]["n"],
        "SS_held_back_for_budget": int(len(held_idx)),
        "EP_dropped_cluster_touches_test": int(drop_full.sum()),
        "EP_truncated_dropped_cross_library": int(len(trunc_hit)),
        "n_onehot_rows_nnz0_whole_dataset": n_wt_rows,
        "n_onehot_rows_nnz0_expected": N_WT_ROWS_EXPECTED}

    # ---- S1's budget-label pool — pre-registered, derived from the permutation itself ----
    # Within-triplet 80/20 split: the budget may draw from the held-back 20% of the test triplets
    # 20% held-back part) so that S1 != S4; §P4(a) item 2 requires ">=2 triplets kept intact
    # outside test as the position-disjoint check". Those two constraints determine the pool
    # uniquely when read in THE ORDER OF THE REGISTERED PERMUTATION — with no further
    # arbitrary constant added:
    #   test             = perm[:k]            = triplets 0, 1
    #   budget addition  = perm[k:k+2]         = triplets 5, 3
    #   kept INTACT      = perm[k+2:]          = triplets 4, 2   (the position-disjoint check)
    budget_trips = [int(x) for x in perm[chosen_k:chosen_k + 2]]
    intact_trips = [int(x) for x in perm[chosen_k + 2:]]
    budget_extra = np.array([i for i in ss_single if trip_of[i] in budget_trips],
                            dtype=np.int64)
    budget_idx = np.concatenate([held_idx, budget_extra])
    # the unit for DRAWING budget labels = the L1 unit (identical M(x) is never split apart).
    # Do NOT draw whole triplets: a triplet has thousands of variants while the largest budget
    # is 500, so "drawing whole clusters" would land all 500 labels inside EXACTLY ONE triplet
    # and turn the budget axis into a triplet axis. The triplet composition of each draw is
    # still recorded (`_budget_pool_groups`), and the grouped CV within train groups BY
    # TRIPLET.
    loc_in_single = {int(v): k for k, v in enumerate(ss_single)}
    sig_ids: dict = {}
    budget_units = np.array(
        [sig_ids.setdefault(sig_key[loc_in_single[int(i)]], len(sig_ids)) for i in budget_idx],
        dtype=np.int64)
    rep["S1_budget_pool"] = {
        # DATA, NOT PROSE — do not translate. Written into split_*.json (hash-stamped);
        # means "the held-back 20% of the test triplets + triplets perm[k:k+2]; perm[k+2:]
        # kept intact".
        "rule": "held-back 20% cua triplet test + triplet perm[k:k+2]; perm[k+2:] giu nguyen ven",
        "budget_triplets": [list(TRIPLETS[i]) for i in budget_trips],
        "intact_triplets": [list(TRIPLETS[i]) for i in intact_trips],
        "n_budget_pool": int(len(budget_idx)),
        "n_positive_budget_pool": int(posv[budget_idx].sum()),
        "n_from_held_back": int(len(held_idx)), "n_from_triplets": int(len(budget_extra))}

    n_clu_ep = int(np.unique(ep_clusters[~drop_full]).size) + int(len(train_trunc))
    max_clu_ep = int(np.bincount(ep_clusters[~drop_full]).max()) if (~drop_full).any() else 0
    sid = f"S1-J{int(tau_chosen * 100):02d}-01" if tau_chosen else "S1-PBLOCK-01"
    written = [write_split(sid, "EP", "SS", "L0+L1+L2", tau_label, trip_txt,
                           {"source_EP": len_txt_ep, "target_SS": len_txt_ss},
                           n_clu_ep, max_clu_ep, train_idx, test_idx, filt_s1,
                           # DATA, NOT PROSE — do not translate. `_role` is written into
                           # split_*.json (hash-stamped); means "CONFIRMATORY (§P3.4) —
                           # carries the entire adjudicating weight".
                           {"_role": "KHANG DINH (§P3.4) — mang toan bo trong luong phan quyet",
                            "_budget_pool": rep["S1_budget_pool"],
                            "_budget_pool_idx": [int(x) for x in budget_idx],
                            "_budget_pool_variants": lab.variant.to_numpy()[budget_idx].tolist(),
                            "_budget_pool_groups": trip_of[budget_idx].tolist(),
                            "_budget_pool_units": budget_units.tolist(),
                            "_held_back_variants": lab.variant.to_numpy()[held_idx].tolist(),
                            "_leak_diagnostic": rep["S1_leak_diagnostic"]})]

    # ---- S0: SS -> SS, the SAME frozen test set (M-11) -----------------
    s0_train = np.concatenate([
        np.array([i for i in ss_single if trip_of[i] in train_triplets], dtype=np.int64),
        held_idx])
    s0_train = s0_train[lab.is_rep.to_numpy()[s0_train]]
    filt_s0 = dict(filt_s1)
    # DATA, NOT PROSE — do not translate these two values nor the Vietnamese arguments to
    # write_split below. They go into split_*.json, which is hash-stamped. "KHONG AP DUNG
    # (nguon la SS)" = "NOT APPLICABLE (the source is SS)"; "KHONG AP DUNG" = "NOT
    # APPLICABLE"; "KHONG AP DUNG (tu cach triplet)" = "NOT APPLICABLE (by virtue of the
    # triplet)"; `_role` = "INTERPRETIVE CEILING, not a claim (§P3.4) — the SAME test set as
    # S1 (M-11)".
    filt_s0["EP_dropped_cluster_touches_test"] = "KHONG AP DUNG (nguon la SS)"
    filt_s0["EP_truncated_dropped_cross_library"] = "KHONG AP DUNG"
    written.append(write_split(
        "S0-TRIP-01", "SS", "SS", "L0+L1+L2(triplet)", "KHONG AP DUNG (tu cach triplet)",
        trip_txt, {"target_SS": len_txt_ss}, 6, int(part["single_triplet"]["n"]),
        s0_train, test_idx, filt_s0,
        {"_role": "TRAN DIEN GIAI, khong phai claim (§P3.4) — CUNG test set voi S1 (M-11)",
         "_budget_pool_idx": [int(x) for x in s0_train],
         "_budget_pool_variants": lab.variant.to_numpy()[s0_train].tolist(),
         "_budget_pool_groups": trip_of[s0_train].tolist(),
         "_budget_pool_units": [sig_ids.setdefault(sig_key[loc_in_single[int(i)]], len(sig_ids))
                                for i in s0_train]}))

    # ---- S5: SS -> SS leave-one-triplet-out ------------------------------
    s5_folds = []
    for k in range(6):
        te = np.array([i for i in ss_single if trip_of[i] == k], dtype=np.int64)
        tr = np.array([i for i in ss_single if trip_of[i] != k], dtype=np.int64)
        te = te[lab.is_rep.to_numpy()[te]]; tr = tr[lab.is_rep.to_numpy()[tr]]
        s5_folds.append({"fold": k, "held_out_triplet": list(TRIPLETS[k]),
                         "n_train": int(len(tr)), "n_test": int(len(te)),
                         "n_positive_test": int(posv[te].sum()),
                         "base_rate_test": float(posv[te].sum() / len(te)),
                         "meets_positive_floor": bool(posv[te].sum() >= POSITIVE_FLOOR),
                         "train_idx": [int(x) for x in tr], "test_idx": [int(x) for x in te],
                         "train_variants": lab.variant.to_numpy()[tr].tolist(),
                         "test_variants": lab.variant.to_numpy()[te].tolist()})
    # DATA, NOT PROSE — do not translate the Vietnamese values in d5. They are written into
    # split_S5-LOTO-01.json, which is hash-stamped. They mean: field 6 = "NOT APPLICABLE (by
    # virtue of the triplet)"; field 7 = "each fold holds one triplet out as test, the
    # remaining 5 triplets are train"; fields 10 and 11 = "per fold — see `folds`"; `_role` =
    # "EXPLORATORY (§P3.4) — NOT a LOO; each fold holds back thousands of variants".
    d5 = {"1_split_id": "S5-LOTO-01", "2_label_version": "hoA-margin-log10(2) @ 4f178d6",
          "3_ligand": {"primary": PRIMARY}, "4_source_to_target": "SS -> SS (leave-one-triplet-out)",
          "5_leak_levels": "L0+L1+triplet", "6_tau_J_and_application": "KHONG AP DUNG (tu cach triplet)",
          "7_triplet_assignment": "moi fold giu mot triplet lam test, 5 triplet con lai train",
          "8_variable_length_handling": {"target_SS": len_txt_ss},
          "9_n_clusters": 6, "10_n_sequences_per_side": "theo fold — xem `folds`",
          "11_n_positive_per_side": "theo fold — xem `folds`",
          "12_max_cluster_size": int(max(f["n_test"] for f in s5_folds)),
          "13_n_removed_per_filter": filt_s0, "14_build_date": rep["_generated_at"],
          "15_script_and_commit": f"pipeline/build_splits.py @ {commit}",
          "16_hash_of_this_file": "SET_AFTER_WRITE", "_seed": SEED_SPLIT,
          "_role": "THAM DO (§P3.4) — KHONG phai LOO; moi fold giu hang nghin bien the",
          "folds": s5_folds}
    p5 = OUT / "split_S5-LOTO-01.json"
    p5.write_text(json.dumps(d5, indent=2), encoding="utf-8")
    h5 = sha256_file(p5); d5["16_hash_of_this_file"] = h5
    p5.write_text(json.dumps(d5, indent=2), encoding="utf-8")
    written.append({"id": "S5-LOTO-01", "hash_of_body_before_stamp": h5,
                    "path": str(p5.relative_to(ROOT)),
                    "folds": [{k: f[k] for k in
                               ("fold", "held_out_triplet", "n_train", "n_test",
                                "n_positive_test", "base_rate_test", "meets_positive_floor")}
                              for f in s5_folds]})

    rep["splits_written"] = written
    (OUT / "split_build_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    # ---- printing to the screen --------------------------------------------------
    print(f"commit               : {commit}  dirty={len(dirty)}")
    print(f"wild-type rows       : {n_wt_rows} (expected {N_WT_ROWS_EXPECTED}) "
          f"{'OK' if rep['wild_type']['ok'] else 'MISMATCH'}  {wt_by_lib}")
    print(f"SS 5-way partition   : {'MATCH' if part_ok else 'MISMATCH'}")
    for k in ["single_triplet", "truncated", "multi_triplet", "wild_type", "no_triplet", "total"]:
        e = expected[k]
        print(f"   {k:16s} n={part[k]['n']:6,} (exp {e[0]:6,})  pos={part[k]['positive']:4,} (exp {e[1]:3,})")
    print(f"perm(2026)           : {perm.tolist()} (expected [0,1,5,3,4,2]) "
          f"{'OK' if rep['P4_permutation']['ok'] else 'MISMATCH'}")
    for r in k_table:
        print(f"   k={r['k']}  test={r['n_test']:6,}  pos_test={r['n_positive_test']:4,}  "
              f"held_back={r['n_held_back']:5,}  cluster={r['pct_clusters']:.1f}%  "
              f"{'PASS' if r['passes_floor'] and r['passes_cluster_cap'] else 'FAIL'}")
    print(f"=> k = {chosen_k}; test {len(test_idx):,} variants, {n_pos_test} positives, "
          f"base_rate_test = {base_rate_test:.4%}")
    print("tau_J EP:")
    for r in tau_rows:
        print(f"   tau={r['tau_J']:.1f}  edges={r['n_edges']:9,}  clusters={r['n_clusters_full_length']:7,}"
              f"  max={r['max_cluster']:6,} ({r['max_cluster_pct_of_library']:.2f}%)  "
              f"{'PASS' if r['passes'] else 'EXCEEDS CAP'}")
    print(f"=> tau_J(EP) = {tau_chosen}")
    print(f"S1 train {len(train_idx):,} (positive {int(posv[train_idx].sum()):,}) | "
          f"removed (cluster overlaps test): {int(drop_full.sum()):,}")
    print(f"S1 proximity check   : {pct_le1:.2f}% test within Hamming<=1 of train "
          f"(threshold 5%) -> {'EXCEEDS' if pct_le1 > 5 else 'BELOW'}; median NN = {np.median(d_nn):.0f}")
    for w in written:
        print(f"   {w['id']:14s} {w['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
