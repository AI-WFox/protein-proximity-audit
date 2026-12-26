#!/usr/bin/env python3
"""
pipeline/benchmark_leakage.py — R-BENCHLEAK

WHY THIS EXISTS. This paper ends on a methodological claim: a benchmark that does
not report leakage as a function of its training composition cannot tell sequence
proximity from design. That claim is currently supported by one dataset -- ours.
If it is true of the field, it is measurable on the field's own published splits,
with no new data and no modelling.

FLIP (10.1101/2021.11.09.467890) publishes its splits as files. Two of its tasks
are mutational landscapes of a single protein, which is the setting where a
Hamming distance between a training and a test sequence means something:

    gb1   four saturated positions in protein G domain B1
    aav   a 28-residue window of the AAV2 capsid protein

Their splits are defined by mutation count (one_vs_rest, two_vs_rest,
three_vs_rest), by fitness (low_vs_high) or by random sampling (sampled). None of
those criteria controls how close a test sequence lies to the nearest training
sequence, and the FLIP paper does not report it.

WHAT IS MEASURED, per split, exactly the statistic this study registered as its
own leak rule in §P11:

    pct_test_within_hamming_1   share of test sequences lying within Hamming 1 of
                                at least one training sequence
    pct_test_exact_duplicate    share that appear in training verbatim
    hamming_nn_histogram        distance to the nearest training sequence

HOW, without an all-pairs comparison. In both tasks the sequences differ only
within a short window, so each sequence is reduced to the string of its variable
positions (detected from the data, not assumed), and for each test key every
one-substitution neighbour is looked up in a hash of the training keys. The
reduction is exact for equal-length sequences; rows whose length differs from the
modal length are counted and excluded, because Hamming distance is undefined
between them, and that count is reported rather than hidden.

NO HYPOTHESIS IS BEING TESTED HERE. There is no threshold to pass and no reading
rule to fix: these are descriptive measurements of published files. The only
commitment made in advance is that every split present in the archive is reported,
including the ones that turn out to look clean -- no split is dropped after seeing
its number.

WHAT THIS CANNOT DO:
  * It says nothing about whether FLIP's conclusions are wrong. A split with high
    train-test proximity is not thereby invalid; it is a split whose proximity was
    never reported, which is the paper's point.
  * `low_vs_high` and `sampled` are not positional splits and are included for
    contrast, not as targets.
  * FLIP2 is not covered: its split files were not retrievable here.
"""
from __future__ import annotations
import io, json, subprocess, sys, time, urllib.request, zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "benchmarks"
OUT = ROOT / "results" / "runs" / "R-BENCHLEAK.json"
RAW = "https://raw.githubusercontent.com/J-SNACKKB/FLIP/main/splits/{}/splits.zip"
TASKS = ["gb1", "aav"]
AA = "ACDEFGHIKLMNPQRSTVWY"


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        dirty = [l[3:] for l in subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                 capture_output=True, text=True).stdout.splitlines() if l.strip()]
        return head + ("-DIRTY" if dirty else ""), dirty
    except Exception:
        return "UNKNOWN", []


def fetch(task: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{task}_splits.zip"
    if not p.exists():
        req = urllib.request.Request(RAW.format(task), headers={"User-Agent": "python-urllib"})
        p.write_bytes(urllib.request.urlopen(req, timeout=600).read())
    return p


def read_split(zf: zipfile.ZipFile, name: str):
    """Yield (sequence, set_label) from a FLIP split csv without pandas."""
    import csv
    with zf.open(name) as fh:
        rdr = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
        for row in rdr:
            yield row.get("sequence", ""), (row.get("set") or "").strip().lower()


def analyse(seqs_train, seqs_test):
    lens = Counter(len(s) for s in seqs_train + seqs_test)
    modal = lens.most_common(1)[0][0]
    tr = [s for s in seqs_train if len(s) == modal]
    te = [s for s in seqs_test if len(s) == modal]
    dropped = (len(seqs_train) - len(tr)) + (len(seqs_test) - len(te))

    # variable positions, detected from the data
    var = [i for i in range(modal)
           if len({s[i] for s in tr[:4000]} | {s[i] for s in te[:4000]}) > 1]
    key = lambda s: "".join(s[i] for i in var)
    train_keys = set(map(key, tr))

    exact = nn1 = 0
    hist = Counter()
    for s in te:
        k = key(s)
        if k in train_keys:
            exact += 1
            nn1 += 1
            hist[0] += 1
            continue
        found = False
        for j in range(len(k)):
            if found:
                break
            for a in AA:
                if a == k[j]:
                    continue
                if k[:j] + a + k[j + 1:] in train_keys:
                    found = True
                    break
        if found:
            nn1 += 1
            hist[1] += 1
        else:
            hist[2] += 1          # 2 means "2 or more", not exactly 2
    n = len(te) or 1
    return {
        "n_train": len(tr), "n_test": len(te), "n_dropped_length_mismatch": dropped,
        "n_variable_positions": len(var), "variable_positions": var[:40],
        "pct_test_exact_duplicate": round(100.0 * exact / n, 4),
        "pct_test_within_hamming_1": round(100.0 * nn1 / n, 4),
        "hamming_nn_histogram": {"0": hist[0], "1": hist[1], ">=2": hist[2]},
    }


def main() -> int:
    t0 = datetime.now(timezone.utc)
    wall = time.perf_counter()
    commit, dirty = git_state()
    results = {}
    for task in TASKS:
        zf = zipfile.ZipFile(fetch(task))
        names = [n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
        for name in sorted(names):
            split = Path(name).stem
            tr, te = [], []
            for seq, st in read_split(zf, name):
                if st == "train":
                    tr.append(seq)
                elif st == "test":
                    te.append(seq)
            if not tr or not te:
                continue
            r = analyse(tr, te)
            results[f"{task}/{split}"] = r
            print(f"  {task}/{split:16s} test {r['n_test']:7d}  "
                  f"within Hamming 1: {r['pct_test_within_hamming_1']:7.3f}%  "
                  f"exact duplicate: {r['pct_test_exact_duplicate']:6.3f}%", flush=True)

    over = [k for k, v in results.items() if v["pct_test_within_hamming_1"] > 5.0]
    res = {
        "_run_id": "R-BENCHLEAK", "_script": "pipeline/benchmark_leakage.py",
        "_commit": commit, "_dirty_files_at_start": dirty,
        "_started": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_wall_clock_seconds": round(time.perf_counter() - wall, 1),
        "_source": "FLIP splits, 10.1101/2021.11.09.467890, github.com/J-SNACKKB/FLIP",
        "_rule_applied": "this study's §P11: a test sequence leaks if it lies within Hamming 1 "
                         "of a training sequence; the registered threshold is 5% of test",
        "_label_status": "DESCRIPTIVE, post hoc. Measures published files; tests no hypothesis "
                         "and fits no model.",
        "_what_this_cannot_do": [
            "a split with high train-test proximity is not thereby invalid; it is a split "
            "whose proximity was never reported",
            "low_vs_high and sampled are not positional splits and are included for contrast",
            "FLIP2 split files were not retrievable here, so it is not covered"],
        "n_splits_measured": len(results),
        "n_splits_over_5pct": len(over),
        "splits_over_5pct": over,
        "per_split": results,
    }
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n  {len(over)} of {len(results)} published splits exceed the 5% threshold "
          "this study registered for itself")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
