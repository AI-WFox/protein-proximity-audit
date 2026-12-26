#!/usr/bin/env python3
"""
pipeline/ranking_reversal.py — Quantify near-vs-far model-ranking reversals
across FLIP (Ridge vs HistGB vs ESM-2 650M) and ProteinGym v1.3 (One-hot Ridge
vs ESM-2 650M Ridge).

Outputs:
  results/runs/R-RANK_REV.json
  results/runs/R-RANK_REV_table.csv
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def _git_short() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _clean_num(val) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _winner(scores: dict[str, float | None]) -> str | None:
    valid = {k: v for k, v in scores.items() if v is not None}
    if len(valid) < 2:
        return None
    return max(valid, key=lambda k: valid[k])


def _ranked_order(scores: dict[str, float | None]) -> list[str]:
    valid = {k: v for k, v in scores.items() if v is not None}
    return [k for k, _ in sorted(valid.items(), key=lambda kv: kv[1], reverse=True)]


def analyze_flip(flip_eval: dict, flip_plm: dict) -> dict:
    fe = flip_eval["per_split"]
    fp = flip_plm["per_split"]
    rows = []
    strat_rows = []

    for split_key, d in fe.items():
        r = d["models"]["ridge"]
        h = d["models"]["histgb"]
        e = fp[split_key]

        ov = {
            "ridge": _clean_num(r["overall"].get("spearman")),
            "histgb": _clean_num(h["overall"].get("spearman")),
            "esm2_650m": _clean_num(e["overall"].get("spearman")),
        }
        nr = {
            "ridge": _clean_num(r["near"].get("spearman")) if r.get("near") else None,
            "histgb": _clean_num(h["near"].get("spearman")) if h.get("near") else None,
            "esm2_650m": _clean_num(e["near"].get("spearman")) if e.get("near") else None,
        }
        fr = {
            "ridge": _clean_num(r["far"].get("spearman")) if r.get("far") else None,
            "histgb": _clean_num(h["far"].get("spearman")) if h.get("far") else None,
            "esm2_650m": _clean_num(e["far"].get("spearman")) if e.get("far") else None,
        }

        w_ov = _winner(ov)
        w_nr = _winner(nr)
        w_fr = _winner(fr)
        both_strat = w_nr is not None and w_fr is not None
        near_far_flip = bool(both_strat and w_nr != w_fr)
        overall_far_flip = bool(both_strat and w_ov != w_fr)
        full_3_inv = (
            _ranked_order(ov) == ["esm2_650m", "histgb", "ridge"]
            and _ranked_order(fr) == ["ridge", "histgb", "esm2_650m"]
        )

        rec = {
            "split": split_key,
            "f_H1_pct": float(d["f_H1_pct"]),
            "overall": ov,
            "near": nr,
            "far": fr,
            "winner_overall": w_ov,
            "winner_near": w_nr,
            "winner_far": w_fr,
            "order_overall": _ranked_order(ov),
            "order_far": _ranked_order(fr),
            "both_strata_comparable": both_strat,
            "near_vs_far_winner_flip": near_far_flip,
            "overall_vs_far_winner_flip": overall_far_flip,
            "full_three_model_inversion": full_3_inv,
        }
        rows.append(rec)
        if both_strat:
            strat_rows.append(rec)

    n_strat = len(strat_rows)
    n_nf = sum(1 for r in strat_rows if r["near_vs_far_winner_flip"])
    n_of = sum(1 for r in strat_rows if r["overall_vs_far_winner_flip"])
    return {
        "n_splits_total": len(rows),
        "n_splits_stratified": n_strat,
        "n_near_vs_far_winner_flip": n_nf,
        "pct_near_vs_far_winner_flip": round(100.0 * n_nf / n_strat, 1),
        "n_overall_vs_far_winner_flip": n_of,
        "pct_overall_vs_far_winner_flip": round(100.0 * n_of / n_strat, 1),
        "splits_near_vs_far_flip": [r["split"] for r in strat_rows if r["near_vs_far_winner_flip"]],
        "splits_overall_vs_far_flip": [r["split"] for r in strat_rows if r["overall_vs_far_winner_flip"]],
        "per_split": {r["split"]: r for r in rows},
    }


def analyze_pgym(pg_oh: dict, pg_esm: dict) -> dict:
    ao = pg_oh["per_assay"]
    ae = pg_esm["per_assay"]
    partitions = {}
    csv_rows = []

    for part in ("fold_rand_multiples", "depth_1_vs_multi"):
        recs = []
        for assay in ae:
            oh = ao[assay][part]
            em = ae[assay][part]
            ov = {"onehot": _clean_num(oh.get("rho_overall")), "esm2_650m": _clean_num(em.get("rho_overall"))}
            nr = {"onehot": _clean_num(oh.get("rho_near")), "esm2_650m": _clean_num(em.get("rho_near"))}
            fr = {"onehot": _clean_num(oh.get("rho_far")), "esm2_650m": _clean_num(em.get("rho_far"))}

            w_ov = _winner(ov)
            w_nr = _winner(nr)
            w_fr = _winner(fr)
            both_strat = w_nr is not None and w_fr is not None
            near_far_flip = bool(both_strat and w_nr != w_fr)
            overall_far_flip = bool(both_strat and w_ov != w_fr)
            simpson = bool(both_strat and w_nr == w_fr and w_ov != w_nr)

            rec = {
                "assay": assay,
                "partition": part,
                "f_H1_pct": float(em["f_H1_pct"]),
                "overall": ov,
                "near": nr,
                "far": fr,
                "winner_overall": w_ov,
                "winner_near": w_nr,
                "winner_far": w_fr,
                "both_strata_comparable": both_strat,
                "near_vs_far_winner_flip": near_far_flip,
                "overall_vs_far_winner_flip": overall_far_flip,
                "simpson_reversal": simpson,
            }
            recs.append(rec)
            csv_rows.append(rec)

        strat = [r for r in recs if r["both_strata_comparable"]]
        partitions[part] = {
            "n_assays_compared": len(recs),
            "n_strat_both_models": len(strat),
            "n_near_vs_far_winner_flip": sum(1 for r in strat if r["near_vs_far_winner_flip"]),
            "n_overall_vs_far_winner_flip": sum(1 for r in strat if r["overall_vs_far_winner_flip"]),
            "n_simpson_reversal": sum(1 for r in strat if r["simpson_reversal"]),
            "per_assay": {r["assay"]: r for r in recs},
        }
    return partitions, csv_rows


def main() -> int:
    flip_eval = json.loads((RUNS / "R-FLIP_EVAL.json").read_text(encoding="utf-8"))
    flip_plm = json.loads((RUNS / "R-PLM650M_FLIP.json").read_text(encoding="utf-8"))
    pg_oh = json.loads((RUNS / "R-PGYM_AUDIT.json").read_text(encoding="utf-8"))
    pg_esm = json.loads((RUNS / "R-PGYM_PLM650M.json").read_text(encoding="utf-8"))

    flip_res = analyze_flip(flip_eval, flip_plm)
    pg_res, pg_csv = analyze_pgym(pg_oh, pg_esm)

    out = {
        "_run_id": "R-RANK_REV",
        "_script": "pipeline/ranking_reversal.py",
        "_commit": _git_short(),
        "_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "flip": flip_res,
        "proteingym_10assay": pg_res,
    }
    out_json = RUNS / "R-RANK_REV.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    out_csv = RUNS / "R-RANK_REV_table.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "benchmark", "unit", "partition", "f_H1_pct",
            "winner_overall", "winner_near", "winner_far",
            "near_vs_far_flip", "overall_vs_far_flip", "simpson_reversal",
        ])
        for sp, r in flip_res["per_split"].items():
            w.writerow([
                "FLIP", sp, "published_split", f"{r['f_H1_pct']:.2f}",
                r["winner_overall"], r["winner_near"], r["winner_far"],
                r["near_vs_far_winner_flip"], r["overall_vs_far_winner_flip"],
                r["full_three_model_inversion"],
            ])
        for r in pg_csv:
            w.writerow([
                "ProteinGym_v1.3", r["assay"], r["partition"], f"{r['f_H1_pct']:.2f}",
                r["winner_overall"], r["winner_near"], r["winner_far"],
                r["near_vs_far_winner_flip"], r["overall_vs_far_winner_flip"],
                r["simpson_reversal"],
            ])

    print(
        f"FLIP ranking reversals: {flip_res['n_near_vs_far_winner_flip']}/{flip_res['n_splits_stratified']} "
        f"({flip_res['pct_near_vs_far_winner_flip']}%) near!=far | "
        f"{flip_res['n_overall_vs_far_winner_flip']}/{flip_res['n_splits_stratified']} overall!=far"
    )
    print(f"Wrote {out_json} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
