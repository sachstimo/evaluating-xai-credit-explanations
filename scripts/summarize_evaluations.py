#!/usr/bin/env python3
"""Per-LLM summary of one or more evaluations.json files, side by side.

Reads the files process_batch_evaluation_results.py writes and prints one
markdown table per metric, with a column per run. Standard library only.

    python3 scripts/summarize_evaluations.py \
        --run thesis=output/evaluations/evaluations.json \
        --run new=output/judge_batch/full/evaluations_3600_gemini-3.8-flash_low.json \
        --out summary.md
"""
import argparse
import json
from statistics import mean

ALIASES = {"mistral-7b": "mistral-instruct"}


def _score(res, *path):
    for key in path:
        if not isinstance(res, dict):
            return None
        res = res.get(key)
    return res if isinstance(res, (int, float)) and not isinstance(res, bool) else None


METRICS = [
    ("CEMAT overall", lambda r: _score(r, "cemat", "overall_score")),
    ("CEMAT understandability", lambda r: _score(r, "cemat", "understandability_score")),
    ("CEMAT actionability", lambda r: _score(r, "cemat", "actionability_score")),
    ("Principal reason identified", lambda r: _score(r, "regulatory_compliance", "principal_reason_identification", "score")),
    ("Individual-specific content", lambda r: _score(r, "regulatory_compliance", "individual_specific_content", "score")),
    ("Free of technical jargon", lambda r: _score(r, "regulatory_compliance", "technical_jargon_check", "score")),
    ("Counterfactual flips decision (declined only)", lambda r: _score(r, "counterfactual_verification", "score")),
    ("Fidelity (Spearman vs SHAP)", lambda r: _score(r, "fidelity", "score")),
    ("Flesch reading ease", lambda r: _score(r, "flesch_kincaid", "flesch_reading_ease")),
    ("Flesch-Kincaid grade", lambda r: _score(r, "flesch_kincaid", "flesch_kincaid_grade")),
    ("Share mentioning an immutable feature", lambda r: None if _score(r, "immutable_features_check", "count") is None else float(r["immutable_features_check"]["count"] > 0)),
    ("Share using a technical feature name", lambda r: None if _score(r, "technical_features_check", "count") is None else float(r["technical_features_check"]["count"] > 0)),
]


def load(path):
    data = json.load(open(path))
    by_llm = {}
    for exp in data["explanations"]:
        llm = ALIASES.get(exp.get("llm_name"), exp.get("llm_name"))
        by_llm.setdefault(llm, []).append(exp.get("evaluation_results") or {})
    sem = data.get("evaluation_summary", {}).get("semscore_analysis", {}).get("by_llm", {})
    sem = {ALIASES.get(k, k): v for k, v in sem.items()}
    return by_llm, sem


def fmt(values):
    vals = [v for v in values if v is not None]
    return f"{mean(vals):.3f} (n={len(vals)})" if vals else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, help="name=path to an evaluations JSON")
    ap.add_argument("--out", help="also write the markdown here")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs.append((name, *load(path)))
    llms = sorted({llm for _, by_llm, _ in runs for llm in by_llm})

    lines = []
    header = "| LLM | " + " | ".join(name for name, _, _ in runs) + " |"
    sep = "|---|" + "---|" * len(runs)
    for title, fn in METRICS:
        lines += [f"### {title}", "", header, sep]
        for llm in llms + ["all"]:
            cells = []
            for _, by_llm, _ in runs:
                rows = [r for rs in by_llm.values() for r in rs] if llm == "all" else by_llm.get(llm, [])
                cells.append(fmt([fn(r) for r in rows]))
            lines.append(f"| {llm} | " + " | ".join(cells) + " |")
        lines.append("")
    for key, title in (("same_instance_similarity", "SemScore: same-instance similarity (regenerations of one case)"),
                       ("intra_cluster_similarity", "SemScore: intra-cluster similarity"),
                       ("inter_cluster_similarity", "SemScore: inter-cluster similarity")):
        lines += [f"### {title}", "", header, sep]
        for llm in llms:
            cells = []
            for _, _, sem in runs:
                m = sem.get(llm, {}).get(key, {}).get("mean")
                cells.append("-" if m is None else f"{m:.3f}")
            lines.append(f"| {llm} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
