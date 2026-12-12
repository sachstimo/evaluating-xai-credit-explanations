#!/usr/bin/env python3
"""
Compare two judgeLLM runs on the same explanations, item by item.

Both inputs are raw-results files in the thesis format ({"results": [{"evaluation_result",
"metadata": {"explanation_id", "llm_name", ...}}]}). Results are paired on explanation_id.
Writes a Markdown report. Standard library only.

  python scripts/compare_judges.py --a <thesis.raw.json> --a-name "2.5 Flash" \
      --b <rescore.raw.json> --b-name "3.8 Flash low" --out report.md
"""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

LLM_ALIASES = {"mistral-7b": "mistral-instruct"}


def load(path):
    data = json.loads(Path(path).read_text())
    out = {}
    for r in data["results"]:
        md = r["metadata"]
        out[md["explanation_id"]] = (LLM_ALIASES.get(md.get("llm_name"), md.get("llm_name")), r["evaluation_result"])
    return out


def norm_item(v):
    if isinstance(v, str):
        return "N/A" if v.strip().lower() in ("n/a", "na") else v.strip()
    if v is None:
        return "N/A"
    return int(v)


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(x, y):
    if len(x) < 3:
        return float("nan")
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return float("nan") if sx == 0 or sy == 0 else sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x, y):
    return pearson(rank(x), rank(y))


def cemat_score(e):
    # Same formula as BatchResultsProcessor._format_cemat_result: earned / applicable.
    vals = [norm_item(v) for g in e["cemat_evaluation"].values() for v in g.values()]
    applicable = [v for v in vals if v != "N/A"]
    return sum(1 for v in applicable if v == 1) / max(1, len(applicable))


def cf_map(e):
    out = {}
    for c in e["counterfactual_extraction"]["changes"]:
        out[c["feature_name"]] = c.get("target_value")
    return out


def fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--a-name", default="A")
    p.add_argument("--b-name", default="B")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    A, B = load(args.a), load(args.b)
    keys = sorted(set(A) & set(B))
    an, bn = args.a_name, args.b_name
    lines = [f"# Judge agreement: {an} vs {bn}", "",
             f"{len(keys)} explanations scored by both ({len(A)} in {an}, {len(B)} in {bn}).", ""]

    # CEMAT overall score
    sa = [cemat_score(A[k][1]) for k in keys]
    sb = [cemat_score(B[k][1]) for k in keys]
    lines += ["## CEMAT overall score (earned / applicable)", "",
              f"- Mean: {an} {fmt(statistics.mean(sa), 3)}, {bn} {fmt(statistics.mean(sb), 3)}; "
              f"mean difference ({bn} minus {an}) {fmt(statistics.mean(b - a for a, b in zip(sa, sb)), 3)}.",
              f"- Pearson r {fmt(pearson(sa, sb))}, Spearman rho {fmt(spearman(sa, sb))}.", ""]

    by_llm = defaultdict(lambda: ([], []))
    for k, a, b in zip(keys, sa, sb):
        by_llm[A[k][0]][0].append(a)
        by_llm[A[k][0]][1].append(b)
    lines += [f"| LLM | n | {an} | {bn} | Spearman |", "|---|---|---|---|---|"]
    for llm in sorted(by_llm, key=lambda l: -statistics.mean(by_llm[l][0])):
        xa, xb = by_llm[llm]
        lines.append(f"| {llm} | {len(xa)} | {fmt(statistics.mean(xa), 3)} | {fmt(statistics.mean(xb), 3)} | {fmt(spearman(xa, xb))} |")
    rank_a = sorted(by_llm, key=lambda l: -statistics.mean(by_llm[l][0]))
    rank_b = sorted(by_llm, key=lambda l: -statistics.mean(by_llm[l][1]))
    lines += ["", f"LLM ranking by mean CEMAT: {an} {' > '.join(rank_a)}; {bn} {' > '.join(rank_b)}"
              f" ({'same order' if rank_a == rank_b else 'order differs'}).", ""]

    # CEMAT items
    lines += ["## CEMAT items", "", f"Values are 1, 0 or N/A. Share of 1 among applicable answers per judge.", "",
              f"| Item | Agreement | Cohen's kappa | {an}: share 1 / N/A | {bn}: share 1 / N/A |", "|---|---|---|---|---|"]
    item_keys = sorted({i for k in keys for g in A[k][1]["cemat_evaluation"].values() for i in g},
                       key=lambda s: int(s.split("_")[1]))
    for item in item_keys:
        pairs = []
        for k in keys:
            ga = {**A[k][1]["cemat_evaluation"]["understandability_items"], **A[k][1]["cemat_evaluation"]["actionability_items"]}
            gb = {**B[k][1]["cemat_evaluation"]["understandability_items"], **B[k][1]["cemat_evaluation"]["actionability_items"]}
            if item in ga and item in gb:
                pairs.append((norm_item(ga[item]), norm_item(gb[item])))
        if not pairs:
            continue

        def share(side):
            vals = [p[side] for p in pairs]
            app = [v for v in vals if v != "N/A"]
            return f"{fmt(sum(v == 1 for v in app) / len(app)) if app else 'n/a'} / {fmt(sum(v == 'N/A' for v in vals) / len(vals))}"
        agree = sum(a == b for a, b in pairs) / len(pairs)
        lines.append(f"| {item} | {fmt(agree)} | {fmt(kappa(pairs))} | {share(0)} | {share(1)} |")
    lines.append("")

    # Regulatory checks
    lines += ["## Regulatory checks", "", f"| Check | Agreement | Cohen's kappa | {an} share 1 | {bn} share 1 |", "|---|---|---|---|---|"]
    for chk in ("principal_reason_identification", "individual_specific_content", "technical_jargon_check"):
        pairs = [(A[k][1]["regulatory_compliance"][chk]["score"], B[k][1]["regulatory_compliance"][chk]["score"]) for k in keys]
        lines.append(f"| {chk} | {fmt(sum(a == b for a, b in pairs) / len(pairs))} | {fmt(kappa(pairs))} | "
                     f"{fmt(statistics.mean(a for a, _ in pairs))} | {fmt(statistics.mean(b for _, b in pairs))} |")
    lines.append("")

    # Counterfactual extraction
    jacc, same_count, val_match, shared = [], 0, 0, 0
    na, nb = [], []
    for k in keys:
        ma, mb = cf_map(A[k][1]), cf_map(B[k][1])
        na.append(len(ma)); nb.append(len(mb))
        same_count += len(ma) == len(mb)
        u = set(ma) | set(mb)
        jacc.append(len(set(ma) & set(mb)) / len(u) if u else 1.0)
        for f in set(ma) & set(mb):
            va, vb = ma[f], mb[f]
            if va is None or vb is None:
                continue
            shared += 1
            if abs(va - vb) <= max(1e-9, 0.01 * max(abs(va), abs(vb))):
                val_match += 1
    lines += ["## Counterfactual extraction", "",
              f"- Changes per explanation: {an} {fmt(statistics.mean(na))}, {bn} {fmt(statistics.mean(nb))}; "
              f"same number in {fmt(100 * same_count / len(keys), 0)}% of explanations.",
              f"- Feature sets: mean Jaccard overlap {fmt(statistics.mean(jacc))}; identical sets in "
              f"{fmt(100 * sum(j == 1.0 for j in jacc) / len(jacc), 0)}% of explanations.",
              f"- Target values for features both judges extracted: {val_match} of {shared} match within 1% "
              f"({fmt(100 * val_match / shared if shared else float('nan'), 0)}%).", ""]

    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
