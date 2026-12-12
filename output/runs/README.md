# Result runs

The files directly under `output/` are the thesis run: 100 cases × 4 LLMs × 3 runs = 1,200 explanations, scored by `gemini-2.5-flash`. They stay unchanged. Each later run has its own folder here.

`gemini-2.5-flash` is no longer available (retired on Vertex AI on 2026-10-20, shut down on the Gemini Developer API on 2026-12-01). Later runs use `gemini-3.8-flash` with thinking level low, through the Gemini Developer API Batch Mode (`scripts/judge_batch.py`), with the thesis judge prompt (`--prompt-mode thesis`).

| Folder | Explanations | Judge |
|---|---|---|
| `2026-12_icis-3600_judge-gemini-3.8-flash-low/` | 300 cases × 4 LLMs × 3 runs = 3,600, regenerated for the ICIS 2026 paper | gemini-3.8-flash, low |
| `2026-12_thesis-1200_rescored_judge-gemini-3.8-flash-low/` | the thesis 1,200, rescored to separate judge effects from data effects | gemini-3.8-flash, low |

Files in each run folder:

- `evaluations.json`: all metrics per explanation, in the same format as `output/evaluations/evaluations.json`. Made with `scripts/process_batch_evaluation_results.py --out`.
- `judge_results.raw.json`: the parsed judge responses.
- `manifest.json`: run settings, batch ids, token counts and the prompt hash.
- 3,600 run only: `explanations_export_dynamodb.json` is the DynamoDB export of the regenerated explanations. `explanations_as_judged.json` is the set sent to the judge, with 18 runaway gemma2-2b repetitions shortened (listed under `deduped_runaway_explanations` in the manifest).
- Thesis rescore only: `judge_agreement_2.5flash_vs_3.8flash-low.md` compares the two judges item by item (`scripts/compare_judges.py`).

Fidelity, readability and SemScore for the rescored thesis 1,200 match the thesis files exactly. Under the same judge, the old and new explanation sets score about the same per LLM, so the shifts in CEMAT, jargon-free, individual-specific and counterfactual flip come from the judge change.

## Metrics by LLM

Made with `scripts/summarize_evaluations.py`.

### CEMAT overall

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.726 (n=300) | 0.757 (n=300) | 0.761 (n=900) |
| gpt-5-mini | 0.748 (n=300) | 0.791 (n=300) | 0.791 (n=900) |
| llama3.2-3b | 0.695 (n=300) | 0.719 (n=300) | 0.731 (n=900) |
| mistral-instruct | 0.759 (n=300) | 0.749 (n=300) | 0.763 (n=900) |
| all | 0.732 (n=1200) | 0.754 (n=1200) | 0.761 (n=3600) |

### CEMAT understandability

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.800 (n=300) | 0.867 (n=300) | 0.847 (n=900) |
| gpt-5-mini | 0.795 (n=300) | 0.845 (n=300) | 0.841 (n=900) |
| llama3.2-3b | 0.764 (n=300) | 0.811 (n=300) | 0.831 (n=900) |
| mistral-instruct | 0.833 (n=300) | 0.846 (n=300) | 0.845 (n=900) |
| all | 0.798 (n=1200) | 0.842 (n=1200) | 0.841 (n=3600) |

### CEMAT actionability

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.576 (n=300) | 0.534 (n=300) | 0.577 (n=900) |
| gpt-5-mini | 0.653 (n=300) | 0.680 (n=300) | 0.685 (n=900) |
| llama3.2-3b | 0.559 (n=300) | 0.527 (n=300) | 0.525 (n=900) |
| mistral-instruct | 0.598 (n=300) | 0.543 (n=300) | 0.583 (n=900) |
| all | 0.596 (n=1200) | 0.571 (n=1200) | 0.592 (n=3600) |

### Principal reason identified

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 1.000 (n=300) | 1.000 (n=300) | 0.998 (n=900) |
| gpt-5-mini | 0.973 (n=300) | 0.980 (n=300) | 0.986 (n=900) |
| llama3.2-3b | 0.800 (n=300) | 0.857 (n=300) | 0.820 (n=900) |
| mistral-instruct | 0.950 (n=300) | 0.953 (n=300) | 0.984 (n=900) |
| all | 0.931 (n=1200) | 0.948 (n=1200) | 0.947 (n=3600) |

### Individual-specific content

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.957 (n=300) | 0.737 (n=300) | 0.742 (n=900) |
| gpt-5-mini | 1.000 (n=300) | 0.843 (n=300) | 0.842 (n=900) |
| llama3.2-3b | 0.973 (n=300) | 0.917 (n=300) | 0.866 (n=900) |
| mistral-instruct | 0.990 (n=300) | 0.847 (n=300) | 0.772 (n=900) |
| all | 0.980 (n=1200) | 0.836 (n=1200) | 0.806 (n=3600) |

### Free of technical jargon

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.833 (n=300) | 1.000 (n=300) | 0.999 (n=900) |
| gpt-5-mini | 0.700 (n=300) | 0.927 (n=300) | 0.918 (n=900) |
| llama3.2-3b | 0.577 (n=300) | 0.973 (n=300) | 0.971 (n=900) |
| mistral-instruct | 0.847 (n=300) | 0.990 (n=300) | 0.986 (n=900) |
| all | 0.739 (n=1200) | 0.973 (n=1200) | 0.968 (n=3600) |

### Counterfactual flips decision (declined only)

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.426 (n=195) | 0.313 (n=195) | 0.411 (n=609) |
| gpt-5-mini | 0.892 (n=195) | 0.890 (n=195) | 0.835 (n=609) |
| llama3.2-3b | 0.759 (n=195) | 0.698 (n=195) | 0.613 (n=609) |
| mistral-instruct | 0.569 (n=195) | 0.446 (n=195) | 0.539 (n=609) |
| all | 0.662 (n=780) | 0.587 (n=780) | 0.599 (n=2436) |

### Fidelity (Spearman vs SHAP)

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.548 (n=300) | 0.548 (n=300) | 0.649 (n=900) |
| gpt-5-mini | 1.000 (n=300) | 1.000 (n=300) | 1.000 (n=900) |
| llama3.2-3b | 0.882 (n=300) | 0.882 (n=300) | 0.916 (n=900) |
| mistral-instruct | 0.772 (n=300) | 0.772 (n=300) | 0.781 (n=900) |
| all | 0.800 (n=1200) | 0.800 (n=1200) | 0.837 (n=3600) |

### Flesch reading ease

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 49.346 (n=300) | 49.346 (n=300) | 52.507 (n=900) |
| gpt-5-mini | 47.395 (n=300) | 47.395 (n=300) | 48.318 (n=900) |
| llama3.2-3b | 44.067 (n=300) | 44.067 (n=300) | 45.702 (n=900) |
| mistral-instruct | 53.876 (n=300) | 53.876 (n=300) | 57.709 (n=900) |
| all | 48.671 (n=1200) | 48.671 (n=1200) | 51.059 (n=3600) |

### Flesch-Kincaid grade

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 10.240 (n=300) | 10.240 (n=300) | 9.767 (n=900) |
| gpt-5-mini | 11.023 (n=300) | 11.023 (n=300) | 10.876 (n=900) |
| llama3.2-3b | 11.005 (n=300) | 11.005 (n=300) | 10.873 (n=900) |
| mistral-instruct | 9.751 (n=300) | 9.751 (n=300) | 8.972 (n=900) |
| all | 10.505 (n=1200) | 10.505 (n=1200) | 10.122 (n=3600) |

### Share mentioning an immutable feature

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.117 (n=300) | 0.117 (n=300) | 0.259 (n=900) |
| gpt-5-mini | 0.790 (n=300) | 0.790 (n=300) | 0.784 (n=900) |
| llama3.2-3b | 0.030 (n=300) | 0.030 (n=300) | 0.040 (n=900) |
| mistral-instruct | 0.170 (n=300) | 0.170 (n=300) | 0.188 (n=900) |
| all | 0.277 (n=1200) | 0.277 (n=1200) | 0.318 (n=3600) |

### Share using a technical feature name

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.000 (n=300) | 0.000 (n=300) | 0.000 (n=900) |
| gpt-5-mini | 0.000 (n=300) | 0.000 (n=300) | 0.000 (n=900) |
| llama3.2-3b | 0.000 (n=300) | 0.000 (n=300) | 0.001 (n=900) |
| mistral-instruct | 0.000 (n=300) | 0.000 (n=300) | 0.000 (n=900) |
| all | 0.000 (n=1200) | 0.000 (n=1200) | 0.000 (n=3600) |

### SemScore: same-instance similarity (regenerations of one case)

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.834 | 0.834 | 0.845 |
| gpt-5-mini | 0.914 | 0.914 | 0.909 |
| llama3.2-3b | 0.870 | 0.870 | 0.876 |
| mistral-instruct | 0.899 | 0.899 | 0.908 |

### SemScore: intra-cluster similarity

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.734 | 0.734 | 0.772 |
| gpt-5-mini | 0.857 | 0.857 | 0.852 |
| llama3.2-3b | 0.796 | 0.796 | 0.791 |
| mistral-instruct | 0.829 | 0.829 | 0.836 |

### SemScore: inter-cluster similarity

| LLM | thesis 1,200 / 2.5 Flash | thesis 1,200 / 3.8 Flash | new 3,600 / 3.8 Flash |
|---|---|---|---|
| gemma2-2b | 0.726 | 0.726 | 0.762 |
| gpt-5-mini | 0.857 | 0.857 | 0.854 |
| llama3.2-3b | 0.796 | 0.796 | 0.789 |
| mistral-instruct | 0.824 | 0.824 | 0.836 |

