# Judge agreement: 2.5 Flash (thesis) vs 3.8 Flash low

1200 explanations scored by both (1200 in 2.5 Flash (thesis), 1200 in 3.8 Flash low).

## CEMAT overall score (earned / applicable)

- Mean: 2.5 Flash (thesis) 0.732, 3.8 Flash low 0.754; mean difference (3.8 Flash low minus 2.5 Flash (thesis)) 0.022.
- Pearson r 0.30, Spearman rho 0.27.

| LLM | n | 2.5 Flash (thesis) | 3.8 Flash low | Spearman |
|---|---|---|---|---|
| mistral-instruct | 300 | 0.759 | 0.749 | 0.35 |
| gpt-5-mini | 300 | 0.748 | 0.791 | 0.06 |
| gemma2-2b | 300 | 0.726 | 0.757 | 0.25 |
| llama3.2-3b | 300 | 0.695 | 0.719 | 0.29 |

LLM ranking by mean CEMAT: 2.5 Flash (thesis) mistral-instruct > gpt-5-mini > gemma2-2b > llama3.2-3b; 3.8 Flash low gpt-5-mini > gemma2-2b > mistral-instruct > llama3.2-3b (order differs).

## CEMAT items

Values are 1, 0 or N/A. Share of 1 among applicable answers per judge.

| Item | Agreement | Cohen's kappa | 2.5 Flash (thesis): share 1 / N/A | 3.8 Flash low: share 1 / N/A |
|---|---|---|---|---|
| item_1 | 0.98 | 0.35 | 0.98 / 0.00 | 0.98 / 0.00 |
| item_2 | 0.95 | 0.23 | 0.98 / 0.00 | 0.95 / 0.00 |
| item_3 | 0.97 | 0.05 | 0.97 / 0.00 | 1.00 / 0.00 |
| item_4 | 0.45 | 0.01 | 0.44 / 0.00 | 0.99 / 0.00 |
| item_5 | 0.91 | 0.00 | 0.91 / 0.00 | 1.00 / 0.00 |
| item_6 | 0.88 | 0.44 | 0.99 / 0.06 | 0.89 / 0.04 |
| item_7 | 0.95 | -0.01 | 1.00 / 0.03 | 0.99 / 0.00 |
| item_8 | 0.65 | 0.26 | 0.87 / 0.58 | 0.79 / 0.82 |
| item_9 | 0.79 | 0.23 | 0.07 / 0.85 | 0.05 / 0.83 |
| item_10 | 0.97 | 0.08 | 0.99 / 0.00 | 0.97 / 0.00 |
| item_11 | 0.76 | 0.22 | 0.53 / 0.81 | 0.10 / 0.84 |
| item_12 | 0.99 | 0.90 | 0.07 / 0.00 | 0.08 / 0.00 |
| item_15 | 0.93 | 0.00 | n/a / 1.00 | 0.00 / 0.93 |
| item_16 | 1.00 | n/a | n/a / 1.00 | n/a / 1.00 |
| item_17 | 1.00 | n/a | n/a / 1.00 | n/a / 1.00 |
| item_18 | 1.00 | n/a | n/a / 1.00 | n/a / 1.00 |
| item_19 | 1.00 | n/a | n/a / 1.00 | n/a / 1.00 |
| item_20 | 0.99 | 0.71 | 0.99 / 0.00 | 0.98 / 0.00 |
| item_21 | 0.99 | 0.60 | 0.99 / 0.00 | 0.99 / 0.00 |
| item_22 | 0.71 | 0.43 | 0.64 / 0.00 | 0.47 / 0.00 |
| item_23 | 0.99 | -0.00 | 0.00 / 0.01 | 0.00 / 0.00 |
| item_24 | 0.98 | 0.20 | 0.78 / 0.98 | 1.00 / 0.99 |
| item_25 | 1.00 | n/a | n/a / 1.00 | n/a / 1.00 |
| item_26 | 0.52 | 0.04 | 0.03 / 0.52 | 0.00 / 0.66 |

## Regulatory checks

| Check | Agreement | Cohen's kappa | 2.5 Flash (thesis) share 1 | 3.8 Flash low share 1 |
|---|---|---|---|---|
| principal_reason_identification | 0.97 | 0.74 | 0.93 | 0.95 |
| individual_specific_content | 0.85 | 0.16 | 0.98 | 0.84 |
| technical_jargon_check | 0.74 | 0.06 | 0.74 | 0.97 |

## Counterfactual extraction

- Changes per explanation: 2.5 Flash (thesis) 2.19, 3.8 Flash low 2.04; same number in 82% of explanations.
- Feature sets: mean Jaccard overlap 0.86; identical sets in 77% of explanations.
- Target values for features both judges extracted: 2236 of 2308 match within 1% (97%).

