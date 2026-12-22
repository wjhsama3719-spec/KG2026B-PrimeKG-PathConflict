# KG2026B — PrimeKG path-conflict audit: a near-ceiling lightweight baseline and an honest negative LLM result

This repository contains the frozen **primekg_conflicts_v4** benchmark, all experiment code, predictions, robustness checks, editable scheme diagrams and analysis output for the KG2026B course project.

## TL;DR (important, and deliberately honest)

- The frozen main benchmark has **1,500 pairs** (575 consistent / 575 conflict / 350 ambiguous), grouped and split train 900 / calib 300 / test 300. A separate 1-1 sensitivity set (200 pairs) is **not** mixed into main results.
- A **0.16M-parameter two-layer MLP** on frozen `bge-small-en-v1.5` path embeddings gets test **AUROC .9986, F1 .9782, accuracy .9783** on the 230 binary test pairs. Its accepted confidence subset is 65.2% of test at **100% accuracy**.
- The `Qwen2.5-7B-Instruct` 4-bit NF4 Stage 2 is **not** an improvement: full-test binary accuracy **.7913**, F1 **.7983**; two-stage LLM override has accuracy **.9217**, F1 **.9256**, which is **significantly worse than Stage 1 alone** (McNemar exact p = .0044).
- **Entropy-TOPSIS abstention failed** its intended ambiguous-rejection role: at δ=.05 it flags 5 conflict rows and 0 ambiguous rows. Equal weights flag 3/70 ambiguous. The only effective rejection rule found here is Stage 1 confidence gating: review all c<τ rows → ambiguous-review recall 64/70 = 91.43%, binary coverage 150/230 = 65.22% at 100% accepted accuracy.
- These are negative/audit results. They should be reported as such; do not claim that the LLM stage improves this near-ceiling benchmark.

## Main scheme

![KG2026B main scheme](figures/fig_scheme_main.svg)

Editable sources: [`figures/fig_scheme_main.svg`](figures/fig_scheme_main.svg) and [`figures/fig_scheme_aux.svg`](figures/fig_scheme_aux.svg). They are hand-authored text/rect/path vector SVGs (not generated bitmap art).

## Test results (n = 230 binary pairs)

| method | AUROC [95% group bootstrap CI] | accuracy | F1 |
|---|---:|---:|---:|
| No-conflict baseline | — | .5000 | .0000 |
| Pairwise terminal-edge MLP | .9943 [.9864, .9993] | .9609 | .9610 |
| Path text-only MLP | .9986 [.9963, .9999] | .9826 | .9825 |
| **Stage 1 full MLP** | **.9986 [.9962, .9999]** | **.9783** | **.9782** |
| Qwen2.5-7B-Instruct, 4-bit full LLM | — (Boolean only) | .7913 | .7983 |
| Two-stage LLM override | — | .9217 | .9256 |
| Two-stage + Entropy-TOPSIS (δ=.05) | — | .9000 | .9030 |

Ablation A2: full − text-only ΔAUROC = **0.0000** (95% CI [−.00045, .00045], DeLong p=1.0), and text-only has slightly higher F1. Full − pairwise ΔAUROC = .00431 (95% CI [−.00015, .01149], DeLong p=.144). The hand-crafted hop/degree/Jaccard/sign features add no statistically measurable value. A simple sign-only audit already reaches 65.22% on main binary (100% on sensitivity_1_1) — report this shortcut caveat prominently.

McNemar exact (two-sided): Stage1 vs full LLM p=6.98e−11; Stage1 vs two-stage p=.00443; full LLM vs two-stage p=1.86e−9.

## Stage 1

- Encoder: `BAAI/bge-small-en-v1.5`, 384-d, L2 normalised; 33.36M params; 4,459 unique texts encoded in 1.705 s; peak 0.216 GiB.
- Features: `[eA, eB, |eA−eB|, Δhop, log-degree difference, Jaccard(nodes), sign(A)·sign(B)]`. The sign is read from visible relation names; **`audit_meta` is never a model input**.
- MLP: 1156→128→64→1, dropout .15, 156,417 params; ~0.09 ms/pair MLP-only CPU batch1 (GPU batch forward ~0.00063 ms/pair). BGE encoding is one-time cached cost.
- Frozen train→calib→test. Calib 5-fold CV selected raw (uncalibrated) smooth probabilities: Brier raw .01357 vs temperature .01400, Platt .01766, isotonic .01793. Threshold selected on calib for 70% coverage: **τ=.9972040057182312**; test binary coverage .6522 at accepted accuracy 1.000.
- Output: `work/stage1_preds.jsonl` has `p_conflict`, `c=max(p,1−p)`, `tau`, accept/route flags for all 1,500 main rows.

## Stage 2

- `Qwen/Qwen2.5-7B-Instruct`: ModelScope weights (SHA-256 verified), 7,615,616,512 logical parameters, bitsandbytes **4-bit NF4**, double quant, bfloat16 compute; peak allocated **5.46 GiB**, load 14.88 s; batch 1, greedy, `max_new_tokens=192`, `do_sample=False`.
- Randomised path A/B presentation per pair; strict JSON `{conflict, preferred, reason}`; 300/300 valid JSON. Final full-run cost: 300 calls, 461.644 s generation, 192,215 input + 8,540 output tokens; mean 1.539 s/call.
- Two-stage route: 156/300 accepted by Stage 1 (150 binary + 6 ambiguous), 144/300 routed (80 binary + 64 ambiguous). **−52.0% LLM calls, −52.0% input tokens, −53.9% output tokens, −53.4% generation time**, but accuracy falls to .9217 vs .9783 Stage1-only.
- Prompt selection used a 60-row pilot before the full 300-row run; this is a disclosed limitation. Raw v4-prompt and final v5 few-shot outputs are retained (`stage2_full_llm_v4prompt.jsonl`, `stage2_full_llm.jsonl`).

### Why TOPSIS did not become the headline gate

Five benefit criteria were used: source_weight, relation specificity (indication/contraindication 1.0, off-label .60, protein .50, drug_drug .35), hop efficiency 1/hops, degree efficiency 1/(1+log1p(mean intermediate degree)), LLM preference (1 chosen/.5 uncertain/0 other). Entropy weights on 300×2 alternatives: `[.00006, .09996, .12943, .58019, .19036]`; equal weights .2 each. Entropy and equal-weight TOPSIS choose the **same preferred path for all 300 pairs**; among 47 non-uncertain LLM preferences, agreement is 93.62%. At δ=.05 entropy abstains on 5 conflict / 0 ambiguous; equal weights on 5 conflict / 0 consistent / 3 ambiguous. LLM `uncertain` alone is 253/300 (115/115 consistent!) and unusable. `stage2_eval.json` and `two_stage_preds.jsonl` keep both the strict rule and the Stage1-routed review fallback.

## Entity-disjoint robustness (extra)

Five-fold drug-disjoint / disease-disjoint retraining of Stage 1 full gave mean AUROC .9948±.0037 / .9944±.0041 and mean F1 .9760 / .9755. Pairwise terminal-edge remains about .994. The shortcut caveat still applies. See `work/entity_disjoint_cv.json`.

## Data: frozen v4 at a glance

| item | value |
|---|---:|
| main pairs | 1500 (consistent 575, conflict 575, ambiguous 350) |
| main split | train 900 / calib 300 / test 300 |
| binary files | train 690 / calib 230 / test 230 |
| sensitivity_1_1 (separate) | 200 (100 consistent, 100 conflict) |
| main conflict types | semantic target mismatch 1-2: 330; injected 1-3: 163; semantic 2-2: 70; natural protein vs contra: 12 |
| unique group_key | 1700 across union; disjoint split overlaps all 0 |
| natural conflicts | 87 total preserved (12 main + 75 sensitivity) |
| audit | 40 rows, all 12 conflict types covered, 40/40 operational pass |
| duplicate consistent | 0; schema violations 0/5,366 edges |
| raw | `data/raw/kg.csv`, 981,751,236 bytes, official MD5 verified (not committed) |

Definitions: **consistent** = both paths support the same positive drug–disease conclusion; **conflict** = opposite polarity for the same pair **or semantic target mismatch** (path-level inconsistency, not logical negation); **ambiguous** = indirect DDI tension or off-label/protein association, evaluated as abstain, not consistent. Protein bridges/DDI chains are graph-association "support", not causal clinical evidence. `audit_meta` is diagnostic only. `sensitivity_1_1` is never mixed into main; main contains no 1-1 pairs. The v4 file SHA-256 manifest is `work/v4_sha256.json`.

## Reproduction (PowerShell)

```powershell
$py = 'D:\MML大作业\.venv\Scripts\python.exe'
$env:PYTHONUTF8='1'
cd D:\KG2026B

# 1) Data: PrimeKG raw is not stored in git (981 MB). Download/checksum:
& $py scripts\download_primekg.py
# v4 is frozen; do NOT rerun its curation script unless intentionally rebuilding/auditing.
# & $py scripts\curate_primekg_path_conflicts_v4.py   # overwrites frozen artefacts + manual audit

# 2) Stage 1
& $py scripts\stage1_extract_embeddings.py
& $py scripts\stage1_train.py

# 3) Stage 2 (after downloading Qwen2.5-7B-Instruct to models\Qwen2.5-7B-Instruct)
# & $py scripts\download_qwen_modelscope.py
& $py scripts\stage2_infer_qwen.py
& $py scripts\stage2_topsis.py
& $py scripts\stage2_finalize.py

# 4) Statistics, robustness, figures
& $py scripts\stage4_stats.py
& $py scripts\stage4_entity_cv.py
& $py scripts\stage4_figures.py

# 5) Editable scheme SVGs
& $py scripts\stage5_scheme_svgs.py
```

Dependencies: Python 3.12, torch 2.6.0+cu124, transformers 5.27.1, sentence-transformers 6.3.0, accelerate 1.16.0, bitsandbytes 0.50.2, scikit-learn, scipy, numpy, pandas, matplotlib, requests, safetensors. Raw weights and `models/` are not versioned.

## Repository map

- `scripts/` — data builders (v1–v4), model/inference/analysis scripts.
- `data/primekg_conflicts_v4/` — frozen benchmark JSONL, audit CSV, dataset_stats, README.
- `work/stage1_*.json*`, `work/stage2_*.json*`, `work/two_stage_preds.jsonl`, `work/workload_stats.json`, `work/stats.json`, `work/entity_disjoint_cv.json` — all predictions and results.
- `figures/` — six experiment figures (PNG + editable SVG) and two scheme diagrams (SVG + preview PNG).
- `report/` — paper, full appendix and presentation deliverables.

## Limitations

This benchmark is unusually easy for BGE path embeddings: pairwise terminal-edge alone is .994 AUROC. Stage1's gain over that and over text-only is not significant. `semantic_target_mismatch` is path-level inconsistency, not a clinical contradiction. The 40-row audit is AI-assisted operational QA, not independent clinical adjudication. LLM prompt iteration used test rows. We therefore present the work as a benchmark audit and a reproducible negative result about adding an LLM stage, not as evidence of a superior LLM method.
