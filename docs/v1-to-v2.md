# 🔁 From Version 1 to Version 2

### How a working prototype became a real-time pipeline you can trust

[Version 1](../version-1/README.md) worked end to end: it extracted facts from every headline, fine-tuned a 3B model to predict HR's screening score, and added retrieval on top. But it was a first attempt. It ran in batch, it couldn't say how sure it was, and its test numbers rested on a split that let near-identical headlines into both training and test.

[Version 2](../version-2/README.md) keeps the same client, the same 1,266 candidates and the same goal. It changes **how** the pipeline runs and, above all, **how it is tested**. This page walks through each change: what was wrong, what I did about it, and what it bought.

---

## 🧭 The two versions at a glance

| | Version 1: client prototype | Version 2: this rebuild |
|---|---|---|
| **Extraction** | Qwen2.5-3B, few-shot, batches of 25 from a CSV file | 1B student + 3B teacher served with vLLM, one candidate or a burst at a time |
| **Speed** | Batch job | About **1 s per candidate** (median); 3 in 4 never need the big model |
| **Confidence** | None | A confidence per field; the teacher steps in when the student is unsure |
| **Judgement calls** (experience, seniority) | Asked of the model | Written as rules, so they're exact, explainable and testable |
| **Scorer** | Qwen2.5-3B, QLoRA, assumed best | Chosen by A/B test: **LightGBM on extracted facts** |
| **Data split** | Stratified by job title; candidate IDs kept apart | Near-duplicate headline groups kept together; **0 leaking rows** |
| **Ranking measured** | Across all candidates | Across all candidates, **inside each role**, and inside the US only |
| **Comparisons** | Single runs | 5-fold grouped CV, paired group bootstrap, rules written before each run |
| **Retrieval** | FAISS + ChromaDB on the scorer's own embeddings, blended into the score | ChromaDB with bge-small; used to **explain** scores, tested against LightGBM |
| **Tracking** | Notebook prints | One W&B scorecard per run |

---

## 🛠️ What changed, problem by problem

### 1. Batch extraction → real-time extraction

**Version 1:** the 3B model extracted fields from a CSV file, 25 headlines per batch. Real candidates arrive one at a time or in bursts.

**Version 2:** a small **student** model (Llama-3.2-1B) answers first and a **teacher** (Qwen2.5-3B) answers only the fields the student is unsure about. Both are served with **vLLM**: 64 requests at once, the shared instructions cached once, and output forced to valid JSON.

**What it bought:** about **1 s per candidate** (median), with **75%** of validation candidates (72% of test candidates) never calling the teacher, and the job title still matching the teacher **97%** of the time on validation (94% on test).

### 2. Hosted API models → open models I control

**Version 1:** the first experiments used hosted API models (Llama, Qwen and Gemini through providers). They hit rate limits and deprecation notices, and their answers weren't always consistent.

**Version 2:** only open-weight models, run on my own GPU. That's also what makes vLLM possible, since it needs the model's weights.

**What it bought:** control over speed, cost and model version, and results that can be reproduced.

### 3. No confidence → a confidence for every field

**Version 1:** there was no way to tell a good extraction from a guess.

**Version 2:** every field gets a confidence: the square root of (the average token certainty × the least certain token), lowered when the value isn't in the headline. Each field group's threshold is the lowest one that keeps agreement with the teacher at its target on validation data.

**What it bought:** a measurable trust signal. For the Llama student, confidence separates right from wrong answers with an AUROC of **0.89** for job title and **0.85** for education. It's weak for other skills (**0.58**), which is part of why that field got a lower target.

### 4. The model guessed judgement calls → rules make them

**Version 1:** the model was asked for experience level and other judgement calls, and it guessed.

**Version 2:** the model only **copies** three fields (job title, education, other skills). Years, seniority, "aspiring", "names a current job" and similar calls are **rules**.

**What it bought:** fewer ways to be wrong, explainable answers, and policies that can be A/B tested without re-running the model. One such test (is a job with no stated experience "unknown" or "beginner"?) moved the average miss by **less than a quarter of a point**.

### 5. ID-only split → near-duplicate groups

**Version 1:** the split checked that no candidate **ID** appeared in two splits. But the same headline, posted twice or with a typo, could sit in both training and test.

**Version 2:** headlines at least **92%** similar are grouped, and each group goes to one side of the split. Even grouping exact copies alone left **13** validation and test rows with a near-copy in training; near-duplicate grouping brings that to **0**.

**What it bought:** test numbers that reflect truly unseen candidates. This also means version 2's test is **harder** than version 1's (see the comparison below).

### 6. One overall ranking number → ranking where the decision is made

**Version 1:** Spearman ρ was measured across all candidates. Non-US candidates average close to 0 and US candidates about 68, so much of that agreement comes from separating countries.

**Version 2:** ranking is also measured **inside each job role** ("which of these data analysts first?") and **inside the US only**.

**What it bought:** an honest picture. The overall ranking match of **0.48** drops to about **0.24–0.25** inside the US or inside one role, and that within-role order is the real target.

### 7. A big scorer assumed best → a scorer chosen by A/B test

**Version 1:** the fine-tuned 3B scorer was assumed to be the best option and never compared with a simple model.

**Version 2:** the scorer was held fixed and only its input changed (raw headline, extracted facts, both, the teacher's facts), with a simple **LightGBM** model as a challenger. Decision rules were written before the runs.

**What it bought:** a clear answer. Extracted facts make the score more accurate (average miss **1.4** points smaller with the language-model scorer, **3.6** with LightGBM) but don't improve the **order**. LightGBM beat the 1.5B scorer and trains in seconds on a CPU.

### 8. Retrieval blended in → retrieval tested, then used to explain

**Version 1:** retrieval blended neighbours' scores into the prediction (alpha 0.8), which trimmed RMSE about 3% and slightly improved ranking.

**Version 2:** retrieval was tested as a scorer, a cache, an extraction shortcut and an ideal-candidate re-ranker (learned from HR, written by hand, or starred). It ranked almost as well as LightGBM inside a role (0.34 vs 0.36) but missed by more (about 23 vs 19 points), the cache's reused scores missed by more than fresh predictions (16.5 vs 15.2), unless restricted to the same market, and no ideal-candidate profile helped.

**What it bought:** a clear role for retrieval: **explaining** each score with the most similar past candidates, as the live demo does.

### 9. Training details fixed

| Version 1 | Version 2 |
|---|---|
| Raw 0–100 targets (average training loss 76.7 vs final MAE 14) | Targets scaled to 0–1 for the neural scorer |
| bfloat16 in training, float16 in retrieval (MAE 16.57 vs 15.95) | One precision setting throughout |
| Stale hard-coded numbers and deleted analysis cells | One scorecard per run; every reported comparison has its own cell |

---

## 📏 Comparing the numbers fairly

On paper, version 1 has the better test numbers:

| Test set | Version 1 (3B QLoRA scorer) | Version 2 (LightGBM on facts) |
|---|---|---|
| Candidates | 190 | 169 (different candidates) |
| Average miss (MAE) | **16.6** points | 17.4–17.8 points |
| Ranking match, all candidates | **0.55** (likely range 0.44–0.64) | 0.47–0.49 |
| Ranking match inside a role | not measured | about 0.35 (cross-validation) |

I don't read this as version 1 being better, for three reasons:

1. **Different test sets.** With under 200 candidates each, the uncertainty is wide. Version 1's own likely range for ranking match (0.44–0.64) includes version 2's result.
2. **Version 1's test was easier.** Its split could put identical or near-identical headlines in both training and test, and a 3B model can effectively remember those. Version 2's grouped split rules that out.
3. **It isn't a like-for-like model comparison.** Version 2 never trained a 3B scorer on its clean split, so version 1's bigger model may still be a little stronger.

The fair test is a **rematch**: run version 1's published adapter ([`DivyeshBhavsar10/qwen2.5-3b-candidate-scorer-qlora`](https://huggingface.co/DivyeshBhavsar10/qwen2.5-3b-candidate-scorer-qlora)) on version 2's test split. That's on the roadmap.

What version 2 **clearly** adds is everything around the score: it works in real time, every field carries a confidence, the scorer trains in seconds, and the test is one you can trust.

---

## 🔬 What both versions agree on

Some findings held up across both versions, and version 2 measured them more precisely:

| Finding | Version 1 | Version 2 |
|---|---|---|
| **HR's scores are two-tier** | No training candidate scored between 40 and 60 | Scores cluster into tiers, and 8 near-identical groups crossed tiers |
| **Location is the strongest signal** | Shuffling location raised the error by **7.3** points, more than any other field | US average **68** vs **24** elsewhere; ranking match falls from 0.48 overall to 0.24 inside the US |
| **The labels are noisy** | Identical inputs in training got scores up to **70** points apart | Identical headlines **in the same location** got scores **22** points apart on average |
| **More data would help most** | Cited as the main limitation | The learning curve was still falling (average miss **21.5 → 19.2**) |

Together they point to the same conclusion: **the ceiling is in the data, not the model.** The next gains will come from a hand-labelled gold set, answers from the client about location and target openings, and richer candidate profiles, not from a bigger model.

---

## 🧠 Lessons from the transition

- **Read your own work like a reviewer.** Most of version 2's improvements came from questioning version 1's numbers, not from new models.
- **Make the test honest before making the model better.** A harder test can make numbers look worse while the system gets better.
- **Measure where the decision is made.** For recruiters, that's the order inside a role.
- **Try the simple model.** LightGBM beat a fine-tuned 1.5B language model on the same facts.
- **Write the decision rule before the run.** It keeps you from choosing your favourite after seeing the results, including when the rule picks the slower model.
