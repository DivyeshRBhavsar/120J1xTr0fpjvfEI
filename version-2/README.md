# ⚡ Version 2: Real-Time Candidate Ranking, Tested Honestly

### A small model that reads each candidate in about a second, knows when to ask a bigger one, and a scorer chosen by A/B tests instead of assumptions

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/Serving-vLLM-30A2FF)
![Models](https://img.shields.io/badge/Teacher-Qwen2.5--3B-6E40C9)
![Student](https://img.shields.io/badge/Student-Llama--3.2--1B%20%7C%20Qwen2.5--1.5B-6E40C9)
![LightGBM](https://img.shields.io/badge/Scorer-LightGBM-2C7A7B)
![ChromaDB](https://img.shields.io/badge/Retrieval-ChromaDB-0A9396)
![W&B](https://img.shields.io/badge/Tracking-Weights%20%26%20Biases-FFBE00?logo=weightsandbiases&logoColor=black)
![Kaggle](https://img.shields.io/badge/Built%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)

> **Version 2 rebuilds the [original prototype](../version-1/README.md) for real-time use and fair testing.** Same client, same 1,266 candidates, same goal: score each candidate the way HR would and rank them within a role. For a problem-by-problem account of what changed, see [**From version 1 to version 2**](../docs/v1-to-v2.md).

---

## 📌 In one paragraph

A candidate arrives as a one-line headline and a location. A **small student model** (Llama-3.2-1B) pulls out the job title, education and other skills, and reports how sure it is about each field. Where it isn't sure, a **bigger teacher model** (Qwen2.5-3B) answers that field instead. **Rules** then turn those facts into experience, seniority and other judgement calls. A **LightGBM** model predicts HR's score from the facts, and a **ChromaDB** memory of past candidates explains each score with real examples. Every choice along the way was made with an A/B test on the same leak-free data split, using decision rules written down before each run.

---

## 🗺️ The pipeline at a glance

```
headline + location
      │
      ▼
┌─────────────────────┐   unsure on a field   ┌──────────────────────┐
│ Student (Llama-1B)  │ ────────────────────▶ │ Teacher (Qwen2.5-3B) │
│ facts + confidence  │ ◀──────────────────── │ answers that field   │
└─────────────────────┘                       └──────────────────────┘
      │ job title · education · other skills
      ▼
Rules: years · seniority · "aspiring" · current job · role
      │
      ▼
LightGBM scorer ──▶ score 0–100 + top reasons
      │
      ▼
ChromaDB memory ──▶ "candidates most like this one were scored 72, 68, 75 by HR"
```

| # | Notebook | What it does |
|---|---|---|
| 1a | [`01a-extraction-llama-student.ipynb`](notebooks/01a-extraction-llama-student.ipynb) | Leak-free split → rules → teacher labels → student fine-tuning → confidence routing with vLLM → HR check → W&B scorecard (**chosen student**) |
| 1b | [`01b-extraction-qwen-student.ipynb`](notebooks/01b-extraction-qwen-student.ipynb) | The same pipeline with the Qwen2.5-1.5B student, for comparison |
| 2 | [`02-scorer-ab-test.ipynb`](notebooks/02-scorer-ab-test.ipynb) | A/B test: does the scorer do better reading the raw headline or the extracted facts? |
| 3 | [`03-retrieval-chromadb.ipynb`](notebooks/03-retrieval-chromadb.ipynb) | A vector memory of past candidates: neighbour scores, ideal candidates, a score cache and the noise ceiling |
| 4 | [`04-live-demo.ipynb`](notebooks/04-live-demo.ipynb) | Scores a brand-new candidate on CPU: extraction with confidence, score with reasons, nearest past candidates |

All notebooks were run on **Kaggle GPUs**; the live demo runs on CPU.

---

## 🧹 Step 1: Getting the data right first

The first fix wasn't a model, it was the split.

- **93 rows** were exact copies of another headline (1,200 unique texts out of 1,266).
- Harder to see were **near-copies**: the same headline with a typo, a symbol or the words reordered. Even after grouping exact copies, **13 validation and test rows** (4 and 9) still had a near-copy in training.
- **The fix:** headlines are compared as character pieces (TF-IDF on 3–5-character n-grams), and any pair with cosine similarity **≥ 0.92** is linked into a group. Whole groups go to one side of the split, stratified by score tier. **Leaking rows: 13 → 0.**
- **8 groups** had nearly identical text but scores in different tiers: the first hint that HR's labels are noisy.

| Train | Validation | Test |
|---|---|---|
| 921 | 176 | 169 |

The split is built in sections 1–1c of each extraction notebook (both produce the same split, checked by a hash), and every later notebook reuses it. Model comparisons use **5-fold GroupKFold** on train + validation, and the test set is used **once**, at the end.

---

## 🔍 Step 2: Extraction fast enough for real time

### The model copies text; rules make the judgement calls

Earlier versions asked the model for everything, including experience level, and it guessed. Version 2 splits the work:

| Fact | Who decides | Why |
|---|---|---|
| Job title, education, other skills | **Model** (copies from the text) | Needs language understanding |
| Years of experience, seniority words | **Rule** | Exact pattern, never guessed |
| Student / seeking-work cues ("aspiring", "looking for") | **Rule** | Fixed phrases |
| Role written vs inferred, names a current job, degree only | **Rule** | Checked against the headline text |
| Experience level, canonical role | **Rule + role list** | Policy can change without re-running the model |

Fewer fields for the model means fewer ways to be wrong, answers that can be explained, and policies that can be A/B tested without extracting anything twice.

### Teacher and student

1. **The teacher labels.** Qwen2.5-3B-Instruct, with 18 worked examples in its prompt and temperature 0, extracts facts for the 921 **training** headlines only.
2. **The student learns.** A smaller model is fine-tuned with LoRA on the teacher's answers (sequence-level distillation): rank 16, alpha 32, dropout 0.05, 3 epochs, learning rate 2e-4. It trains on the **484** labels the teacher was most confident about (437 low-confidence rows are dropped), with 97 held out to evaluate the student.
3. **The student answers first** and reports a confidence per field group.
4. **The teacher answers only when the student is unsure**, and the teacher's answer wins for that field.

**Confidence** for a field is the square root of (the geometric mean of its token probabilities × the lowest token probability), and it is lowered when the value isn't found in the headline. One unsure word pulls the whole field down. Each field group gets the **lowest threshold that keeps agreement with the teacher at its target on validation data**.

### Serving with vLLM

- **64 requests at once** through continuous batching.
- **Prefix caching:** the ~1,300-token instructions are read once and reused; each candidate adds only its ~40-token headline.
- **JSON-schema constrained decoding:** the model can only write valid JSON.

### Three students, one dropped

| Student | Size | Right job title (student alone, validation) | Speed vs teacher under load | Verdict |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5B | 90% | 2.4× faster | kept |
| Llama-3.2-1B-Instruct | 1.2B | 87% | 2.1× faster | kept |
| SmolLM2-1.7B | 1.7B | 84% | no faster | dropped |

**Why SmolLM2 was no faster:** it has no grouped-query attention, so its key/value cache needs **192 KB per token**, against 28–36 KB for the others. Far fewer requests fit on the GPU at once. For serving many users, a model's memory design matters as much as its size.

### One setting let most candidates skip the teacher

The "other skills" field never reached the 95% agreement target, so **every** candidate still waited for the teacher and the student's speed never showed. The scorer only uses whether that field is present (and present/absent still matches the teacher on **91%** of validation candidates), so its target was lowered to **85%**:

| Llama student, validation | Every group at the 95% target | Final targets |
|---|---|---|
| Candidates that never call the teacher | **0%** | **75.4%** |
| Job title agreement with the teacher | n/a (all teacher) | **97.0%** |

The thresholds this chose for Llama: job title **0.80**, education **0.62**, other skills **0.50**. Simulating candidates arriving one at a time, the median time per candidate is about **1.0 s** (95th percentile 4.5 s, when the teacher is needed).

### Choosing the student with a rule set in advance

Rule, written before the final runs: *the student that needs the teacher less often on validation wins; within 5 points is a tie, and Qwen wins ties for its licence.*

| Validation unless noted | Llama-3.2-1B | Qwen2.5-1.5B |
|---|---|---|
| Student alone: right job title | 87.4% | 89.8% |
| Student + teacher: right job title | 97.0% | 95.8% |
| Same, on the unseen test set | 94.4% | 90.1% |
| Never needed the teacher | **75.4%** | 66.5% |
| Never needed the teacher (test) | 72.2% | 74.1% |
| Median time per candidate (simulation) | 1.0 s | 0.9 s |
| Speed-up over the teacher (batch) | 2.1× | 2.4× |
| Trainable parameters (LoRA) | 11.3M | 18.5M |

**Llama won by 9 points** (75.4% vs 66.5%). Qwen was a little faster and slightly better alone; the rule didn't include speed, so the rule was kept and this is stated openly.

**Does the confidence mean anything?** The AUROC of confidence is the chance that a right answer is more confident than a wrong one (0.5 = coin flip):

| AUROC, validation | Job title | Education | Other skills |
|---|---|---|---|
| Llama student | **0.89** | **0.85** | 0.58 |
| Qwen student | 0.86 | 0.79 | 0.59 |

Confidence is useful for job title and education, and weak for other skills, which is another reason that field got the lower target.

> ⚠️ **All extraction numbers are agreement with the teacher, not accuracy.** If the teacher is wrong, a perfect student copies the mistake. A small hand-labelled gold set is the first item on the roadmap.

---

## 🧭 Step 3: Does it line up with HR?

### A policy choice that made no difference

About one in five headlines names a current job and nothing else ("data analyst, sql python"). Is that person's experience **unknown (A)** or **beginner (B)**? One student handles both policies (it agrees with the teacher on 98% of validation candidates under either), and both were scored with LightGBM under 5-fold grouped cross-validation:

| Average miss (points) | A: unknown | B: beginner | C: raw facts |
|---|---|---|---|
| Llama facts | 19.63 | 19.46 | **19.27** |
| Qwen facts | 19.69 | 19.49 | **19.10** |

In these final runs B was slightly better for both students (by 0.17 and 0.20 points, with intervals only just above zero); in earlier runs the winner between A and B flipped. Either way the policy moves the average miss by **less than a quarter of a point**. Giving the scorer the **raw facts (C)** was best every time, so the scorer reads the facts directly rather than a single experience level.

### What drives HR's score: location first, role second

- **US candidates average 68; everyone else averages 24.**
- A model that learns only "US means high" already gets most of the overall ranking match: **0.48**. Among US candidates alone it drops to **0.24**, and inside one job role it's about **0.25**.

Location acts like a filter. That makes **ordering candidates inside one role** the honest target, and "is US location a hard requirement?" a question for the client.

---

## 🧠 Step 4: Does extraction help the score? (A/B test)

The scorer was held fixed and only its input changed. The neural scorer is **Qwen2.5-1.5B with a one-output regression head**, fine-tuned with LoRA (rank 16, alpha 32, all linear layers), AdamW at 1e-4 with weight decay 0.01 and 5% warm-up, 3 epochs, batch 16, up to 160 tokens. Its loss is **smooth L1 on the score (scaled to 0–1) + 0.5 × a pairwise ranking loss** on candidates from the same role whose HR scores differ by at least 10 points.

| Option | The scorer reads | Why it's in the test |
|---|---|---|
| Headline only | the raw headline + location | the simplest pipeline, no extraction |
| Facts | the extracted facts | the pipeline as built |
| Headline + facts | both | do facts add anything to the text? |
| Teacher's facts | facts from the big model only | would perfect extraction help? |
| Simple model | the facts, in **LightGBM** | the cheap option to beat |
| Other student | facts from the Qwen student | does the student choice matter? |

**Rule, fixed in advance:** facts must clearly beat the headline at ordering candidates inside a role, or the simpler option wins. "Clearly" means the 95% interval of a paired group bootstrap (1,000 resamples) stays above zero.

### Result: facts sharpen the score, not the order

Out-of-fold results (5-fold grouped cross-validation on 1,097 candidates):

| Option | Average miss ↓ | Ranking match, all ↑ | Ranking match, US only ↑ | Ranking match inside a role ↑ |
|---|---|---|---|---|
| Headline only (R) | 23.02 | 0.345 | 0.161 | 0.378 |
| Facts (J) | 21.63 | 0.374 | 0.174 | 0.360 |
| Headline + facts (RJ) | 22.09 | 0.361 | 0.161 | 0.334 |
| Teacher's facts (JT) | 21.96 | 0.399 | 0.209 | 0.371 |
| Facts, Qwen student (J_qwen) | 22.72 | 0.355 | 0.148 | 0.344 |
| Headline + facts, Qwen student | 22.33 | 0.352 | 0.166 | 0.356 |
| **LightGBM on facts** | **19.41** | **0.442** | **0.306** | **0.385** |
| LightGBM on Qwen-student facts | 19.32 | 0.426 | 0.285 | 0.341 |

Against the rule:

| Compared with headline only | Orders candidates better inside a role? | Average miss |
|---|---|---|
| Facts | No: a tie | **1.4 points smaller (clear)** |
| Headline + facts | No: a tie | 0.9 smaller (clear) |
| Teacher's facts | No: a tie | 1.1 smaller (clear) |
| Facts from the Qwen student | No: a tie | 0.3 smaller (not clear) |
| Facts in LightGBM | No: a tie | **3.6 points smaller (clear)** |

**Winner by the rule: the raw headline (R)**, because no input clearly ordered candidates better. Three side checks:

- **Extraction quality isn't the bottleneck:** the teacher's facts vs the student's changed the within-role ranking by only +0.01 (interval −0.08 to +0.09).
- **The student choice doesn't matter:** Llama vs Qwen facts made no clear difference in any comparison.
- **The ranking loss helps:** removing it from the headline-only scorer lowered the within-role ranking by 0.09 (interval +0.01 to +0.18).

On the unseen test set, checked once:

| | Headline-only scorer | LightGBM on facts |
|---|---|---|
| Average miss | 20.9 | **17.8** (17.5 with Qwen-student facts) |
| Ranking match, all candidates | 0.42 | **0.47** |
| Ranking match, US candidates only | 0.23 | **0.32** |

**Decision:** keep the extraction, but feed it to **LightGBM** (L1 objective, 400 trees, learning rate 0.03, 15 leaves, subsample 0.8, rows weighted by 1 ÷ duplicate-group size), not a big language model. The 1.5B scorer did **not** beat a model that trains in seconds on a CPU. Which student made the facts, or even the teacher, made no difference.

**Why LightGBM and not another simple model?** The retrieval notebook compares it with XGBoost and linear (Ridge) regression on the same folds and facts:

| Model (5-fold CV) | Average miss ↓ | Ranking match, all ↑ | Ranking match inside a role ↑ | vs LightGBM |
|---|---|---|---|---|
| **LightGBM** | **19.21** | **0.434** | **0.357** | baseline |
| XGBoost | 19.28 | 0.429 | 0.345 | no clear difference |
| Ridge | 21.69 | 0.427 | 0.313 | average miss clearly worse (+2.5) |
| Ridge + interactions | 22.05 | 0.409 | 0.292 | average miss clearly worse (+2.8) |

No model is clearly better, so **LightGBM stays**. XGBoost is essentially a tie; linear models miss by more, because HR's score depends on combinations of facts (location × role) that trees capture on their own.

**Per role,** differences between roles are larger than differences between inputs: data analysts are hardest (about 0.16–0.27, because HR scored most of them high and close together, averaging 72) and ML engineers easiest (about 0.50–0.67). With only 20–60 candidates per role, swings this large are mostly noise, so a separate model per role isn't justified.

---

## 📚 Step 5: Retrieval, a memory of past candidates

Every scored candidate is embedded with **BAAI/bge-small-en-v1.5** (384 numbers) and stored in **ChromaDB** (cosine distance, HNSW index, metadata filters). There's one collection per purpose (each CV fold, train, train + validation, production), and a registry checks that no collection ever holds rows it shouldn't: **test candidates go in only after they've been scored**.

| Use | How | Result |
|---|---|---|
| **Score by neighbours** | Average the HR scores of the 10 most similar past candidates in the same market, weighted by similarity⁴ | Ranking inside a role **0.34** vs LightGBM 0.36, but average miss about 23 vs 19 points |
| **Ideal candidate** | Closeness to an ideal profile, as a tie-breaker added to LightGBM: **A** learned from HR's top 10 per role, **B** written by hand, **C** three starred candidates | On their own: 0.02, −0.04, −0.09 ranking match. None improved LightGBM; **none adopted** |
| **Score cache** | Reuse a stored HR score when a new candidate is ≥ 0.95 similar | 9% of new candidates hit, but reused scores missed by **16.5** vs 15.2 for LightGBM. Restricted to the **same market**, it hit 8.6% and *beat* LightGBM (12.7 vs 14.7): a promising shortcut |
| **Skip extraction** | Look up a job title seen before, with no model | 47% coverage, 81% agreement vs 97% for the student: **the student stays** |
| **Explain a score** | Show the nearest past candidates and their HR scores | Used in the live demo ✅ |

Searching the store is fast: streaming all 169 test candidates one at a time gave a search latency of **6.4 ms** at the median (7.6 ms at the 95th percentile).

**Short version:** retrieval is a good memory, not a good scorer. Its place is explaining scores with real examples and supporting a recruiter's starring tool. On the test set, LightGBM in this notebook scored an average miss of **17.4** and a ranking match of **0.49**.

### Why the ranking stops near 0.48: the noise ceiling

When a 1.5B language model and a model that trains in seconds hit the same ceiling, the ceiling is in the data:

- **HR scored identical headlines very differently.** Pairs with exactly the same headline **in the same location** got scores **22 points apart on average** (26 across any location); **51%** of pairs differed by 10 points or more, and the correlation between paired scores was only about **0.15**.
- **The headline isn't what HR read.** HR likely saw a full profile, possibly for a specific opening.
- **More labelled data still helps.** With more training candidates, the average miss kept falling, from **21.5 to 19.2** points.

---

## 🎬 Step 6: Live demo

[`04-live-demo.ipynb`](notebooks/04-live-demo.ipynb) runs on **CPU** with the saved student model. For each new candidate it shows:

1. **The extraction**, with a confidence per field group and whether the student's answer was accepted.
2. **The rules' output**: years, level, cues, canonical role.
3. **The LightGBM score**, with its top reasons from per-feature contributions (for example "location: US +21").
4. **The 3 most similar past candidates** and HR's scores for them: the top 10 are retrieved, 3 are shown for readability. Neighbours come from the **same location** when it has at least 5 past candidates, otherwise from the same market, and the card says which.

Try the same headline in two locations to see the location effect live.

---

## 📊 Experiment tracking

Each run writes **one flat scorecard** to Weights & Biases (`kpi/*` values such as teacher-free share, agreement, latency and AUROC), with the detailed tables stored as an artifact. This replaced about 30 cluttered runs with one comparable row per model.

---

## 🔭 Roadmap

1. **Label a gold set**: 75 validation + 75 test headlines by hand, to measure real accuracy instead of agreement with the teacher.
2. **Ask the client two questions**: is US location a requirement, and which opening was each candidate screened for?
3. **Richer input**: full profile text or skills lists would raise the ceiling more than any model change.
4. **Serve LightGBM on the facts**, after a fair rematch against the [version 1](../version-1/README.md) 3B scorer on this same clean split.
5. **Revisit a bigger teacher** only once real accuracy can be measured.
6. **Stricter confidence checks**: a precision–recall curve on the wrong answers, since errors are rare.

---

## 💡 What this version taught me

- **Clean the data before modelling.** Near-copies were hiding in the test set.
- **A small model can do most of the work.** 3 in 4 candidates never need the big model, at about 1 second each.
- **Extraction makes scores more accurate, not the order.**
- **A simple model beat a big one.** LightGBM beat the 1.5B scorer and trains in seconds.
- **The limit is the data, not the model.** Identical headlines from the same place got scores 22 points apart.
- **Ask what the next step really needs.** Relaxing one target that the scorer barely uses took the teacher-free share from 0% to 75%.

---

## ⚖️ Responsible use

The same cautions as [version 1](../version-1/README.md#%EF%B8%8F-responsible-use--limitations) apply, more strongly now that they're measured: **location dominates HR's historical scores** and can act as a proxy for characteristics that must not influence hiring. The score, reasons and neighbours are for **decision support**, never for rejecting a candidate automatically.

> **Data privacy:** the candidate data was provided by the client through Apziva and is **not** included in this repository, nor are extracted facts, vector stores or model outputs that contain candidate text.

---

## 🛠️ Tech stack

**Models:** Qwen2.5-3B-Instruct (teacher), Llama-3.2-1B-Instruct and Qwen2.5-1.5B-Instruct (students), Qwen2.5-1.5B (neural scorer), BAAI/bge-small-en-v1.5 (embeddings)
**Serving:** vLLM (continuous batching, prefix caching, JSON-schema decoding)
**Training:** Hugging Face Transformers, PEFT (LoRA), LightGBM
**Retrieval:** ChromaDB
**Evaluation:** scikit-learn, SciPy (GroupKFold, Spearman, group bootstrap)
**Tracking:** Weights & Biases
**Compute:** Kaggle GPU notebooks (CPU for the live demo)

Models are subject to their own licences: Qwen models under the Qwen licence (**Built with Qwen**), Llama 3.2 under the Llama 3.2 Community License (**Built with Llama**).
