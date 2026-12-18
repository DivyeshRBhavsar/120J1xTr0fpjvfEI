# 🎯 From Headline to Hiring Signal

### Ranking job candidates the way HR does: a real client project, built twice

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-PEFT-FFD21E?logo=huggingface&logoColor=black)
![vLLM](https://img.shields.io/badge/Serving-vLLM-30A2FF)
![LightGBM](https://img.shields.io/badge/Scorer-LightGBM-2C7A7B)
![Retrieval](https://img.shields.io/badge/RAG-FAISS%20%7C%20ChromaDB-0A9396)
![Kaggle](https://img.shields.io/badge/Built%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)

A talent-sourcing company had over a thousand candidates, each described by a one-line headline and a location, and HR had scored them from 0 to 100 by hand. The question was simple:

> **Can a model score and rank new candidates the way HR would, fast enough to do it the moment they apply?**

This repository answers it **twice**. [**Version 1**](version-1/README.md) is my first end-to-end build for the client. [**Version 2**](version-2/README.md) is a rebuild for real-time use and honest testing. Both are kept on purpose, so you can see not only the final system but **how and why it changed**.

---

## 🏢 The project

This started as a real business problem. **[Apziva](https://www.apziva.com)** brought in a client, a **talent sourcing and management company** that finds people and places them with technology companies. I developed the solution with Apziva as an **AI Resident**.

Recruiters search with keywords like *"data analyst"* or *"aspiring human resources"*, then review every candidate by hand. The brief was to build a pipeline that **understands** candidates, **scores** how well they fit, **ranks** them, and **learns** from reviewers who star their ideal candidate.

| | Contribution |
|---|---|
| **The client** | The business need, the candidate data and HR's screening scores |
| **Apziva** | Brought in the client, defined the scope, and collaborated throughout |
| **Me (AI Resident)** | Designed and built both versions end to end, plus the evaluation and these write-ups |

---

## 🔁 Two versions, one story

| | [Version 1: client prototype](version-1/README.md) | [Version 2: real-time rebuild](version-2/README.md) |
|---|---|---|
| **In short** | A 3B model reads candidates in batch, a QLoRA-tuned 3B model predicts the score, retrieval calibrates it | A 1B student reads each candidate in about 1 s and asks a 3B teacher only when unsure; LightGBM scores the facts; retrieval explains each score |
| **Extraction** | Qwen2.5-3B, few-shot, batches of 25 | Llama-3.2-1B student + Qwen2.5-3B teacher, served with vLLM |
| **Confidence** | None | Per field; 3 in 4 candidates never need the big model |
| **Scorer** | Qwen2.5-3B, QLoRA (assumed best) | LightGBM on extracted facts (chosen by A/B test) |
| **Testing** | ID-level split, single runs | Near-duplicate grouped split, 5-fold CV, bootstrap, rules set in advance |
| **Test result** | Average miss **16.6**, ranking match **0.55** (190 candidates) | Average miss **17.4–17.8**, ranking match **0.47–0.49** (169 different candidates) |

**Why version 2's numbers look slightly worse but the system is better:** the two were tested on different candidates, version 1's own uncertainty range (0.44–0.64) includes version 2's result, and version 1's split could put near-identical headlines in both training and test. Version 2 adds real-time speed, a confidence score, a scorer that trains in seconds, and a test you can trust. A head-to-head rematch on the same split is on the roadmap.

👉 **Read the full story of what changed and why: [From version 1 to version 2](docs/v1-to-v2.md)**

---

## 🔬 What the project found

- **The limit is the data, not the model.** Identical headlines from the same location got HR scores **22 points apart** on average, and a small LightGBM model and a 1.5B language model stopped at the same ceiling.
- **Location is the strongest signal.** US candidates average **68** and everyone else **24**, so the honest target is ordering candidates **inside one role**.
- **Extraction makes scores more accurate, not the order.** Facts cut the average miss by up to **3.6** points but didn't rank candidates better than the raw headline.
- **A small model can do most of the work.** With confidence routing, **75%** of candidates never need the big model (72% on the unseen test set).
- **Retrieval is a good memory, not a good scorer.** Its best use is explaining each score with similar past candidates.

---

## 📁 Repository layout

```
├── README.md              ← you are here
├── version-1/             ← the original client prototype, as first published (tag v1.0)
│   ├── README.md
│   └── notebooks/         ← extraction · QLoRA fine-tuning · FAISS RAG · ChromaDB RAG
├── version-2/             ← the real-time rebuild
│   ├── README.md
│   └── notebooks/         ← extraction + split (2 students) · scorer A/B · retrieval · live demo
└── docs/
    ├── v1-to-v2.md        ← what changed, problem by problem, and how to compare the numbers
    └── workshop/          ← slides and reading script from the workshop based on this project
```

**Where to start:**
- 🧑‍💼 **Short on time?** Read [what changed from version 1 to version 2](docs/v1-to-v2.md).
- 🧑‍💻 **Want the current system?** Start with the [version 2 README](version-2/README.md), then its notebooks in order.
- 📜 **Curious where it began?** The [version 1 README](version-1/README.md) is kept as published, plus a list of the issues found later.

---

## ⚖️ Responsible use

Both versions learn to reproduce **historical screening judgments**, including their patterns. **Location dominates HR's scores** and can act as a proxy for characteristics that must not influence hiring, so it's the first thing to audit before any real use. Scores, reasons and similar past candidates are for **decision support**: helping a person prioritize and question, never rejecting anyone automatically.

> **Data privacy:** the candidate data was provided by the client through Apziva. It, the extracted facts, the vector stores and any outputs containing candidate text are **not** included in this repository.

---

## 🤗 Models

- **Version 1 scorer:** [`DivyeshBhavsar10/qwen2.5-3b-candidate-scorer-qlora`](https://huggingface.co/DivyeshBhavsar10/qwen2.5-3b-candidate-scorer-qlora), a QLoRA adapter and regression head on Qwen2.5-3B-Instruct.

---

## 📄 License

The code in this repository is released under the MIT License. Models are subject to their own licences: Qwen models are **Built with Qwen** under the [Qwen licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), and Llama 3.2 is **Built with Llama** under the Llama 3.2 Community License.

---

## 👤 About

Built by **Divyesh Bhavsar**, a data scientist working across NLP, ML engineering and data pipelines, as an AI Resident with **Apziva**.

**Acknowledgements:** thank you to the Apziva team for bringing this real-world project to the residency and for the collaboration throughout, and to the client for the business problem and data that made it possible.

[LinkedIn](https://www.linkedin.com/in/divyesh-bhavsar-aaaa98152) · [Kaggle](https://www.kaggle.com/divyeshbhavsar) · [Hugging Face](https://huggingface.co/DivyeshBhavsar10)

*If this project was useful or interesting, a ⭐ is always appreciated.*
