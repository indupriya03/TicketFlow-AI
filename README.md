# 🎫 TicketFlow-AI — Multi-Agent Customer Support Platform

[![Python](https://img.shields.io/badge/Python-3.13-3776AB)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)](https://www.trychroma.com/)
[![DVC](https://img.shields.io/badge/Pipeline-DVC-945DD6)](https://dvc.org/)

> A multi-agent support platform that reads a customer ticket, classifies it, scores its urgency, drafts a reply grounded in a knowledge base, and hands anything risky to a human through Jira — combining LLMs, classical ML, retrieval-augmented generation and human-in-the-loop review. Deliberately conservative: when it is unsure, it escalates instead of guessing.

---

## 🎬 Demo


https://github.com/user-attachments/assets/936b17b2-7266-4c7e-874c-445473943014


=======

---

## 🏆 Highlights

| | |
|---|---|
| 🤖 **6 Agents, 6 LangGraph Graphs** | Intake, Triage, Retrieval, Response, Escalation, Learning — each its own LangGraph graph, chained by a fixed orchestrator, so no LLM decides which agent runs next. Triage runs Category, Priority and Complexity as parallel nodes, and assigns the Team after Category and Priority |
| ⚖️ **Hybrid Priority Model** | Four of five sentiment values map to one priority 100% of the time, so they use a plain rule. Only Neutral tickets are ambiguous, and only they go to XGBoost (beat Logistic Regression on Neutral macro F1, 0.854 vs 0.820) |
| 🛡️ **Guardrails Before Every LLM Call** | PII scrub, prompt-injection pre-check, closed-label output, sensitive-info and unsupported-promise checks on drafts |
| 🔁 **Human-in-the-Loop** | Reviewers approve or edit drafts and correct Category/Priority; verified labels feed gated retraining (a new model is kept only if its fixed-test metric does not get worse) |
| 🙋 **Asks Instead of Guessing** | Missing order ID pauses the graph with a LangGraph `interrupt()` and asks the customer (max 2 follow-ups, then a human) |
| 📚 **Two-Channel Retrieval** | FAQ and resolution-template documents in ChromaDB with source-specific confidence thresholds and one query-rewrite retry |
| 📊 **Honest Evaluation** | Held-out test tickets only, retrieval index built from the training split only, and the limits of every number stated below |
| 🎫 **Jira Escalation** | Escalated tickets create a Jira issue with the draft attached (via Agno `JiraTools`) |

---

## 🧩 Architecture

![TicketFlow-AI architecture](docs/architecture.svg)

1. **Intake** — intent (with prompt-injection pre-check), sentiment, entity extraction, completeness check.
   - Unclear intent or injection → human via Jira, no draft.
   - Missing order ID → ask the customer (max 2 follow-ups, then human).
   - Greeting → fixed reply, nothing else runs.
2. **Triage** — Category, Priority and Complexity run in parallel; Team is assigned after. **High priority skips everything else and goes straight to a human.**
3. **Retrieval** — searches FAQ and resolution templates; if confidence is low, rewrites the query and retries once.
4. **Response** — drafts a reply from the retrieved evidence. Weak evidence gives a fixed holding message and a review flag.
5. **Escalation** — auto-resolves only if no rule fires: needs review, negative sentiment, high complexity, refund amount missing or over 50, prior contact unresolved. Otherwise a Jira issue is created.
6. **Learning** — logs every finished ticket to SQLite. Human review feeds two **manual** offline scripts: KB re-indexing and classifier retraining.

**Design principle:** LLMs write drafts; they never execute anything. Routing and escalation are rule-based, so every decision is auditable and testable independent of what the model happens to say.

---

## 📊 Results

All figures are on held-out test tickets.

### End-to-end (100 random test tickets, fixed seed; 97 completed, 3 asked a follow-up and are excluded)

```
Automation rate        : 39.2%  (38/97, 95% CI 30.1–49.1%)  ← 50% target NOT reached
Escalations            : 59/97  (44 High priority · 12 needs review · 3 refund amount unstated)
Category accuracy      : 100%   (n=97)
Priority accuracy      : 92.8%  (n=97, uses the pipeline's own predicted sentiment)
Escalation vs history  : recall 97.1% · precision 57.6% · F1 72.3%
Latency                : mean 2.7 s · median 1.7 s  (includes LLM calls)
```

> **Why automation is capped.** 44 of 97 completed tickets (45.4%) were High priority and are always escalated by rule, so automation tops out near 55% before any other rule fires. I documented this rather than tuning the rule to hit the target.
>
> Tickets that failed a first pass because of a provider token limit were re-run, so no failure-driven escalations are in these figures. Jira was disabled during the run.

**Escalation vs the historical `escalated` label** (the system never sees that field):

| | auto_resolve | escalate_to_team |
|---|---:|---:|
| not escalated | 37 | 25 |
| escalated | 1 | 34 |

High priority alone gives 75.0% precision and 94.3% recall. The extra review and refund rules deliberately trade precision for a more cautious human handoff. The one missed escalation was a sentiment boundary error (Negative read as Slightly Negative).

### Classifiers (full 1,999-ticket test set)

```
Component                            Result
─────────────────────────────────────────────────────────────────────
Category                             macro F1 0.9949
Priority (rule + Neutral XGBoost)    accuracy 97.05% · macro F1 0.9529
   Neutral classifier                accuracy 88.52%
   Rule-based part                   accuracy 100%
Sentiment (5-class)                  accuracy 43.22%
   Negative/Very Negative grouping   accuracy 91.40%  ← the part Escalation uses
```

> Sentiment accuracy is low because the data is noisy: identical ticket text carries different sentiment labels, so there is a ceiling in the data itself.

### Retrieval

```
FAQ Recall@1 / Recall@10 (5 gold queries)                 1.00 / 1.00
Resolution-template Recall@10 / MRR (20 queries)          0.50 / 0.17
Resolution-template Recall@10 / MRR (40 queries)          0.375 / 0.14
Off-topic false-high rate                                 0/10
```

> The FAQ set has clean ground truth but only five queries. Resolution-template labels in the synthetic data are loose (an "OTP not received" ticket is labelled "Blocked account reviewed"), so a genuinely useful result can count as a miss.

### Response Quality

- **BLEU / ROUGE (100 tickets):** BLEU 0.0026, ROUGE-1 F1 0.0598, ROUGE-L F1 0.0512. Weak proxies, since the reference is a short internal note and the output is customer-facing prose.
- **LLM-as-judge (5 replies, Gemini, a different model family):** grounded 3.0/5, relevant 4.4/5, no over-promise 4.6/5. Three replies scored low on grounding. I read them against their retrieved documents: five of six flagged claims were genuinely unsupported, and every time the knowledge base had no entry for the customer's exact problem. Only five replies were judged because of a 20-requests-per-day free tier, so no rate is claimed.
- **Manual read of 11 auto-resolved replies:** all on topic; one detail stretched past its source.

---

## 🔬 Key Engineering Decisions

**Hybrid priority instead of one model:**

```
Sentiment → Priority in the training data
  Positive          → Low      (100%)
  Slightly Negative → Medium   (100%)
  Negative          → High     (100%)
  Very Negative     → High     (100%)
  Neutral           → ~50/50 Low vs Medium  → the only case worth a classifier
```

**XGBoost over Logistic Regression for Neutral priority:**

```
Under-triaging is the expensive mistake in support, so error pattern mattered:
  Logistic Regression: mislabels 56/355 true-Medium tickets as Low
  XGBoost:             mislabels  8/355 true-Medium tickets as Low
                       (at the cost of over-flagging 51/159 true-Low as Medium —
                        extra handling time, but nothing falls through the cracks)
```

**Gated retraining:**

```
retrain_from_feedback loads only human-verified labels, merges them with the
base training set IN MEMORY (the training CSV is never modified), retrains,
evaluates on the fixed test set, and keeps the new model only if the metric
is not worse. Otherwise the previous model and report are restored.
```

---

## ⚠️ Known Limitations

- **Evidence sufficiency is not verified.** Retrieval confidence was `high` on all 100 evaluated tickets, yet the Response model still invented plausible procedures when the KB lacked the answer. Distance-based confidence does not tell you whether the evidence answers the question. This is the main open problem.
- **Resolution-template confidence is weak:** correct and incorrect distances overlap.
- **Escalation does not use classifier or retrieval confidence directly;** retrieval quality only reaches it through the `response_needs_review` flag.
- **Samples are small:** 5 judged replies, 100 BLEU/ROUGE tickets, 97 end-to-end tickets.
- **Data is synthetic** and heavily templated, so retrieval and text-overlap metrics must be read in that context.
- **Team assignment is a domain rule,** not a learned or evaluated label; the dataset has no team column.
- **Generation varies between runs,** and some replies have spacing artifacts ("delayedwith").
- **The refund threshold (50) has no currency in code;** the dataset's amounts are rupees.
- **Test coverage is light:** six unit tests cover the rule logic (priority map, refund limit, confidence labels). The agents themselves are evaluated by the scripts below, not unit-tested.

---

## 📁 Project Structure

```
TicketFlow-AI/
├── app.py                      # Streamlit UI — chat + pipeline analysis + human review
├── params.yaml                 # RAG settings and confidence thresholds
├── dvc.yaml                    # data preprocessing pipeline
├── pyproject.toml
│
├── src/
│   ├── orchestrator.py         # chains the graphs and controls routing
│   ├── preprocessing.py        # cleaning, PII scrub, train/test split
│   ├── guardrails.py           # injection / sensitive-info / output checks
│   ├── embedding.py            # shared frozen-embedder cache
│   ├── api/main.py             # FastAPI backend
│   ├── intake/                 # intent, sentiment, entities, completeness
│   ├── triage/                 # category, priority, complexity, team
│   ├── retrieval/              # Chroma retrieval, confidence, evaluation
│   ├── response/               # grounded replies, evaluation, LLM judge
│   ├── escalation/             # escalation rules + Jira (Agno JiraTools)
│   ├── learning/               # SQLite logging, KB re-indexing, retraining
│   └── evaluation/             # batch evaluation and automation reports
│
├── docs/                       # architecture diagram, guardrails notes
├── notebooks/                  # data profiling and EDA
├── reports/                    # evaluation reports
└── tests/                      # rule tests
```

Each agent folder has a `SKILL.md` describing its contract. Guardrails and their known limits are in [`docs/guardrails.md`](docs/guardrails.md).

---

## 🚀 Quickstart

Requires Python 3.13+.

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Fill in: GROQ_API_KEY, GEMINI_API_KEY
# JIRA_* are optional: without them escalation still works and just skips the Jira call
```

### 3. Add the data and build everything

The raw datasets are not included in this repository. Place `support_tickets_10k.csv` and `faq_knowledge_base_150.csv` in `data/raw/` (see the Dataset section), then:

```bash
python src/preprocessing.py                 # or: dvc repro
python -m src.intake.intake_sentiment       # train sentiment model
python -m src.triage.category_train         # train category model
python -m src.triage.priority_train         # train Neutral-priority model
python -m src.retrieval.preprocessing_rag
python -m src.retrieval.retrieval_document --reset   # 150 FAQ + 62 templates = 212 docs
```

The indexing script pauses between batches to respect the Gemini free-tier limit.

### 4. Launch

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000   # terminal 1
streamlit run app.py                                     # terminal 2
```

Run the API with a single worker: tickets waiting for a customer reply live in an in-memory LangGraph checkpoint.

Tests: `pytest`

### API

| Endpoint | Purpose |
|---|---|
| `POST /ticket` | Create a ticket and run the pipeline |
| `POST /process/{ticket_id}` | Resume an `awaiting_customer` ticket with the customer's reply |
| `GET /ticket/{ticket_id}` | Latest state (in-memory) or the stored record |
| `GET /logs/{ticket_id}` | SQLite log row |
| `POST /ticket/{ticket_id}/review` | Save human approval/edit and optional Category/Priority corrections |

### Human feedback loop (manual, offline)

```bash
python -m src.learning.index_from_feedback --apply --exclude <ticket ids that duplicate FAQ answers>
python -m src.learning.retrain_from_feedback --both --dry-run
python -m src.learning.retrain_from_feedback --both
```

Neither runs automatically per ticket. Only human-written replies are indexed, and for Priority only verified Neutral examples are used.

### Reproduce the evaluations

```bash
python -m src.retrieval.retrieval_eval --sample-size 40
python -m src.retrieval.retrieval_eval --sample-size 20 --agent
python -m src.evaluation.batch_eval --n 100 --sleep 15
python -m src.response.response_eval --sample-size 100 --sleep 5
python -m src.response.response_judge --n 5 --sleep 13
```

Scripts write results incrementally; most support `--resume`. Free-tier limits (Groq 200,000 tokens/day, Gemini 20 chat requests/day) are why the samples are small. Final reports are in `reports/` (`*_final.txt` are the numbers quoted above).

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Intent + Response LLM | Groq — `openai/gpt-oss-120b` |
| Retrieval | ChromaDB + Google `gemini-embedding-001` (768-d) |
| Category / Sentiment | Frozen `all-MiniLM-L6-v2` embeddings + Logistic Regression |
| Neutral Priority | XGBoost (compared against Logistic Regression) |
| Agent orchestration | LangGraph (6 graphs, `interrupt()` for follow-ups) |
| Escalation | Jira via Agno `JiraTools` |
| Backend / Frontend | FastAPI / Streamlit |
| Logging | SQLite |
| Data pipeline | DVC (`params.yaml`-driven) |
| Environment | Python 3.13 |

---

## 🗂️ Dataset

Synthetic customer-support data.

| Dataset | Rows | Notes |
|---|---|---|
| Support tickets | 10,000 | 8,001 train / 1,999 held-out test; resolution text is heavily templated |
| FAQ entries | 150 | Indexed as the FAQ channel |
| Resolution templates | 62 | Deduplicated from the 8,001 training tickets only; the test set is never used to build the index |

Together these form a 212-document knowledge base before any human-reviewed replies are added.

The raw CSV files are not included in this repository.

---

## 🔭 What I Would Do Next

1. Add an evidence-sufficiency check between Retrieval and Response, so the system escalates when the retrieved documents do not actually answer the question.
2. Fix the sentiment boundary errors that cause the occasional missed escalation.
3. Evaluate on a larger judged sample once API limits allow, and add a real (non-synthetic) validation set.

---

## 👤 Author

**Indupriya Chidambararaj**

- 🔗 [LinkedIn](https://www.linkedin.com/in/indupriyachidambararaj/)
- 🐙 [GitHub](https://github.com/indupriya03)
- 📧 indupriya.chidambararaj@gmail.com
