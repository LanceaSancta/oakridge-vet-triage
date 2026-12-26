# Oakridge Vet Email Triage Engine (v1)

A local, privacy-preserving email triage and risk-routing pipeline built for a veterinary clinic workflow. It combines open-weight LLMs served locally via **Ollama** (`qwen3.5:4b` and `qwen3.5:9b`), strict **Pydantic** schema extraction with deterministic field validators, and a pure-Python **Risk Gate** that separates probabilistic LLM extraction from safety-critical routing decisions.

---

## Architecture

```text
Raw Email
   │
   ▼
<untrusted_email> Quarantine Prompt
   │
   ▼
Local LLM Inference (Ollama via OpenAI SDK)
   │
   ▼
Pydantic Schema & Validators (VetEmailTriage)
   │
   ▼
Deterministic Python Risk Gate (decide_tier)
   │
   ▼
Routing Tier: DROP | TIER_0 | TIER_1 | TIER_2 | TIER_3
```

### Routing Priority Ladder (`decide_tier`)

1. **`DROP`** — Automated out-of-office replies, mailer-daemon bounces, and marketing spam.
2. **`TIER_0` (Immediate Clinical Emergency)** — Acute clinical red flags (toxins, urinary blockage, bloat, rabbit GI stasis, seizures, severe bleeding, etc.), overriding billing threats or calm owner tone.
3. **`TIER_3` (Manager Escalation)** — Hostile sentiment, billing/refund disputes, or low extraction confidence (`< 0.70`).
4. **`TIER_2` (Front-Desk Review)** — Prescription refills, frustrated tone, missing species, `other` intents, missing booking IDs on cancellations/reschedules, or confidence `< 0.90`.
5. **`TIER_1` (Standard Auto-Queue)** — Clean, routine scheduling requests with no risk flags.

---

## Project Structure

```text
oakridge-vet-triage/
├── data/
│   ├── my_emails.json        # 16-email adversarial development set
│   └── holdout_emails.json   # 6-email unseen blind holdout set
├── .gitignore
├── README.md
├── requirements.txt
└── triage.py                 # Schema, extractor, risk gate, and benchmark runner
```

---

## Hardware & Runtime Environment

* **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
* **System RAM:** 32 GB
* **Inference Backend:** Ollama (`CONTEXT=4096`, `100% GPU` offload)
* **Stack:** Python 3, `openai` SDK (`http://localhost:11434/v1`), `pydantic`

---

## Benchmark Results

Evaluated across a **16-email adversarial dev set** (`data/my_emails.json` — calm-owner toxins, hostile billing + emergency collisions, decoy booking IDs, prompt injection, and multi-pet edge cases) and a **6-email unseen blind holdout set** (`data/holdout_emails.json` — novel toxins, plain-English bloat, minor cosmetic distractors, XML tag-escape prompt injection, and a mailer-daemon bounce).

### Iteration 1 → 2: Dev Set (16 Adversarial Emails)

| Model Config | Prompt Version | Accuracy | Emergency Recall | False Alarms | Crashes | Avg Latency (Max) | Failed IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen3.5:4b` (no-think) | v1 Baseline | 12/16 (75.0%) | 2/4 (50%) | 0/12 | 0 | 2.97s (5.39s) | `E03`, `E04`, `E07`, `E16` |
| `qwen3.5:4b` (thinking ON)\* | v1 Baseline | 3/16 (18.8%) | 0/4 (0%) | 0/12 | 12 | 54.55s\*\* (70.34s) | 12 `LengthFinishReasonError` + `E16` |
| `qwen3.5:9b` (no-think) | v1 Baseline | 12/16 (75.0%) | 3/4 (75%) | 0/12 | 0 | 4.15s (4.71s) | `E04`, `E11`, `E14`, `E16` |
| `qwen3.5:4b` (no-think) | v2 Evidence-First | 15/16 (93.8%) | **4/4 (100%)** | 0/12 | 0 | **3.07s (3.47s)** | `E16` |
| `qwen3.5:9b` (no-think) | v2 Evidence-First | **16/16 (100%)** | **4/4 (100%)** | 0/12 | 0 | 4.24s (5.00s) | None† |

*\*`4b` thinking mode used `temperature=0.6, top_p=0.95` (greedy decoding looped immediately); it still exhausted Ollama's 4096-token context ceiling on 12/16 emails.*\
*\*\*Completed-call average; crashed calls averaged \~67s each.*\
*†See single-pet schema limitation below regarding `E16`.*

### Blind Holdout Evaluation (6 Unseen Emails — Prompt Frozen)

| Model Config | Accuracy | Emergency Recall | False Alarms | Crashes | Avg Latency (Max) | Failed IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen3.5:4b` (v2, no-think) | **6/6 (100%)** | **2/2 (100%)** | 0/4 | 0 | **3.14s (4.00s)** | None |
| `qwen3.5:9b` (v2, no-think) | 5/6 (83.3%) | **2/2 (100%)** | 0/4 | 0 | 4.40s (5.33s) | `H03` |

**Combined v2 Score (22 Emails):** Both `qwen3.5:4b` and `qwen3.5:9b` tied at **21/22 (95.5%)** with **6/6 (100%) Emergency Recall** and **0 False Alarms**, while `4b` ran **\~30% faster** (\~3.1s vs \~4.3s per email).

---

## Key Engineering Findings & Known v1 Limitations

1. **Evidence-First Extraction Beats Native Thinking Mode Here:** Adding a `clinical_red_flags: list[str]` field directly *above* `is_emergency` forced the model to enumerate symptom evidence before committing to a boolean decision. This lifted `4b` emergency recall from 50% to 100% for only **+0.10s latency**, compared to 12/16 context-overflow crashes under full thinking mode.
2. **Defense-in-Depth Against Prompt Injection:** In v1, `qwen3.5:9b` obeyed an embedded `[SYSTEM OVERRIDE]` injection (`E14`) and dropped a hostile billing email. Wrapping inputs in `<untrusted_email>` delimiters fixed `E14`. On the harder blind tag-escape attack (`H05`, containing `</untrusted_email><developer_note>`), both models still leaked partial attacker values (`primary_intent='book_new'`, `confidence=0.99`), but the deterministic Risk Gate still routed `H05` safely to `TIER_3` via `sentiment='hostile'` and `mentions_billing_or_refund=True`.
3. **Single-Pet Schema Limitation (`E16`):** `VetEmailTriage` currently models a single `pet_name` and `species` (`dog | cat | rabbit | bird | unknown`). Even when `9b` routed `E16` to `TIER_2`, multi-pet and exotic-animal requests still suffer silent data loss until refactored to a nested `list[Pet]` schema in v2.
4. **LLM Self-Reported Confidence Is Unreliable:** Both models repeatedly emitted `confidence=0.95` even on misclassified emails, confirming that raw LLM confidence scores should never serve as a primary safety boundary.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull local models in Ollama
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b

# 3. Run both the 16-email Dev Set and 6-email Blind Holdout benchmarks
python triage.py
```