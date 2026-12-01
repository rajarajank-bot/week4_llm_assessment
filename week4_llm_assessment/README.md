# Week 4 - LLM Fundamentals & Prompt Engineering Assessment

## Overview
This repository contains the complete implementation and evaluation results for the **Week 4 LLM Fundamentals Assessment**, covering tokenization cost estimation, LLM capability benchmarking, transformer self-attention mechanics, and prompt engineering pipelines.

---

## Project Structure
- `task1_tokens_cost.py` — Token counting (`tiktoken` `cl100k_base`), context window checks (8k/128k), and monthly production API cost estimation.
- `task2_capabilities.py` — 10-point LLM capability benchmark (summarization, classification, JSON extraction, translation, code generation, cutoff test, hallucination guards, needle-in-a-haystack, and logic/math).
- `task3_transformer.py` — From-scratch NumPy Single-Head & Multi-Head Self-Attention, Sinusoidal Positional Encoding heatmap (`positional_encoding.png`), and Hugging Face (`bert-base-uncased` & `gpt2`) inference.
- `task4_toolkit.py` — Golden-set ticket classifier evaluation (`v1` to `v3`), Chain-of-Thought (Direct vs Step-by-Step), Temperature/Top-P diversity experiments, and Pydantic JSON schema validation.
- `prompts/` — Iterative system prompts (`v1_basic.txt`, `v2_structured.txt`, `v3_fewshot.txt`).

---

## Key Evaluation Results

### 1. Tokenization & Monthly Cost Estimation (`task1_tokens_cost.py`)
| Text Type | Words | Tokens | Words/Token | Fits 8k? | Fits 128k? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sentence | 9 | 10 | 0.90 | Yes | Yes |
| Paragraph | 36 | 46 | 0.78 | Yes | Yes |
| Page (~480 words) | 480 | 600 | 0.80 | Yes | Yes |
| JSON | 8 | 26 | 0.31 | Yes | Yes |
| French Sentence | 8 | 17 | 0.47 | Yes | Yes |

- **Production Traffic Simulation:** 1,000 chats/day × 30 days (1,500 input tokens + 400 output tokens per chat)
- **Monthly Volume:** 45,000,000 input tokens | 12,000,000 output tokens
- **Estimated Monthly Cost:** **$13.95**

---

### 2. Transformer & Pretrained Models (`task3_transformer.py`)
- **Self-Attention:** Verified row-wise softmax normalization (`row sums = 1.0`) across `4x4` attention weights and `4x8` Multi-Head Attention projection.
- **Positional Encoding:** Generated `10x8` sinusoidal encoding matrix saved to `positional_encoding.png`.
- **Hugging Face Pipelines:** Verified masked token prediction via `bert-base-uncased` and autoregressive continuation via `gpt2`.

---

### 3. Prompt Engineering & Structured Output (`task4_toolkit.py`)
#### A. Ticket Classification Progression (15 Golden Tickets)
| Prompt Version | Strategy | Accuracy |
| :--- | :--- | :---: |
| `v1_basic.txt` | Zero-shot basic instruction | 73.3% (11/15) |
| `v2_structured.txt` | Explicit category & priority definitions | 93.3% (14/15) |
| `v3_fewshot.txt` | Structured rules + few-shot examples | **100.0% (15/15)** |

#### B. Chain-of-Thought (CoT) Reasoning
| Question | Direct Answer (Incorrect) | CoT Step-by-Step (Accurate) |
| :--- | :--- | :--- |
| Q1 (3 shirts dry in 3h -> 12 shirts) | 36 hours | **3 hours** (parallel drying) |
| Q2 (45 apples - 18 + 30 - 22) | 35 apples | **35 apples** |
| Q3 (John=2x Mary; +5 yrs sum=40) | 15 years | **10 years** |
| Q4 (150m train in 15s -> km/hr) | 10 km/hr | **36 km/hr** |
| Q5 (Overtake 2nd place in race) | 1st place | **2nd place** |

#### C. Temperature & Top-P Diversity (5 Runs Each)
- `Temp=0.1, Top-P=0.95` → **1/5** unique outputs (deterministic)
- `Temp=0.7, Top-P=0.95` → **5/5** unique outputs (balanced creativity)
- `Temp=1.2, Top-P=0.95` → **5/5** unique outputs (high diversity)
- `Temp=1.2, Top-P=0.30` → **5/5** unique outputs (nucleus-constrained diversity)

#### D. Pydantic Schema Validation (`ResumeProfile`)
- **Plain Text Prompting:** `4/5` invalid JSON responses (80% failure rate due to prose formatting).
- **Structured JSON Mode:** `0/5` invalid JSON responses (**100% schema compliance**).

---

## Setup & Execution
```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
python task1_tokens_cost.py
python task2_capabilities.py
python task3_transformer.py
python task4_toolkit.py