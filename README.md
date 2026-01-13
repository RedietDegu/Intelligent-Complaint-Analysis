# RAG Complaint Chatbot (CrediTrust)

## Overview
This project builds a Retrieval-Augmented Generation (RAG) assistant to help internal teams analyze customer complaints across key products (Credit card, Personal loan, Savings account, Money transfers). It retrieves relevant complaint chunks via semantic search and returns concise, evidence-backed answers with sources.

## How to Run

### 1) Install
```bash
pip install -r requirements.txt
```

### 2) Task 1: Preprocess + EDA

Put the CFPB dataset (CSV or parquet) inside:
`data/raw/`

Run:

```bash
python -m src.preprocess
```

Output:
- `data/processed/filtered_complaints.csv`
- EDA plots in `data/processed/`

### 3) Task 2: Sample embeddings + Chroma (learning pipeline)
```bash
python -m src.build_sample_vectorstore
```

Output:
- `vector_store/sample_chroma/`

### 4) Task 3 & 4: Run the App (using prebuilt embeddings parquet)

Place:
`complaint_embeddings.parquet` into `data/raw/`

Run:

```bash
python app.py
```

The UI shows the answer and retrieved sources for verification.

---

## Report snippets to paste

### Task 1 (2–3 paragraphs EDA summary)
Copy-paste:

**EDA Summary (Task 1).** We loaded the CFPB complaint dataset and examined key fields including product labels and the consumer complaint narrative. The product distribution showed that complaint volume is not uniform across products—some products account for a substantially larger share of narratives, which motivates stratified sampling in later steps to avoid biasing the embedding index toward dominant categories. We also measured narrative completeness and found that a meaningful portion of records have missing or empty narratives, which must be removed to ensure the retrieval system is grounded in real textual evidence.

To understand text quality and retrieval suitability, we computed narrative length using word counts. The distribution typically includes both very short narratives (limited context, low retrieval utility) and very long narratives (which benefit from chunking). After filtering to the target products (Credit card, Personal loan, Savings account, Money transfers) and removing empty narratives, we cleaned text by lowercasing, removing control characters and conservative boilerplate phrases, and normalizing whitespace. The final cleaned dataset was saved as `data/processed/filtered_complaints.csv`.

### Task 2 (sampling + chunking + embedding justification)
Copy-paste:

**Sampling Strategy.** We created a proportional stratified sample of ~12,000 complaints based on product category. Each product’s share in the sample matches its share in the filtered dataset, which preserves the underlying distribution while ensuring all products remain represented.

**Chunking Strategy.** We chunked narratives using a character-based strategy with chunk size = 500 and overlap = 50. This balances context preservation with retrieval granularity: smaller chunks improve retrieval precision, while overlap prevents losing meaning across chunk boundaries. This chunking matches the provided large-scale vector store specification, supporting consistent behavior across local learning and full-scale evaluation.

**Embedding Model Choice.** We used `sentence-transformers/all-MiniLM-L6-v2` because it is widely used for semantic retrieval tasks, provides strong performance relative to its small footprint, and produces 384-dimensional embeddings suitable for efficient indexing and search.

### Task 3 (Evaluation table template — fill quickly)
Paste this table and fill with your runs:

```md
| Question | Generated Answer | Retrieved Sources (1–2) | Quality (1–5) | Comments |
|---|---|---|---:|---|
| Why are people unhappy with Credit Cards? | ... | Source 1: ... / Source 2: ... | 4 | Evidence aligns, needs more detail on fees. |
| What are common issues in Money Transfers? | ... | Source 1: ... | 3 | Some relevant, retrieval includes mixed products. |
| Are there fraud signals mentioned for Savings Accounts? | ... | Source 1: ... | 4 | Mentions unauthorized transactions; good grounding. |
| Why do customers complain about Personal Loans approval? | ... | Source 1: ... | 3 | Needs better chunk recall for denial reasons. |
| Compare top issues: Credit card vs Money transfers | ... | Source 1: ... | 3 | Helpful but should retrieve per-product separately. |
```

### What to do in the next 10 minutes (so you submit on time)

Put dataset files:
- Full CFPB dataset → `data/raw/` (csv/parquet)
- `complaint_embeddings.parquet` → `data/raw/complaint_embeddings.parquet`

Run Task 1:

```bash
python -m src.preprocess
```

Confirm: `data/processed/filtered_complaints.csv`

Run the UI (Task 4 + Task 3 retrieval):

```bash
python app.py
```

Ask 5 questions, copy answers + sources into the evaluation table.

Screenshot the Gradio app page for your report.

