# Agentic AI with Anthropic — Quick Start Guide

## Setup (1 minute)

1. **Activate virtual environment:**
```bash
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows
```

2. **Set Anthropic API key:**
```bash
export ANTHROPIC_API_KEY='your-api-key-here'
```

3. **Run the demo:**
```bash
python demo.py
```

## Create a Test Database

SQL queries use the ingested document catalog (`catalog.sqlite`), built automatically during startup ingest. No separate sample database setup is required.

## Basic Usage

```python
from agent import UnifiedDataAgent

# Initialize with SQL database
agent = UnifiedDataAgent(
    db_uri="sqlite:///mydb.db",  # Use the test DB you created
    anthropic_api_key="your-key"  # or set ANTHROPIC_API_KEY env var
)

# Load documents
agent.load_documents(["report.pdf", "data.docx"])

# Ask questions!
answer = agent.query("What is the total sales for Q1?")
print(answer)
```

## What It Does

✅ Queries SQL databases for structured data  
✅ Searches PDFs and Word docs for unstructured data  
✅ Automatically routes queries to the right tool(s)  
✅ Combines both sources for comprehensive answers  

## Example Queries

**SQL:**
- "What is the total sales amount for Alice Johnson?"
- "Which department has the highest average salary?"

**Documents:**
- "What are the key highlights from the annual report?"
- "Summarize the strategic initiatives"

**Combined:**
- "Compare the database sales data with what the report says"

That's it! You now have a unified Agentic AI agent powered by Anthropic. 🚀

---


What HuggingFace Embeddings does:
It converts text into numbers (vectors) so the computer can measure similarity between texts.
"Alice works in Sales" → [0.023, -0.041, 0.089, ..., 0.012]  (384 numbers)"Who is in the Sales team?" → [0.019, -0.038, 0.091, ..., 0.015]  (384 numbers)
These two vectors are close together mathematically because they're about similar topics. That's how document search works — your question gets embedded, then ChromaDB finds the chunks with the closest vectors.
The flow:
User asks: "What is the company revenue?"                ↓    HuggingFace Embeddings converts question → [0.02, -0.05, ...]  ← runs locally, FREE                ↓    ChromaDB compares against stored document vectors  ← local, instant                ↓    Returns top matching chunks from your PDFs                ↓    Anthropic Claude reads those chunks + your question → generates answer  ← API call
When is the API called?
Action	API call?
Loading documents (first time)	No — HuggingFace embeddings run locally (FREE)
Searching documents (every query)	No — question embedding runs locally (FREE)
LLM answer generation	Yes — Anthropic Claude API call
Stored vectors	No — saved in ./chroma_db, reused forever
So after the initial load, each document search query costs $0 for embedding (local) + the Anthropic LLM call for the answer.



How does it work with 10,000 PDFs?

Phase 1: Loading 10,000 PDFs (one-time)
Your machine (ALL LOCAL — no API cost!)
────────────
10,000 PDFs
   ↓ (local)
Extract text → split into ~500,000 chunks
   ↓ (local)
HuggingFace model (all-MiniLM-L6-v2) embeds each chunk → 500,000 vectors
   ↓ (local)
Store in ./chroma_db
Done. No API calls. Completely FREE.

Cost estimate for 10,000 PDFs: $0 (embeddings run locally)
Time: ~10–30 minutes (depends on CPU)

Phase 2: Every query (ongoing)
User: "What is the company revenue?"
   ↓ (local, instant)
HuggingFace embeds the question → 1 vector
   ↓ (local, instant)
ChromaDB compares question vector against 500,000 stored vectors
   ↓
Top matching chunks found
   ↓
Send question + matching chunks ────→  Anthropic Claude generates answer
                                        ↓
Display answer     ←────────────────  Return answer

Cost per query: $0 (embedding) + ~$0.01 (Anthropic LLM) = ~1 cent

What's sent to Anthropic	What's local
Loading	Nothing — all local	PDFs, HuggingFace embeddings, vectors in ChromaDB
Querying	Question + matched chunks → get answer	Embedding, vector similarity search in ChromaDB


## ChromaDB Storage Options

Currently ChromaDB uses persistent storage (persist_directory="./chroma_db"), which reads from SQLite files on disk.

**Option 1: Pure in-memory (no disk at all)**
Remove persist_directory — ChromaDB runs entirely in RAM. You'd lose persistence across restarts (must re-embed every time, but with HuggingFace local embeddings this is free — just takes time).

**Option 2: Load from disk into memory on startup (best of both worlds)**
Persist to disk for free restarts, but use an in-memory client at runtime for faster queries. ChromaDB supports this natively via chromadb.Client() (ephemeral) vs chromadb.PersistentClient().





## Architecture

- **LLM**: Anthropic Claude (claude-sonnet-4-20250514) via `langchain-anthropic`
- **Embeddings**: HuggingFace all-MiniLM-L6-v2 (runs locally, FREE — no API cost)
- **Vector Store**: ChromaDB (persistent, local SQLite)
- **SQL**: SQLite via LangChain SQLDatabaseToolkit
- **Frontend**: React + Vite (port 5174)
- **Backend**: FastAPI (port 8001)

## Supported Models

Set `MODEL_NAME` in your `.env` file to switch models:

**Flagship (Claude 4 family — up to 64k output tokens):**

| Model | Description |
|---|---|
| `claude-sonnet-4-20250514` | Best balance of speed, cost, and intelligence **(recommended)** |
| `claude-opus-4-20250514` | Most capable for complex reasoning (higher-tier plan) |
| `claude-haiku-4-5-20251001` | Fast and affordable, great for simple questions |

**Legacy (Claude 3.5 family — up to 8k output tokens):**

| Model | Description |
|---|---|
| `claude-3-5-sonnet-20241022` | Previous generation Sonnet, solid all-rounder |
| `claude-3-5-haiku-20241022` | Previous generation Haiku, cheapest option |

**Note:** `claude-3-opus-20240229` is **not compatible** — it has limited tool-calling support and may fail with the agent framework.