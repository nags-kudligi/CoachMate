# CoachMate — Behavioral Interview Coach

An AI-powered interview coaching application for behavioral interview prep at top tech companies. It combines company-specific question generation, LLM-backed STAR evaluation, resume-grounded questions, and a backend built on RAG and MCP.

---

## What the app does

The React UI runs a **5-question practice session**:

1. Pick a target company (Google, Amazon, Microsoft, Apple, Meta, Netflix, Tesla).
2. **Upload a resume** (required to start) — PDF, DOCX, or TXT.
3. Answer behavioral questions; optional **voice assist** (TTS + browser dictation).
4. **Submit** for per-question feedback and score, or **Skip** (skipped questions are not scored).
5. View a **session score** (average of answered questions) plus consolidated feedback.

Resume-grounded questions quote or reference details from the candidate's uploaded resume. Evaluation scores answers against the **company's leadership values / interview rubric** (uploaded docs or built-in presets), not STAR structure alone.

---

## Architecture

```
React UI (localhost:3000)
      │
      ▼
FastAPI — app.main:app (localhost:8000)
      │
      ├── /api/chat/generate-question
      │       └── ResumeRAGPipeline (resume path) → Gemini → Claude → extractive fallback → MCP
      │
      ├── /api/chat/evaluate-answer
      │       └── MCP heuristic (draft) → Gemini eval → Claude eval (full score + feedback)
      │
      ├── /api/chat/message
      │       └── MCPOrchestrator → MCP client → MCP server
      │
      ├── MCP Client (CoachMateMCPClient)
      │       │  initialize → list_tools → call_tool
      │       ▼
      ├── MCP Server                  tools + SSE for external clients
      │       ├── retrieve_context / generate_question / evaluate_answer …
      │       └── tool handlers (RAG, MemoryManager, AnswerEvaluator)
      │
      ├── RAG
      │       ├── RAGPipeline              company knowledge (ChromaDB)
      │       └── ResumeRAGPipeline        per-user resumes (separate collection)
      │
      └── MemoryManager                    SQLite — chat history and sessions
```

**MCP client→server flow:** Chat endpoints use `CoachMateMCPClient`, which runs the official MCP protocol (`ClientSession.initialize`, `list_tools`, `call_tool`) over an in-memory transport. External clients connect via `/api/mcp/sse` and `/api/mcp/messages`.

Entry point: **`backend/app/main.py`** — run with `uvicorn app.main:app`.

---

## Project structure

```
CoachMate/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── api/routes/          # chat, documents, resume, mcp_routes
│   │   ├── services/
│   │   │   ├── agent/           # InterviewCoachAgent, CoachingAgent, tools, planners
│   │   │   ├── rag/             # RAGPipeline, ResumeRAGPipeline, vector store
│   │   │   ├── evaluation/      # format_feedback.py — markdown for UI
│   │   │   ├── interview/       # AnswerEvaluator (rule-based STAR heuristic)
│   │   │   ├── mcp_server.py    # MCP tool definitions (server)
│   │   │   ├── mcp_client.py    # MCP client (list_tools / call_tool)
│   │   │   ├── mcp_orchestrator.py
│   │   │   ├── gemini_service.py / claude_service.py / openai_service.py
│   │   │   └── memory/          # SQLite-backed MemoryManager
│   │   └── core/config.py       # Settings and env vars
│   ├── evaluation/
│   │   ├── ground_truth.json    # STAR evaluation test cases
│   │   └── run_evaluation.py    # Pass/fail harness
│   ├── tests/                   # pytest — RAG, MCP, resume ingest, evaluation
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── App.tsx              # Practice session UI
│       ├── components/FeedbackPanel.tsx
│       ├── services/api.ts      # chat, resume, health APIs
│       └── utils/feedbackParser.ts
└── docs/
    ├── MCP.md                   # MCP setup, curl examples, Inspector guide
    └── SKILLS.md                # Tool-selection guidance for MCP orchestrator
```

---

## Tech stack

### Backend
- **Framework**: FastAPI, Uvicorn
- **LLMs**: Google Gemini (primary for embeddings + resume questions + eval), Anthropic Claude (fallback for questions and **full** answer evaluation), OpenAI (backup)
- **RAG**: LangChain + ChromaDB (`0.4.15`), Gemini embeddings (`models/gemini-embedding-001`)
  - `behavioral_coaching_gemini` — company knowledge base (`RAGPipeline`)
  - `company_knowledge_gemini` — secondary company store (`ResumeRAGPipeline`)
  - `user_resumes_gemini` — per-user resume chunks
- **MCP**: `mcp>=1.0.0` — in-process client→server in chat flow; SSE for external clients ([docs/MCP.md](docs/MCP.md))
- **Persistence**: SQLite (`MemoryManager`), Chroma on disk, resume files in `./data/uploads`

### Frontend
- **Framework**: React 18 + TypeScript
- **HTTP**: Axios — base URL from `REACT_APP_API_URL` or `http://127.0.0.1:8000`
- **UI**: Custom CSS, Lucide icons, `FeedbackPanel` (markdown feedback), Web Speech dictation + TTS

---

## Quick start

### Prerequisites
- Python **3.11+**
- Node.js **16+**
- API keys: `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `SECRET_KEY`

> **Tip:** Answer evaluation works best with a working **Anthropic** key. If Gemini fails (model 404 / quota), Claude provides the full score and feedback. Set `CLAUDE_MODEL` to a model your account supports (e.g. `claude-sonnet-4-20250514`).

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `backend/.env`:

```env
GEMINI_API_KEY=your_gemini_key
ANTHROPIC_API_KEY=your_anthropic_key
OPENAI_API_KEY=your_openai_key
SECRET_KEY=your_long_random_secret

# Optional — recommended if gemini-1.5-flash 404s on your account
# GEMINI_MODEL=gemini-2.0-flash
# GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
# CLAUDE_MODEL=claude-sonnet-4-20250514
# CHROMA_PERSIST_DIRECTORY=./data/chroma
# UPLOAD_DIR=./data/uploads
```

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- MCP: `http://127.0.0.1:8000/api/mcp/sse`

### Frontend

```bash
cd frontend
npm install
npm start        # http://localhost:3000
```

---

## API surface

| Prefix | Purpose |
|--------|---------|
| `/api/chat` | `POST /generate-question`, `/evaluate-answer`, `/message`; `GET /history/{user_id}` |
| `/api/mcp` | `GET /sse`, `POST /messages` — see [docs/MCP.md](docs/MCP.md) |
| `/api/documents` | Upload, list, search, clear company knowledge documents |
| `/api/resume` | Upload, check, delete, stats, `GET /indexed-users` |
| `/api/query` | Direct RAG query (`POST`) |
| `/api/stats` | RAG counts, agent tools, MCP status (`GET`) |
| `/health` | Service and MCP tool health (`GET`) |

---

## Question generation flow

Used by `POST /api/chat/generate-question` (React practice session).

| Step | Path | LLM? |
|------|------|------|
| 1 | **ResumeRAGPipeline** — vector-retrieve resume chunks, prompt with company context | Gemini → Claude |
| 2 | **Extractive fallback** — quote resume text in a template question | No |
| 3 | **MCP `generate_question`** — RAG keyword search + template, or curated question bank | No |

When a resume is uploaded, **all five session questions** use the resume path (not just the first two). `previous_questions` is sent to avoid repeats within a session.

Resume ingest: extract text → section-aware pre-split → chunk (500 chars) → **Gemini embeddings** → Chroma `user_resumes_gemini`. Original file also saved under `./data/uploads/{user_id}_{uuid}.ext`.

---

## Answer evaluation flow

Used by `POST /api/chat/evaluate-answer`.

| Step | What runs | Sets final score? |
|------|-----------|-------------------|
| 0 | Answer too short / placeholder (`< 12` chars or `< 3` words) | Fixed **0/10** |
| 1 | MCP `evaluate_answer` → `AnswerEvaluator` (keyword STAR heuristic) | Draft only |
| 2 | **Gemini** `evaluate_answer` with company-values rubric | **Yes** (overwrites draft) |
| 3 | If Gemini fails → **Claude** `evaluate_answer` (same rubric) | **Yes** (full score, STAR, feedback) |
| 4 | If both LLMs fail | Heuristic score only (typically low) |

Company rubric source: RAG retrieval from uploaded company docs, or **built-in presets** for Google, Amazon, Microsoft, etc. (`_default_company_values_context`).

Response metadata includes `evaluation_source`: `no_substantive_answer`, `gemini_evaluation`, `claude_evaluation`, or `mcp_evaluate_answer`. Check `tools_used` in the API response for debugging.

---

## MCP-driven chat flow (`/api/chat/message`)

| Intent | MCP tools called |
|--------|------------------|
| Interview / company prep | `company_research`, `retrieve_context` |
| Practice / new question | `generate_question` |
| Answer feedback | `evaluate_answer` |
| Resume / profile | `get_user_history` |
| Default coaching | `get_user_history` + `retrieve_context` |

Routing: `MCPOrchestrator` + [docs/SKILLS.md](docs/SKILLS.md).

---

## RAG collections

| Collection | Purpose | Embeddings |
|------------|---------|------------|
| `behavioral_coaching_gemini` | Company values and interview guides | `models/gemini-embedding-001` |
| `company_knowledge_gemini` | Company knowledge (ResumeRAGPipeline) | `models/gemini-embedding-001` |
| `user_resumes_gemini` | Per-user resumes (section-aware chunking) | `models/gemini-embedding-001` |

Upload company documents: `POST /api/documents/upload`  
Upload a resume: `POST /api/resume/upload?user_id=...`

If the vector store is empty, `RAGPipeline` falls back to keyword search over files in `./data/uploads`.

---

## MCP tools

| Tool | Description |
|------|-------------|
| `retrieve_context` | Semantic search over the company knowledge base |
| `save_user_memory` | Persist preferences, goals, traits |
| `get_user_history` | Fetch user profile and activity |
| `generate_question` | RAG-grounded or curated behavioral question |
| `evaluate_answer` | Rule-based STAR heuristic (used as draft before LLM enrichment) |
| `company_research` | Real-time company insights |

Quick check:

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool | grep -A 10 '"mcp"'
```

Full setup: [docs/MCP.md](docs/MCP.md)

---

## Tests

```bash
cd backend
source venv/bin/activate
pip install pytest pytest-asyncio
pytest tests/ -v
```

21 tests covering RAG query, resume ingest, MCP server tools, MCP client protocol round-trip, and the evaluation harness.

### Evaluation harness

Compares the rule-based STAR evaluator against `evaluation/ground_truth.json`:

```bash
cd backend
source venv/bin/activate
python -m evaluation.run_evaluation --verbose
```

---

## Troubleshooting

| Issue | What to check |
|-------|----------------|
| **422 / startup errors** | All required env vars in `backend/.env` |
| **Cannot reach API** | Backend running; `REACT_APP_API_URL` matches Uvicorn host/port |
| **Resume not showing in UI** | `user_id` in browser localStorage must match uploaded resume; try refresh or re-upload |
| **Low scores (~3/10) on good answers** | Confirm `tools_used` includes `claude_evaluation` or `gemini_evaluation`; heuristic-only means LLMs failed |
| **Gemini 404 on `gemini-1.5-flash`** | Set `GEMINI_MODEL=gemini-2.0-flash` (or another model your key supports) |
| **Claude credit / auth errors** | Anthropic billing and `ANTHROPIC_API_KEY`; restart Uvicorn after `.env` changes |
| **Questions work, eval doesn't** | Questions can use extractive (no LLM) fallback; eval needs Gemini or Claude for fair scores |
| **Empty / skipped answers** | Non-substantive text returns **0/10** by design; skipped questions are excluded from session average |

---

## Author

Nagashree Kudligi Nagaraja
