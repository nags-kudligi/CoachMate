# CoachMate — Behavioral Interview Coach

An AI-powered interview coaching application for behavioral interview prep at top tech companies. It combines company-specific question generation, STAR-method evaluation, resume-grounded questions, and a backend built on RAG and MCP.

---

## Architecture

```
React UI (localhost:3000)
      │
      ▼
FastAPI — app.main:app (localhost:8000)
      │
      ├── MCP Client (CoachMateMCPClient)
      │       │  initialize → list_tools → call_tool
      │       ▼
      ├── MCP Server                  tools + SSE for external clients
      │       ├── retrieve_context / generate_question / evaluate_answer …
      │       └── InterviewCoachAgent + RAG + MemoryManager (tool handlers)
      │
      ├── MCPOrchestrator             /api/chat/message tool routing (SKILLS.md)
      │
      ├── RAG
      │       ├── RAGPipeline           company knowledge base (ChromaDB)
      │       └── ResumeRAGPipeline     per-user resumes (separate collection)
      │
      └── MemoryManager               SQLite — chat history and sessions
```

**MCP client→server flow:** Chat endpoints do not call agent Python handlers directly. They use `CoachMateMCPClient`, which runs the official MCP protocol (`ClientSession.initialize`, `list_tools`, `call_tool`) over an in-memory transport to the same MCP server that external clients reach via `/api/mcp/sse`.

Entry point: **`backend/app/main.py`** — run with `uvicorn app.main:app`.

---

## Project structure

```
CoachMate/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── api/routes/          # HTTP route handlers
│   │   ├── services/
│   │   │   ├── agent/           # InterviewCoachAgent, CoachingAgent, tools, planners
│   │   │   ├── rag/             # RAGPipeline, ResumeRAGPipeline, vector store
│   │   │   ├── mcp_server.py    # MCP tool definitions (server)
│   │   │   ├── mcp_client.py    # MCP client (list_tools / call_tool)
│   │   │   ├── mcp_orchestrator.py
│   │   │   └── memory/          # SQLite-backed MemoryManager
│   │   └── core/config.py       # Settings and env vars
│   ├── evaluation/
│   │   ├── ground_truth.json    # STAR evaluation test cases
│   │   └── run_evaluation.py    # Pass/fail harness
│   ├── tests/                   # pytest — RAG, MCP client, evaluation
│   └── requirements.txt
├── frontend/
│   └── src/                     # React 18 + TypeScript UI
└── docs/
    ├── MCP.md                   # MCP setup, curl examples, Inspector guide
    └── SKILLS.md                # Tool-selection guidance for MCP orchestrator
```

---

## Tech stack

### Backend
- **Framework**: FastAPI, Uvicorn
- **LLMs**: Google Gemini (primary), Anthropic Claude (fallback), OpenAI (backup) — configured in `app/core/config.py`
- **RAG**: LangChain + ChromaDB (`0.4.15`), Gemini embeddings (`models/gemini-embedding-001`)
  - `behavioral_coaching_gemini` — company knowledge base
  - `user_resumes_gemini` — per-user resumes
- **MCP**: `mcp>=1.0.0` — client→server round-trip in chat flow; SSE for external clients ([docs/MCP.md](docs/MCP.md))
- **Agents**: `MCPOrchestrator` + `InterviewCoachAgent` + `CoachingAgent`
- **Persistence**: SQLite (`MemoryManager`), Chroma on disk

### Frontend
- **Framework**: React 18 + TypeScript
- **HTTP**: Axios — base URL from `REACT_APP_API_URL` or `http://127.0.0.1:8000`
- **UI**: Custom CSS, Lucide icons, speech dictation and TTS for practice sessions

---

## Quick start

### Prerequisites
- Python **3.11+**
- Node.js **16+**
- API keys for Gemini, Anthropic, and OpenAI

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

# Optional
# GEMINI_MODEL=gemini-1.5-flash
# GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
# CLAUDE_MODEL=claude-3-sonnet-20240229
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
| `/api/resume` | Upload, check, delete user resume |
| `/api/query` | Direct RAG query (`POST`) |
| `/api/stats` | RAG counts, agent tools, MCP status (`GET`) |
| `/health` | Service and MCP tool health (`GET`) |

---

## MCP-driven chat flow

| Endpoint | MCP path |
|----------|----------|
| `POST /api/chat/message` | `MCPOrchestrator` → `list_tools()` → `call_tool()` per [docs/SKILLS.md](docs/SKILLS.md) |
| `POST /api/chat/generate-question` | `call_tool("generate_question")` when no resume chunks; otherwise `ResumeRAGPipeline` for all session questions |
| `POST /api/chat/evaluate-answer` | `call_tool("evaluate_answer")` + Gemini company-fit enrichment (Claude fallback if Gemini fails) |

Intent routing (keyword planner with safe fallback):

| Intent | MCP tools called |
|--------|------------------|
| Interview / company prep | `company_research`, `retrieve_context` |
| Practice / new question | `generate_question` |
| Answer feedback | `evaluate_answer` |
| Resume / profile | `get_user_history` |
| Default coaching | `get_user_history` + `retrieve_context` |

The React UI uses `/api/chat/generate-question` and `/api/chat/evaluate-answer` for the 5-question practice flow. A **resume is required to start** a session; when one is uploaded, **all five questions** are resume-grounded (via `ResumeRAGPipeline`), not just the first two.

---

## RAG collections

| Collection | Purpose | Embeddings |
|------------|---------|------------|
| `behavioral_coaching_gemini` | Company values and interview guides | `models/gemini-embedding-001` |
| `user_resumes_gemini` | Per-user resumes (section-aware chunking) | `models/gemini-embedding-001` |

Upload company documents: `POST /api/documents/upload`  
Upload a resume: `POST /api/resume/upload`

If the vector store is empty, `RAGPipeline` falls back to keyword search over uploaded files.

---

## MCP tools

| Tool | Description |
|------|-------------|
| `retrieve_context` | Semantic search over the company knowledge base |
| `save_user_memory` | Persist preferences, goals, traits |
| `get_user_history` | Fetch user profile and activity |
| `generate_question` | RAG-grounded behavioral question |
| `evaluate_answer` | STAR-framework answer evaluation |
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

21 tests covering RAG query, resume ingest, MCP server tools, **MCP client protocol round-trip**, and the evaluation harness.

### Evaluation harness

Compares the rule-based STAR evaluator against `evaluation/ground_truth.json` (8 cases, tolerance bands + relative ordering):

```bash
cd backend
source venv/bin/activate
python -m evaluation.run_evaluation --verbose
```

---

## Troubleshooting

- **422 / startup errors** — ensure all required env vars are set in `backend/.env`
- **Cannot reach API** — confirm the backend is running and `REACT_APP_API_URL` matches
- **Port in use** — change the Uvicorn port and update `REACT_APP_API_URL`
- **Gemini quota errors** — question generation falls back to Claude, then OpenAI; answer evaluation enrichment falls back to Claude only (rule-based STAR scoring via MCP always runs first)

---

## Author

Nagashree Kudligi Nagaraja
