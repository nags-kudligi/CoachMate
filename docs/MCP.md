# CoachMate MCP Server

CoachMate exposes a **Model Context Protocol (MCP)** server that any
MCP-compatible client can connect to and dynamically discover and call tools.

## Transport

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/mcp/sse` | `GET` | SSE stream — client connects here to establish session |
| `/api/mcp/messages` | `POST` | JSON-RPC message handler — client POSTs tool calls here |

The server uses `mcp>=1.0.0` with `SseServerTransport`.

### Internal MCP client (chat flow)

CoachMate's own chat API is an **MCP client**. `CoachMateMCPClient` (`app/services/mcp_client.py`)
connects via the official MCP SDK (`ClientSession.initialize`, `list_tools`, `call_tool`) using
in-memory transport to the same server instance. External tools (Claude Desktop, MCP Inspector)
use the SSE endpoints above — both paths execute identical tool handlers.

Chat routes using MCP:
- `POST /api/chat/message` — `MCPOrchestrator` selects tools per [SKILLS.md](SKILLS.md)
- `POST /api/chat/generate-question` — `call_tool("generate_question")`
- `POST /api/chat/evaluate-answer` — `call_tool("evaluate_answer")`

---

## Available Tools (6)

| Tool | Description |
|---|---|
| `retrieve_context` | Semantic search over the company knowledge base (ChromaDB + Gemini embeddings) |
| `save_user_memory` | Persist user preferences, goals, traits, or insights to SQLite memory |
| `get_user_history` | Retrieve a user's full profile — goals, traits, insights, mood |
| `generate_question` | Generate a RAG-grounded behavioral interview question for a company |
| `evaluate_answer` | STAR-framework evaluation of a candidate answer with per-component scores |
| `company_research` | Real-time company insights (news, hiring trends, culture signals) |

---

## Verify tools are live (curl)

With the backend running at `http://127.0.0.1:8000`:

```bash
# 1. Check health — confirms MCP server is operational and lists tool names
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

Expected output (excerpt):

```json
{
  "mcp": {
    "sse_endpoint": "/api/mcp/sse",
    "messages_endpoint": "/api/mcp/messages",
    "tools": [
      "retrieve_context",
      "save_user_memory",
      "get_user_history",
      "generate_question",
      "evaluate_answer",
      "company_research"
    ]
  }
}
```

---

## Connect with MCP Inspector

[MCP Inspector](https://github.com/modelcontextprotocol/inspector) is the
official browser-based tool for testing MCP servers.

```bash
# Install once
npm install -g @modelcontextprotocol/inspector

# Run against CoachMate (backend must be running)
mcp-inspector http://127.0.0.1:8000/api/mcp/sse
```

Open `http://localhost:5173` in your browser. You will see:

1. **Tools tab** — all 6 tools listed with their input schemas
2. **Call a tool** — click any tool, fill in the JSON arguments, click Run

---

## Connect from Claude Desktop

Add this to your `claude_desktop_config.json`
(`~/Library/Application Support/Claude/` on macOS,
`%APPDATA%\Claude\` on Windows):

```json
{
  "mcpServers": {
    "coachmate": {
      "url": "http://127.0.0.1:8000/api/mcp/sse"
    }
  }
}
```

Restart Claude Desktop. CoachMate tools will appear in the tools panel.

---

## Sample JSON-RPC interactions

### List tools

**Request**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list"
}
```

**Response (excerpt)**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "retrieve_context",
        "description": "Retrieve relevant context from the RAG knowledge base using semantic search.",
        "inputSchema": {
          "type": "object",
          "properties": {
            "query": { "type": "string" },
            "max_results": { "type": "integer" }
          },
          "required": ["query"]
        }
      }
    ]
  }
}
```

---

### Call `retrieve_context`

**Request**
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "retrieve_context",
    "arguments": {
      "query": "Google leadership principles behavioral interview",
      "max_results": 3
    }
  }
}
```

**Response**
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "{\"success\": true, \"results\": [{\"content\": \"...\", \"filename\": \"google_values.pdf\", \"similarity_score\": 0.87}]}"
      }
    ]
  }
}
```

---

### Call `generate_question`

**Request**
```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "generate_question",
    "arguments": {
      "company": "Google",
      "user_id": "user_123",
      "question_index": 1
    }
  }
}
```

**Response**
```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "{\"question\": \"Tell me about a time you drove alignment across teams...\", \"company\": \"Google\", \"question_index\": 1}"
      }
    ]
  }
}
```

---

### Call `evaluate_answer`

**Request**
```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "method": "tools/call",
  "params": {
    "name": "evaluate_answer",
    "arguments": {
      "answer": "In my previous role I led a migration project. The situation was...",
      "question": "Tell me about a time you led a cross-functional initiative.",
      "question_type": "leadership"
    }
  }
}
```

**Response**
```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "{\"overall_score\": 3.75, \"feedback\": \"Strong situation and action...\", \"evaluation\": {\"situation\": {\"score\": 4}, \"task\": {\"score\": 3}, \"action\": {\"score\": 4}, \"result\": {\"score\": 3.5}}}"
      }
    ]
  }
}
```

---

## Architecture note

The MCP server shares the same `RAGPipeline` and `MemoryManager` singletons
as the FastAPI app — injected at startup via `init_mcp_server()` in `main.py`.
This means tool calls through MCP read from and write to the same ChromaDB
and SQLite databases as the REST API and the React frontend.
