# CoachMate MCP Skills

Tool guidance for the MCP agent orchestrator. The planner reads this file to select
which MCP tool to call for a given user intent.

## Available MCP tools

| Tool | When to use |
|------|-------------|
| `generate_question` | User wants a behavioral interview question for a company |
| `evaluate_answer` | User submitted an answer and wants STAR feedback |
| `retrieve_context` | Ground a response in company knowledge-base documents |
| `company_research` | User asks about company news, culture, hiring, or products |
| `get_user_history` | Personalise coaching using stored preferences, goals, traits |
| `save_user_memory` | User shares a preference, goal, trait, or insight to remember |

## Selection rules

1. **Interview practice** — `generate_question` when the message mentions practice, mock, or a new question.
2. **Answer feedback** — `evaluate_answer` when the message contains an answer to evaluate or asks for STAR feedback.
3. **Company prep** — `company_research` when the user names a company and asks how to prepare.
4. **Knowledge lookup** — `retrieve_context` for values, rubrics, or interview guides from uploaded docs.
5. **Resume / profile** — `get_user_history` when the user mentions resume, CV, or background.
6. **Coaching memory** — `save_user_memory` when the user states a goal, preference, or trait to remember.
7. **Default coaching** — `get_user_history` then `retrieve_context` for general coaching messages.

## Argument hints

- `company` — target employer (Google, Amazon, Meta, …)
- `user_id` — required for session-scoped tools
- `question_index` — slot 1–5 in a practice session
- `answer` / `question` — required for `evaluate_answer`
