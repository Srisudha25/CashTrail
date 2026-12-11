# CashTrail 💸

A personal finance assistant for the FinTeach hackathon. Upload a bank statement to see where the money
went, check every transaction's risk score, plan a budget around what you refuse to give up, and plan
debt payoff, with **Kat** 🐾, a chat assistant who stays in the sidebar for the whole session.

> Planning estimates to build understanding, not financial advice.

## Run it

```bash
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
# open .env and paste your GROQ_API_KEY (or use OPENAI_API_KEY instead)
streamlit run cashtrail_app.py
python -m pytest -q             # all tests, no API key needed
```

## How the app works

1. **Upload** a statement (CSV, Excel, JSON). The engine cleans merchants, categorises, and scores every
   transaction with IQR + Isolation Forest + rules.
2. **Plan a budget** builds a budget straight away (conservative income, essentials and debt payments
   first, then the emergency buffer, then the goal). No chat is needed.
3. **Kat** (sidebar, always there, even before an upload) lets you change the plan in plain words:

| You say | Kat does (tool) |
|---|---|
| "where did my money go?" | `get_report` |
| "anything sus?" | `get_anomalies` |
| "why is shopping so high?" | `explain_insight` |
| "can I afford my goal?" | `get_budget` |
| "don't touch food", "you can cut Swiggy", "protect travel till March" | `update_preferences` (protected vs flexible, temporary vs permanent) |
| "got a ₹5k salary hike", "income down 8k" | `update_preferences` (income change) |
| "save 50k for a bike by June" | `add_financial_goal` |
| "make it 18 months", "ok, extend the timeline" | `propose_budget_change` |
| "₹45k credit card at 42%, min 2,250" / "paid off my gold loan" | `add_debt` / `remove_debt` |
| "which debt first?" | `get_debt_plan` |

4. Every change is a **preview**: the budget opens with Kat's preview beside the table, and changed rows
   are highlighted. **Only the Confirm button saves.** Kat can't press it, and an infeasible plan can't be
   confirmed. Previews stack: "protect food and shopping" → infeasible → "ok extend to 13 months" keeps
   both protections.
5. Every insight, budget change and payoff plan comes with a one-line **"Why it matters"** (the FinTeach link).

## Files

| File | Owner | What |
|---|---|---|
| `cashtrail_app.py` | 1 | Streamlit app; ends every run with `finish()` so Kat is always there |
| `cashtrail_engine.py`, `cashtrail_india.py` | 1 | Parsing, categories, risk scores, India features |
| `cashtrail_budget.py` | 2 | Deterministic budget engine (`propose_change`, `confirm_change`) |
| `cashtrail_budget_ui.py` | 2/4 | Budget screen; Kat's preview beside the table, highlighted rows |
| `cashtrail_debt.py`, `cashtrail_debt_ui.py`, `cashtrail_debt_tools.py` | 3 | Debt payoff maths, screen, chat tools |
| `cashtrail_db.py`, `cashtrail_state.py` | 3 | SQLite storage and session state |
| `cashtrail_gateway.py` | 3 | **The only file that talks to OpenAI**: masking, logging, friendly errors |
| `cashtrail_tools.py` | 3 | Strict Pydantic argument schemas |
| `cashtrail_chat.py` | 4 | **Kat**: system prompt, tools, chat loop, confirm logic, cost |
| `cashtrail_kat_ui.py` | 4 | Kat's sidebar panel, Confirm/Discard buttons |
| `kat_eval.py` | 4 | 30-message tool-choice test + live multi-turn test (real API) |
| `kat_fake_llm.py` | 4 | Scripted stand-in for OpenAI, used by tests only |

## Security

- Every LLM call goes through `cashtrail_gateway.chat_completion()`. It works with Groq (default) or OpenAI:
  `GROQ_API_KEY` in `.env` → Groq; otherwise `OPENAI_API_KEY` → OpenAI. A test fails if any other file imports `openai`.
- Masked before sending: UPI IDs, phone, email, card, account, Aadhaar, PAN and IFSC numbers, and the
  names of people you pay. **Still sent:** your messages, category totals, merchant names and amounts.
  Say "masked", never "anonymised".
- Tool arguments are validated with Pydantic (extra fields rejected, so the model can't pick a user ID).
  The user ID comes from the session. Statement text is treated as untrusted data.
- Previews never save. Only UI buttons call `confirm_budget_proposal()` / `confirm_debt_changes()`.
- Every payload is logged locally (`logs/`, gitignored). "Delete my data" removes the database rows and the log.
- Don't claim "fully secure" or "bank-grade". Roadmap: HTTPS, OTP login, encryption at rest, DPDP Act,
  zero-retention API, Account Aggregator instead of uploads.

## API limits and cost

| Limit | Value | Where |
|---|---|---|
| Tool rounds per message | 5 | `MAX_TOOL_ROUNDS` |
| History sent | last 12 messages | `HISTORY_TURNS` |
| Reply length | 500 tokens | `KAT_MAX_REPLY_TOKENS` in `.env` |
| Messages per session | 40 | `KAT_MAX_MESSAGES_PER_SESSION` in `.env` |
| Timeout / retries | 30 s / 1 retry | `cashtrail_gateway.py` |

A typical Kat message is two API calls of about 5,000 input and 200 output tokens in total.

| Provider · model | Price per 1M tokens (in / out) | Per message | 30-message eval |
|---|---|---|---|
| Groq · `openai/gpt-oss-120b` (default) | $0.15 / $0.60 | ~$0.001 | ~$0.03 |
| OpenAI · `gpt-4o-mini` | $0.15 / $0.60 | ~$0.001 | ~$0.03 |

Prices checked Dec 2026; set `KAT_PRICE_INPUT_PER_M` / `KAT_PRICE_OUTPUT_PER_M` in `.env` to match your model.
Kat's panel shows live usage, and `kat_eval.py` prints the cost.

**Groq free tier:** limits are per model (`llama-3.3-70b-versatile` is no longer offered; check which models your
key can use with `client.models.list()`). Expect only a few Kat messages a minute on the free tier. `kat_eval.py` pauses 25 s between messages on Groq
(about 15 minutes for all 30). If you hit the limit, Kat says "wait a minute". Check console.groq.com → Settings → Limits.

## Testing Kat

```bash
python -m pytest -q                 # 100+ tests incl. Kat's multi-turn flow and the Streamlit UI (no API)
python kat_eval.py                  # live: how often Kat picks the right tool (30 messages)
python kat_eval.py --multi          # live: protect -> infeasible -> tradeoff -> confirm
```

## Caveats

- Risk weights and cutoffs are defaults, not tuned. A high score means "worth a look", not "wrong".
- Keyword categorisation misses unfamiliar merchants. Isolation Forest is skipped under 30 transactions.
- Debt interest is APR/12 charged monthly; cards charging daily will be slightly higher.
- One local user per install (login is future work).
