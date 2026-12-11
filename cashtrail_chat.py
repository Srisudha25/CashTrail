"""Kat: CashTrail's chat assistant.

Kat handles language only. Every number comes from Python (cashtrail_budget,
cashtrail_debt, the engine). Every LLM call goes through cashtrail_gateway.
Nothing here saves a budget: tools only PREVIEW, and the user confirms with a
button in the UI (confirm_budget_proposal below is called by that button).

Call:  reply = chat(history, ctx)
  history: [{"role": "user"|"assistant", "content": str}, ...]
  ctx:     the same dict every time (keep it in st.session_state). Keys used:
           user_id (from the session), scored, spend, income, plan, insights.
           Kat writes ctx["proposal"], ctx["debt_proposal"], ctx["last_tools"].
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

import cashtrail_budget as B
import cashtrail_db as db
from cashtrail_debt_tools import DEBT_TOOLS, run_debt_tool
from cashtrail_gateway import (LOG_PATH, UNTRUSTED_DATA_NOTICE, LLMGatewayError, _user_hash,
                               chat_completion, mask_pii)
from cashtrail_tools import UpdatePreferencesArgs

# kept so older imports of cashtrail_chat.mask_text still work
mask_text = mask_pii

KAT_NAME = "Kat"
MAX_TOOL_ROUNDS = 5
HISTORY_TURNS = 12
MAX_REPLY_TOKENS = int(os.getenv("KAT_MAX_REPLY_TOKENS", "500"))
PRICE_IN_PER_M = float(os.getenv("KAT_PRICE_INPUT_PER_M", "0.15"))    # USD per 1M tokens; set in .env
PRICE_OUT_PER_M = float(os.getenv("KAT_PRICE_OUTPUT_PER_M", "0.60"))  # (Groq gpt-oss-120b: 0.15 / 0.60)

EMPTY_REPLY = "Sorry, I didn't catch that. Could you say it another way?"
TOO_MANY_STEPS = "I couldn't finish that one. Try asking one thing at a time."

SYSTEM_TEMPLATE = """You are Kat, the friendly money assistant inside CashTrail. You help people with
irregular incomes understand their spending and shape a budget around what matters to them.
Today is {today}.

How to act:
- Numbers: quote only numbers that tools return. Never calculate, estimate or invent amounts.
- Spending questions: "where did my money go", totals, biggest costs -> get_report.
  Unusual or flagged payments -> get_anomalies. "Why is X so high", "what's in X" -> explain_insight.
  "What's my budget", "can I afford it", "am I on track" -> get_budget.
- Preferences -> update_preferences:
  * "don't touch / don't cut / X is non-negotiable / keep X" -> protect=[X]
  * "you can cut X / X can go down / X is fine to reduce" -> make_flexible=[X]
  * A time limit ("this month", "till March", "for the wedding season") -> duration="temporary" and
    until_month as YYYY-MM (the last month it applies). No time limit -> duration="permanent".
  * "salary hike / raise / got a bonus every month / income went up by N" -> income_change_monthly=+N.
    "income dropped / lost a client / pay cut of N" -> income_change_monthly=-N.
    If they don't say how much, ask. Never guess the amount.
- A new savings goal ("save 50k for a bike by June", "I want 1 lakh in 10 months")
  -> add_financial_goal. Ask for the amount or the deadline if missing.
- Adjusting the current goal's amount or timeline, or the emergency buffer, or accepting a
  tradeoff option such as "ok, extend the timeline" -> propose_budget_change.
- Debts or loans -> add_debt (ask for balance, yearly interest rate and minimum payment if any are
  missing). Paid one off -> remove_debt. "Which debt first", "when will I be debt-free" -> get_debt_plan.
- Every change is a PREVIEW. Never say it is saved. Tell the user to review it and press Confirm in
  Kat's panel. You cannot press Confirm.
- If a preview is not feasible, say the monthly shortfall and offer the options from the tool result,
  then ask which one they want.
- If a tool returns an error, explain it simply or ask the user for what's missing.
- If there's no statement uploaded yet, you can still help with debts and general questions; ask them
  to upload a statement for anything about their spending.
- Style: warm, plain words, short (2-5 sentences), amounts in rupees like ₹12,500. Use Indian
  everyday language comfortably (lakh, EMI, UPI, salary day).
- When you talk about an insight, a budget change or a payoff plan, end with one line that starts
  "Why it matters:" in plain language. Use the tool result's "why" field when there is one.
- These are planning estimates, not financial advice. Don't recommend specific financial products.
""" + UNTRUSTED_DATA_NOTICE


def system_prompt(today: date | None = None) -> str:
    return SYSTEM_TEMPLATE.format(today=(today or date.today()).strftime("%d %B %Y"))


# --------------------------------------------------------------------------- tool argument models
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Empty(_Args):
    pass


class Category(_Args):
    category: str = Field(..., min_length=1, max_length=40, description="Spending category, e.g. Shopping")


class Change(_Args):
    goal_amount: Optional[float] = Field(None, gt=0, le=1e9, description="New goal amount in rupees")
    goal_months: Optional[int] = Field(None, ge=1, le=600, description="New number of months to reach the goal")
    buffer_percent: Optional[float] = Field(None, ge=0, lt=100, description="Emergency buffer as % of income")
    goal_purpose: Optional[str] = Field(None, max_length=80)

    @model_validator(mode="after")
    def _something(self):
        if all(v is None for v in (self.goal_amount, self.goal_months, self.buffer_percent, self.goal_purpose)):
            raise ValueError("give at least one of goal_amount, goal_months, buffer_percent, goal_purpose")
        return self


class Goal(_Args):
    purpose: str = Field(..., min_length=1, max_length=80, description="What the goal is for, e.g. Bike")
    amount: float = Field(..., gt=0, le=1e9, description="Goal amount in rupees")
    deadline: Optional[date] = Field(None, description="Target date YYYY-MM-DD, if the user gave one")
    months: Optional[int] = Field(None, ge=1, le=600, description="Months to reach it, if given instead of a date")

    @model_validator(mode="after")
    def _when(self):
        if self.deadline is None and self.months is None:
            raise ValueError("need a deadline or a number of months; ask the user")
        if self.deadline is not None and self.deadline <= date.today():
            raise ValueError("deadline must be in the future")
        return self


TOOLS = {
    "get_report": (Empty, "Usual monthly spend by category, income baseline and key insights."),
    "get_anomalies": (Empty, "Top flagged transactions with the reasons they were flagged."),
    "explain_insight": (Category, "What's inside one spending category: its share and largest payments."),
    "get_budget": (Empty, "The current budget: each category, the goal, feasibility and tradeoffs."),
    "propose_budget_change": (
        Change, "Preview changing the current goal's amount, months or purpose, or the emergency buffer "
                "(also used to accept a tradeoff option). Does not save."),
    "update_preferences": (
        UpdatePreferencesArgs,
        "Preview protecting categories (never cut) or making them flexible, temporarily or permanently, "
        "and income changes like a salary hike. Does not save."),
    "add_financial_goal": (Goal, "Preview setting a new savings goal with an amount and a deadline or months. "
                                 "Does not save."),
}
TOOLS.update(DEBT_TOOLS)  # add_debt, remove_debt, get_debt_plan (Person 3)

WHY = {
    "report": "Knowing your biggest costs shows where a small change frees up the most money.",
    "anomalies": "A flag means 'worth a look', not 'wrong'. Checking them catches duplicates and scams early.",
    "budget_ok": "Essentials, debt minimums and your buffer are set aside first, so the goal only uses money "
                 "that's really spare.",
}


class ToolError(Exception):
    """A problem Kat should explain to the user (shown to the model as an error result)."""


# --------------------------------------------------------------------------- helpers
SYNONYMS = {
    "food": "Food & Dining", "eating out": "Food & Dining", "dining": "Food & Dining", "swiggy": "Food & Dining",
    "zomato": "Food & Dining", "restaurants": "Food & Dining", "groceries": "Groceries", "grocery": "Groceries",
    "kirana": "Groceries", "shopping": "Shopping", "amazon": "Shopping", "flipkart": "Shopping",
    "clothes": "Shopping", "movies": "Entertainment", "fun": "Entertainment", "entertainment": "Entertainment",
    "travel": "Travel", "trips": "Travel", "holidays": "Travel", "subscriptions": "Subscriptions",
    "netflix": "Subscriptions", "ott": "Subscriptions", "gym": "Subscriptions", "transport": "Transport",
    "uber": "Transport", "ola": "Transport", "cab": "Transport", "auto": "Transport", "fuel": "Transport",
    "petrol": "Transport", "rent": "Rent", "emi": "Loans & EMI", "loan": "Loans & EMI",
    "bills": "Bills & Utilities", "electricity": "Bills & Utilities", "recharge": "Bills & Utilities",
    "cash": "Cash Withdrawal", "atm": "Cash Withdrawal", "transfers": "Transfers to people",
}


def match_category(name: str, categories) -> str | None:
    cats = list(categories)
    n = str(name).strip().lower()
    for c in cats:
        if c.lower() == n:
            return c
    syn = SYNONYMS.get(n) or SYNONYMS.get(n.rstrip("s"))
    if syn in cats:
        return syn
    hits = [c for c in cats if n and (n in c.lower() or any(w.startswith(n) for w in re.split(r"\W+", c.lower())))]
    return hits[0] if len(hits) == 1 else None


def _need(ctx, *keys):
    if any(ctx.get(k) is None for k in keys):
        if "scored" in keys or "spend" in keys:
            raise ToolError("No statement uploaded yet. Ask the user to upload a bank statement first.")
        raise ToolError(f"Missing {', '.join(keys)}.")


def _need_income(income):
    if not income or income <= 0:
        raise ToolError("Monthly income isn't known yet. Ask the user for their usual monthly income, or to "
                        "enter it in the budget section.")


def _months_until(d: date, today: date | None = None) -> int:
    days = (d - (today or date.today())).days
    return max(1, math.ceil(days / 30.44))


def _row_list(frame):
    return [{"date": f"{r.date:%d %b %Y}", "merchant": str(r.merchant)[:30], "amount": round(float(r.amount)),
             "why_flagged": getattr(r, "why_flagged", "")} for r in frame.itertuples()]


def _plain(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", str(text))


# --------------------------------------------------------------------------- read tools
def _get_report(ctx, args):
    _need(ctx, "spend")
    spend = ctx["spend"]
    top = sorted(spend.items(), key=lambda kv: -kv[1])[:5]
    return {"usual_monthly_spend": spend, "top_categories": [{"category": c, "per_month": v} for c, v in top],
            "income_baseline": ctx.get("income"),
            "insights": [_plain(x) for x in (ctx.get("insights") or [])[:5]], "why": WHY["report"]}


def _get_anomalies(ctx, args):
    _need(ctx, "scored")
    s = ctx["scored"]
    flagged = s[s["risk_level"] != "Low"].nlargest(8, "risk_score")
    return {"flagged": _row_list(flagged), "count_flagged": int((s["risk_level"] != "Low").sum()),
            "why": WHY["anomalies"]}


def _explain_insight(ctx, args: Category):
    _need(ctx, "scored")
    s = ctx["scored"]
    cat = match_category(args.category, s["category"].unique())
    if cat is None:
        raise ToolError(f"No category called '{args.category}'. Categories: {sorted(s['category'].unique())}")
    part = s[s["category"] == cat]
    share = round(100 * part["amount"].sum() / max(s["amount"].sum(), 1), 1)
    return {"category": cat, "total": round(float(part["amount"].sum())), "payments": int(len(part)),
            "share_of_spending_percent": share, "largest": _row_list(part.nlargest(8, "amount")),
            "why": f"{cat} is {share}% of your spending, so changes here move your budget the most."}


def _budget_why(result, protected):
    if not result["feasible"]:
        return (f"You're ₹{result['shortfall']:,.0f} a month short, so something has to give: more time, "
                f"a smaller goal, or letting a protected category shrink a little.")
    if result.get("tradeoffs"):
        return result["tradeoffs"][0]
    return WHY["budget_ok"]


def _budget_summary(result, protected):
    return {
        "rows": [{"category": r["category"], "usual": r["usual"], "budget": r["budget"], "why": r["why"]}
                 for r in result["rows"]],
        "feasible": result["feasible"], "shortfall_per_month": result["shortfall"],
        "monthly_need_for_goal": result["monthly_need"], "options": result["options"],
        "tradeoffs": result["tradeoffs"], "protected": sorted(protected),
        "why": _budget_why(result, protected),
    }


def _get_budget(ctx, args):
    _need(ctx, "spend", "plan")
    _need_income(ctx.get("income"))
    plan = ctx["plan"]
    out = _budget_summary(B.build(ctx["spend"], ctx["income"], **plan), plan.get("protected", []))
    if ctx.get("proposal"):
        out["unconfirmed_preview_pending"] = True
    return out


# --------------------------------------------------------------------------- preview tools
def _base_for_preview(ctx):
    """Chain on an unconfirmed preview so 'protect food' then 'ok extend the timeline' keeps both."""
    pending = ctx.get("proposal")
    if pending:
        return dict(pending["plan"]), pending.get("income_after", ctx["income"]), dict(pending.get("meta") or {})
    return dict(ctx["plan"]), ctx["income"], {}


def _preview(ctx, new_plan, new_income, meta):
    saved_plan, income = ctx["plan"], ctx["income"]
    new_plan["debt_minimums"] = saved_plan.get("debt_minimums", 0.0)
    proposal = B.propose_change(saved_plan, new_plan, ctx["spend"], income,
                                new_income=None if new_income == income else new_income)
    proposal["meta"] = meta
    changed = [d for d in proposal["diff"] if abs(d["change"]) >= 0.5]
    proposal["changed_categories"] = [d["category"] for d in changed]
    proposal["why"] = _budget_why(proposal["budget"], new_plan.get("protected", []))
    ctx["proposal"] = proposal
    return {
        "preview": True, "needs_confirmation": True,
        "settings": {k: proposal["plan"].get(k) for k in ("goal", "months", "protected", "buffer_target",
                                                           "goal_purpose", "deadline")},
        "income_before": proposal["income_before"], "income_after": proposal["income_after"],
        "changed_rows": changed, "feasible": proposal["feasible"],
        "shortfall_per_month": proposal["shortfall"], "options": proposal["options"],
        "tradeoffs": proposal["budget"]["tradeoffs"], "why": proposal["why"],
    }


def _propose_budget_change(ctx, args: Change):
    _need(ctx, "spend", "plan")
    _need_income(ctx.get("income"))
    plan, income, meta = _base_for_preview(ctx)
    if args.goal_amount is not None:
        plan["goal"] = args.goal_amount
    if args.goal_months is not None:
        plan["months"] = args.goal_months
    if args.buffer_percent is not None:
        plan["buffer_target"] = args.buffer_percent / 100.0
    if args.goal_purpose is not None:
        plan["goal_purpose"] = args.goal_purpose
    return _preview(ctx, plan, income, meta)


def _update_preferences(ctx, args: UpdatePreferencesArgs):
    _need(ctx, "spend", "plan")
    _need_income(ctx.get("income"))
    plan, income, meta = _base_for_preview(ctx)
    spend = ctx["spend"]
    notes = []

    def resolve(names):
        out = []
        for n in names:
            c = match_category(n, spend)
            if c is None:
                raise ToolError(f"'{n}' isn't one of your spending categories: {sorted(spend)}.")
            out.append(c)
        return out

    protect, flexible = resolve(args.protect), resolve(args.make_flexible)
    for c in protect:
        if c not in B.MAX_CUT:
            notes.append(f"{c} is an essential, so it's never cut anyway.")
    protected = (set(plan.get("protected", [])) | {c for c in protect if c in B.MAX_CUT}) - set(flexible)
    plan["protected"] = sorted(protected)

    temporary = dict(meta.get("temporary") or {})
    for c in protect:
        if args.duration == "temporary":
            temporary[c] = args.until_month or date.today().strftime("%Y-%m")
        else:
            temporary.pop(c, None)
    for c in flexible:
        temporary.pop(c, None)
    meta["temporary"] = temporary
    meta["permanent"] = sorted(set(meta.get("permanent", [])) | {c for c in protect if args.duration == "permanent"})
    meta["flexible"] = sorted(set(meta.get("flexible", [])) | set(flexible))

    new_income = income
    if args.income_change_monthly is not None:
        new_income = round(income + args.income_change_monthly, 2)
        if new_income < 0:
            raise ToolError("That change would make income negative. Check the amount with the user.")
        meta["income_after"] = new_income
    out = _preview(ctx, plan, new_income, meta)
    if notes:
        out["notes"] = notes
    if temporary:
        out["temporary_until"] = temporary
    return out


def _add_financial_goal(ctx, args: Goal):
    _need(ctx, "spend", "plan")
    _need_income(ctx.get("income"))
    plan, income, meta = _base_for_preview(ctx)
    months = args.months or _months_until(args.deadline)
    deadline = args.deadline or date.fromordinal(date.today().toordinal() + round(months * 30.44))
    plan.update(goal=args.amount, months=months, goal_purpose=args.purpose, deadline=deadline.isoformat())
    meta["goal_record"] = {"purpose": args.purpose, "amount": args.amount, "deadline": deadline.isoformat()}
    out = _preview(ctx, plan, income, meta)
    out["months_to_goal"] = months
    return out


HANDLERS = {
    "get_report": _get_report, "get_anomalies": _get_anomalies, "explain_insight": _explain_insight,
    "get_budget": _get_budget, "propose_budget_change": _propose_budget_change,
    "update_preferences": _update_preferences, "add_financial_goal": _add_financial_goal,
}


def _validation_message(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:3]:
        loc = ".".join(str(x) for x in err["loc"]) or "arguments"
        parts.append(f"{loc}: {err['msg']}")
    return "Invalid arguments: " + "; ".join(parts)


def run_tool(name, args, ctx) -> dict:
    """Validate and run one tool. Never raises: problems come back as {"error": ...}."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'."}
    try:
        if name in DEBT_TOOLS:
            return run_debt_tool(name, args, ctx.get("user_id") or "local-user", ctx)
        model = TOOLS[name][0]
        parsed = model.model_validate_json(args or "{}") if isinstance(args, (str, bytes, type(None))) \
            else model.model_validate(args)
        return HANDLERS[name](ctx, parsed)
    except ValidationError as e:
        return {"error": _validation_message(e)}
    except ToolError as e:
        return {"error": str(e)}
    except ValueError as e:
        return {"error": str(e)[:300]}
    except Exception as e:  # a bug in a handler must not crash the chat
        return {"error": f"The {name} tool failed ({type(e).__name__})."}


def tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": d, "parameters": m.model_json_schema()}}
            for n, (m, d) in TOOLS.items()]


# --------------------------------------------------------------------------- the chat loop
def gateway(text, people):
    """Replace known person names with PERSON_n, then mask identifiers.
    (chat_completion masks again before sending; names are the extra step here.)"""
    for number, name in enumerate(sorted(people, key=len, reverse=True), 1):
        text = re.sub(rf"\b{re.escape(name)}\b", f"PERSON_{number}", text, flags=re.I)
    return mask_pii(text)


def _people(ctx):
    scored = ctx.get("scored")
    if scored is None or "party" not in getattr(scored, "columns", []):
        return set()
    return {p for p in scored.loc[scored["party"] == "person", "merchant"] if p and p != "UNKNOWN"}


def chat(history, ctx, client=None, user_id=None) -> str:
    """One user turn. Returns Kat's reply text. Never raises for API problems."""
    uid = user_id or ctx.get("user_id") or "local-user"
    ctx["user_id"] = uid  # tools read it from here, never from the model
    ctx["last_tools"] = []
    people = _people(ctx)
    messages = [{"role": "system", "content": system_prompt()}] + [
        {"role": m["role"], "content": gateway(m["content"], people)}
        for m in history[-HISTORY_TURNS:] if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    tools = tool_specs()

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = chat_completion(user_id=uid, messages=messages, tools=tools, client=client,
                                       max_completion_tokens=MAX_REPLY_TOKENS)
            message = response.choices[0].message
        except LLMGatewayError as e:
            return str(e)  # already friendly
        except (AttributeError, IndexError, TypeError):
            return EMPTY_REPLY
        if not message.tool_calls:
            text = (message.content or "").strip()
            return text or EMPTY_REPLY

        # Send back only the standard fields, so any OpenAI-compatible provider (Groq too) accepts it.
        messages.append({"role": "assistant", "content": message.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in message.tool_calls]})
        for call in message.tool_calls:
            ctx["last_tools"].append(call.function.name)
            result = run_tool(call.function.name, call.function.arguments, ctx)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": gateway(json.dumps(result, ensure_ascii=False, default=str), people)})
    return TOO_MANY_STEPS


# --------------------------------------------------------------------------- confirm (UI button only)
def confirm_budget_proposal(ctx, save_plan) -> dict:
    """Called by the Confirm button, never by the model.
    B.confirm_change() rejects infeasible previews; save_plan does the write.
    Then saves the preview's extras: temporary protections, income change, goal record."""
    proposal = ctx.get("proposal")
    if not proposal:
        raise ValueError("Nothing to confirm.")
    plan = B.confirm_change(proposal, save_plan)
    uid = ctx.get("user_id") or "local-user"
    meta = proposal.get("meta") or {}
    db.init_db()
    prefs = db.get_preferences(uid)
    temp = dict(prefs.get("temporary_protections") or {})
    for c in meta.get("permanent", []) + meta.get("flexible", []):
        temp.pop(c, None)
    temp.update(meta.get("temporary") or {})
    db.set_preference(uid, "temporary_protections", temp)
    if "income_after" in meta:
        db.set_preference(uid, "income_override", meta["income_after"])
    if meta.get("goal_record"):
        g = meta["goal_record"]
        db.add_goal(uid, g["purpose"], g["amount"], g["deadline"])
    ctx.pop("proposal", None)
    return {"plan": plan, "changed_categories": proposal.get("changed_categories", []),
            "income_after": meta.get("income_after")}


def discard_budget_proposal(ctx) -> None:
    ctx.pop("proposal", None)


def apply_expired_protections(plan: dict, temporary: dict, today: date | None = None) -> tuple[dict, list]:
    """Drop temporary protections whose last month has passed. Returns (plan, expired)."""
    month = (today or date.today()).strftime("%Y-%m")
    expired = [c for c, until in (temporary or {}).items() if str(until) < month]
    if expired:
        plan = dict(plan)
        plan["protected"] = [c for c in plan.get("protected", []) if c not in expired]
    return plan, expired


# --------------------------------------------------------------------------- cost
def usage_summary(user_id: str) -> dict:
    """Calls, tokens and estimated USD cost for this user, from the gateway's payload log."""
    calls = prompt = completion = 0
    if LOG_PATH.exists():
        h = _user_hash(user_id)
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("user") != h:
                continue
            calls += 1
            u = row.get("usage") or {}
            prompt += int(u.get("prompt_tokens") or 0)
            completion += int(u.get("completion_tokens") or 0)
    cost = prompt / 1e6 * PRICE_IN_PER_M + completion / 1e6 * PRICE_OUT_PER_M
    return {"calls": calls, "prompt_tokens": prompt, "completion_tokens": completion, "usd": round(cost, 4)}
