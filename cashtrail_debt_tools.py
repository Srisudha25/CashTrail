"""Chat tools for debts (Person 3). The chatbot calls these; the maths is in cashtrail_debt.

Flow:
  user: "I have a 45k credit card at 42%, minimum 2250"
  -> model calls add_debt(...)      -> preview only, kept in ctx["debt_proposal"]
  -> the user presses Confirm        -> confirm_debt_changes() saves to SQLite
Nothing is saved by the model. confirm_debt_changes is NOT a chat tool.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

import cashtrail_db as db
from cashtrail_debt import (INTEREST_ASSUMPTION, Debt, DebtPlanError, as_budget_line,
                            compare, minimums_total)

PROPOSAL_KEY = "debt_proposal"


class AddDebtArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(..., min_length=1, max_length=40, description="e.g. 'Credit card', 'Gold loan'")
    balance: float = Field(..., ge=0, le=1e9, description="Amount still owed, in rupees")
    apr: float = Field(..., ge=0, le=400, description="Yearly interest rate in percent, e.g. 42")
    min_payment: float = Field(..., ge=0, le=1e8, description="Minimum monthly payment in rupees")


class RemoveDebtArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(..., min_length=1, max_length=40)


class GetDebtPlanArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    monthly_payment: Optional[float] = Field(
        None, ge=0, le=1e8, description="Total the user can put toward debts each month. Omit to use the minimums.")


DEBT_TOOLS = {
    "add_debt": (AddDebtArgs,
                 "Preview adding or updating one debt the user mentions. Needs balance, yearly interest "
                 "rate and minimum monthly payment; ask the user for any that are missing, never guess. "
                 "Does not save: the user presses Confirm."),
    "remove_debt": (RemoveDebtArgs, "Preview removing a debt the user has paid off. Does not save."),
    "get_debt_plan": (GetDebtPlanArgs,
                      "Avalanche vs snowball payoff plan: debt-free date, interest, which debt first."),
}


def _debts_from_rows(rows) -> list[Debt]:
    return [Debt(r["name"], float(r["balance"]), float(r["apr"]), float(r["min_payment"])) for r in rows]


def _working_rows(user_id, ctx) -> list[dict]:
    """Pending changes if there are any, otherwise what's saved."""
    if ctx.get(PROPOSAL_KEY) is not None:
        return [dict(r) for r in ctx[PROPOSAL_KEY]]
    db.init_db()
    return db.list_debts(user_id)


def _plan_summary(rows, monthly_payment=None) -> dict:
    if not rows:
        return {"debts": [], "message": "No debts recorded."}
    debts = _debts_from_rows(rows)
    mins = minimums_total(debts)
    payment = mins if monthly_payment is None else float(monthly_payment)
    try:
        c = compare(debts, payment)
    except DebtPlanError as e:
        return {"debts": rows, "minimums": mins, "error": str(e)}

    def side(r):
        if not r.feasible:
            return {"feasible": False, "message": r.message}
        return {"feasible": True, "debt_free": r.debt_free_date.strftime("%b %Y"), "months": r.months,
                "total_interest": r.total_interest, "order": r.order}

    return {
        "debts": rows, "monthly_payment": round(payment, 2), "minimums": mins,
        "avalanche": side(c["avalanche"]), "snowball": side(c["snowball"]),
        "interest_saved_by_avalanche": c["interest_saved_by_avalanche"],
        "recommended": c["recommended"], "why": c["why"], "assumption": INTEREST_ASSUMPTION,
        "budget_line": as_budget_line(debts, payment),
    }


def add_debt(user_id, args: AddDebtArgs, ctx: dict) -> dict:
    before = _working_rows(user_id, ctx)
    new = {"name": args.name, "balance": args.balance, "apr": args.apr, "min_payment": args.min_payment}
    after = [r for r in before if r["name"].lower() != args.name.lower()] + [new]
    _debts_from_rows(after)  # validates
    ctx[PROPOSAL_KEY] = after
    return {"preview": True, "needs_confirmation": True,
            "change": "updated" if len(after) == len(before) else "added", "debt": new,
            "plan": _plan_summary(after)}


def remove_debt(user_id, args: RemoveDebtArgs, ctx: dict) -> dict:
    before = _working_rows(user_id, ctx)
    after = [r for r in before if r["name"].lower() != args.name.lower()]
    if len(after) == len(before):
        return {"error": f"No debt called '{args.name}'.", "known_debts": [r["name"] for r in before]}
    ctx[PROPOSAL_KEY] = after
    return {"preview": True, "needs_confirmation": True, "removed": args.name, "plan": _plan_summary(after)}


def get_debt_plan(user_id, args: GetDebtPlanArgs, ctx: dict) -> dict:
    out = _plan_summary(_working_rows(user_id, ctx), args.monthly_payment)
    out["includes_unconfirmed_changes"] = ctx.get(PROPOSAL_KEY) is not None
    return out


DEBT_HANDLERS = {"add_debt": add_debt, "remove_debt": remove_debt, "get_debt_plan": get_debt_plan}


def run_debt_tool(name: str, raw_args, user_id: str, ctx: dict) -> dict:
    model = DEBT_TOOLS[name][0]
    args = model.model_validate_json(raw_args or "{}") if isinstance(raw_args, str) \
        else model.model_validate(raw_args or {})
    return DEBT_HANDLERS[name](user_id, args, ctx)


# ---------- called by the UI button only ----------
def confirm_debt_changes(user_id: str, ctx: dict) -> dict | None:
    """Save pending debt changes. Returns the protected budget line for Person 2's engine."""
    rows = ctx.get(PROPOSAL_KEY)
    if rows is None:
        return None
    _debts_from_rows(rows)
    db.init_db()
    db.replace_debts(user_id, rows)
    ctx.pop(PROPOSAL_KEY, None)
    return as_budget_line(_debts_from_rows(rows)) if rows else None


def discard_debt_changes(ctx: dict) -> None:
    ctx.pop(PROPOSAL_KEY, None)
