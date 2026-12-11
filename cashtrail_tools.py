"""Tool schemas and the locked-down dispatcher for the chatbot (Person 3 for Person 4).

- Every tool's arguments are a strict Pydantic model (extra fields rejected), so the
  model can't pass user_id, SQL, file paths or anything not listed.
- user_id is passed in by the app from the session, never read from the model.
- confirm_budget_change is NOT an LLM tool. It runs only from a UI button.
- Handler errors come back as {"ok": false, "error": ...}, never as a crash.

Person 4 usage:
    specs = openai_tool_specs()                          # pass to chat_completion(tools=specs)
    result_json = run_tool_call(tc.function.name, tc.function.arguments,
                                user_id=st.session_state["user_id"], handlers=HANDLERS)
where HANDLERS maps tool name -> fn(user_id=..., args=<pydantic model>) -> JSON-able data.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MAX_ARG_CHARS = 4000
MAX_RESULT_CHARS = 12000

Category = Annotated[str, Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9 &/,.'()\-]+$")]
Month = Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetReportArgs(_Args):
    month: Optional[Month] = Field(None, description="YYYY-MM. Omit for the whole statement.")


class GetAnomaliesArgs(_Args):
    min_level: Literal["High", "Medium", "Low"] = "Medium"
    limit: int = Field(10, ge=1, le=50)


class ExplainInsightArgs(_Args):
    insight_id: str = Field(..., max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")


class GetBudgetArgs(_Args):
    pass


class ProposeBudgetChangeArgs(_Args):
    category: Category
    new_amount: Optional[float] = Field(None, ge=0, le=1e8, description="New monthly amount in rupees.")
    change_by: Optional[float] = Field(None, ge=-1e8, le=1e8, description="Rupees to add (+) or cut (-).")
    protect: Optional[bool] = Field(None, description="True = never cut this category; False = flexible.")
    reason: Optional[str] = Field(None, max_length=200)

    @model_validator(mode="after")
    def _one_change(self):
        if self.new_amount is not None and self.change_by is not None:
            raise ValueError("give new_amount or change_by, not both")
        if self.new_amount is None and self.change_by is None and self.protect is None:
            raise ValueError("give new_amount, change_by or protect")
        return self


class UpdatePreferencesArgs(_Args):
    protect: list[Category] = Field(default_factory=list, max_length=20)
    make_flexible: list[Category] = Field(default_factory=list, max_length=20)
    duration: Literal["temporary", "permanent"] = "permanent"
    until_month: Optional[Month] = Field(None, description="For temporary changes, last month it applies.")
    income_change_monthly: Optional[float] = Field(None, ge=-1e7, le=1e7,
                                                   description="e.g. +5000 after a salary hike.")
    note: Optional[str] = Field(None, max_length=200)

    @model_validator(mode="after")
    def _no_overlap(self):
        both = {c.lower() for c in self.protect} & {c.lower() for c in self.make_flexible}
        if both:
            raise ValueError(f"category can't be both protected and flexible: {sorted(both)}")
        if self.duration == "permanent" and self.until_month:
            raise ValueError("until_month only applies to temporary changes")
        return self


class AddFinancialGoalArgs(_Args):
    purpose: str = Field(..., min_length=1, max_length=80)
    amount: float = Field(..., gt=0, le=1e9)
    deadline: date
    emergency_buffer: Optional[float] = Field(None, ge=0, le=1e9)

    @field_validator("deadline")
    @classmethod
    def _future(cls, v: date):
        if v <= date.today():
            raise ValueError("deadline must be in the future")
        return v


TOOL_MODELS: dict[str, type[_Args]] = {
    "get_report": GetReportArgs,
    "get_anomalies": GetAnomaliesArgs,
    "explain_insight": ExplainInsightArgs,
    "get_budget": GetBudgetArgs,
    "propose_budget_change": ProposeBudgetChangeArgs,
    "update_preferences": UpdatePreferencesArgs,
    "add_financial_goal": AddFinancialGoalArgs,
}
TOOL_DESCRIPTIONS = {
    "get_report": "Spending summary: totals by category and month, income and savings rate.",
    "get_anomalies": "Flagged transactions with risk level and the reasons they were flagged.",
    "explain_insight": "Reasons and contributing transactions behind one insight or flag.",
    "get_budget": "The current budget: each category's amount and whether it is protected.",
    "propose_budget_change": "Preview a budget change. Returns a before/after diff and a feasibility "
                             "check. Saves nothing; the user confirms with a button.",
    "update_preferences": "Record what the user protects or will cut, temporary or permanent, "
                          "and income changes such as a salary hike.",
    "add_financial_goal": "Add a savings goal with an amount and a deadline.",
}
UI_ONLY_ACTIONS = {"confirm_budget_change", "delete_my_data"}


class ToolCallRejected(Exception):
    pass


def openai_tool_specs() -> list[dict]:
    return [
        {"type": "function",
         "function": {"name": name, "description": TOOL_DESCRIPTIONS[name],
                      "parameters": model.model_json_schema()}}
        for name, model in TOOL_MODELS.items()
    ]


def _short_errors(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:3]:
        loc = ".".join(str(x) for x in err["loc"]) or "arguments"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def validate_tool_call(name: str, raw_args) -> _Args:
    if name in UI_ONLY_ACTIONS:
        raise ToolCallRejected(f"{name} can only be done by the user pressing its button.")
    model = TOOL_MODELS.get(name)
    if model is None:
        raise ToolCallRejected(f"Unknown tool '{name}'.")
    if raw_args is None or raw_args == "":
        raw_args = {}
    if isinstance(raw_args, str):
        if len(raw_args) > MAX_ARG_CHARS:
            raise ToolCallRejected("Arguments too long.")
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            raise ToolCallRejected("Arguments were not valid JSON.")
    if not isinstance(raw_args, dict):
        raise ToolCallRejected("Arguments must be a JSON object.")
    try:
        return model.model_validate(raw_args)
    except ValidationError as e:
        raise ToolCallRejected(f"Invalid arguments for {name}: {_short_errors(e)}")


def run_tool_call(name: str, raw_args, *, user_id: str, handlers: dict) -> str:
    """Validate, run the handler with the session's user_id, return a JSON string for
    the tool message. Never raises."""
    try:
        args = validate_tool_call(name, raw_args)
        handler = handlers.get(name)
        if handler is None:
            raise ToolCallRejected(f"'{name}' isn't available yet.")
        result = handler(user_id=user_id, args=args)
        out = json.dumps({"ok": True, "result": result}, default=str, ensure_ascii=False)
    except ToolCallRejected as e:
        return json.dumps({"ok": False, "error": str(e)})
    except Exception as e:  # handler bug: report, don't crash the chat
        return json.dumps({"ok": False, "error": f"The {name} tool failed ({type(e).__name__})."})
    if len(out) > MAX_RESULT_CHARS:
        out = json.dumps({"ok": True, "truncated": True,
                          "note": "Result too long; ask for a narrower query.",
                          "preview": out[:MAX_RESULT_CHARS]})
    return out
