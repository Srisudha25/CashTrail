"""Kat: preference extraction tools, previews, confirm, failure handling, multi-turn flow.
No network: a scripted fake client stands in for OpenAI."""
import json
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

import cashtrail_budget as B
import cashtrail_chat as K
import cashtrail_db as db
import cashtrail_gateway as gw
from kat_fake_llm import FakeClient

SPEND = {"Rent": 12000.0, "Food & Dining": 6000.0, "Shopping": 8000.0, "Groceries": 3000.0}
PLAN = {"goal": 60000.0, "months": 12, "protected": [], "buffer_target": 0.05,
        "goal_purpose": "General savings", "deadline": "2027-12-01", "debt_minimums": 0.0}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(gw, "LOG_PATH", tmp_path / "log.jsonl")
    monkeypatch.setattr(K, "LOG_PATH", tmp_path / "log.jsonl")
    db.init_db()


@pytest.fixture
def ctx():
    scored = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-01", "2026-10-03", "2026-10-09"]),
        "merchant": ["SWIGGY", "Ravi Kumar", "AMAZON"], "party": ["merchant", "person", "merchant"],
        "category": ["Food & Dining", "Transfers to people", "Shopping"], "amount": [600.0, 2000.0, 9000.0],
        "risk_level": ["Low", "Medium", "High"], "risk_score": [5.0, 30.0, 70.0],
        "why_flagged": ["", "one-time payee", "top 2% by value"],
    })
    return {"user_id": "alice", "scored": scored, "spend": dict(SPEND), "income": 35000.0,
            "plan": dict(PLAN), "insights": ["**Rent** is your biggest category"]}


def call(name, args, ctx):
    return K.run_tool(name, json.dumps(args), ctx)


# ---------- preference extraction ----------
@pytest.mark.parametrize("said, expected", [
    ("food", "Food & Dining"), ("Food & Dining", "Food & Dining"), ("swiggy", "Food & Dining"),
    ("shopping", "Shopping"), ("grocery", "Groceries"), ("netflix", None), ("rent", "Rent"),
])
def test_match_category(said, expected):
    assert K.match_category(said, SPEND) == expected


def test_protect_is_a_preview_with_highlightable_rows(ctx):
    out = call("update_preferences", {"protect": ["food"]}, ctx)
    assert out["needs_confirmation"] and "Food & Dining" in out["settings"]["protected"]
    assert ctx["proposal"]["changed_categories"]            # rows to highlight
    assert db.load_budget_state("alice") is None              # nothing saved
    assert out["why"]


def test_temporary_vs_permanent(ctx):
    out = call("update_preferences", {"protect": ["food"], "duration": "temporary", "until_month": "2027-03"}, ctx)
    assert out["temporary_until"] == {"Food & Dining": "2027-03"}
    out = call("update_preferences", {"protect": ["food"]}, ctx)  # now permanent: no longer temporary
    assert "temporary_until" not in out and ctx["proposal"]["meta"]["permanent"] == ["Food & Dining"]


def test_make_flexible_unprotects(ctx):
    ctx["plan"]["protected"] = ["Shopping"]
    out = call("update_preferences", {"make_flexible": ["shopping"]}, ctx)
    assert "Shopping" not in out["settings"]["protected"]


def test_salary_hike_changes_income_in_preview(ctx):
    out = call("update_preferences", {"income_change_monthly": 5000}, ctx)
    assert (out["income_before"], out["income_after"]) == (35000.0, 40000.0)


def test_essentials_protection_note_and_unknown_category(ctx):
    assert "essential" in call("update_preferences", {"protect": ["rent"]}, ctx)["notes"][0]
    assert "isn't one of your spending categories" in call("update_preferences", {"protect": ["travel"]}, ctx)["error"]


def test_negative_income_rejected(ctx):
    assert "negative" in call("update_preferences", {"income_change_monthly": -50000}, ctx)["error"]


def test_add_goal_from_months_or_deadline(ctx):
    out = call("add_financial_goal", {"purpose": "Bike", "amount": 30000, "months": 10}, ctx)
    assert out["months_to_goal"] == 10 and out["settings"]["goal_purpose"] == "Bike"
    future = (date.today() + timedelta(days=183)).isoformat()
    out = call("add_financial_goal", {"purpose": "Phone", "amount": 20000, "deadline": future}, ctx)
    assert out["months_to_goal"] == 7
    assert "deadline or a number of months" in call("add_financial_goal", {"purpose": "X", "amount": 1}, ctx)["error"]


# ---------- read tools ----------
def test_report_anomalies_explain(ctx):
    rep = call("get_report", {}, ctx)
    assert rep["top_categories"][0]["category"] == "Rent" and rep["insights"] == ["Rent is your biggest category"]
    an = call("get_anomalies", {}, ctx)
    assert an["count_flagged"] == 2 and an["why"]
    ex = call("explain_insight", {"category": "shopping"}, ctx)
    assert ex["category"] == "Shopping" and ex["share_of_spending_percent"] > 70 and "%" in ex["why"]


def test_budget_tool_reports_feasibility(ctx):
    out = call("get_budget", {}, ctx)
    assert out["feasible"] is True and any(r["category"] == "Emergency buffer" for r in out["rows"])


def test_friendly_errors_without_data_or_income():
    empty = {"user_id": "a"}
    assert "upload" in call("get_report", {}, empty)["error"].lower()
    no_income = {"user_id": "a", "spend": SPEND, "plan": PLAN, "income": 0}
    assert "income" in call("get_budget", {}, no_income)["error"].lower()


@pytest.mark.parametrize("name, args", [
    ("update_preferences", {"protect": ["food"], "user_id": "bob"}),      # model can't pick the user
    ("propose_budget_change", {}),                                        # nothing to change
    ("add_financial_goal", {"purpose": "X", "amount": -5, "months": 3}),
    ("confirm_budget_change", {}),                                         # not a tool at all
])
def test_bad_tool_calls_become_errors(ctx, name, args):
    assert "error" in call(name, args, ctx)


def test_confirm_is_not_a_tool():
    names = {t["function"]["name"] for t in K.tool_specs()}
    assert {"get_report", "get_anomalies", "explain_insight", "get_budget", "propose_budget_change",
            "update_preferences", "add_financial_goal", "add_debt", "get_debt_plan"} <= names
    assert not any("confirm" in n for n in names)


# ---------- confirm (UI button) ----------
def test_confirm_saves_plan_and_extras(ctx):
    call("update_preferences", {"protect": ["food"], "duration": "temporary", "until_month": "2027-03",
                                "income_change_monthly": 5000}, ctx)
    call("add_financial_goal", {"purpose": "Bike", "amount": 30000, "months": 10}, ctx)
    saved = []
    res = K.confirm_budget_proposal(ctx, saved.append)
    assert saved[0]["protected"] == ["Food & Dining"] and saved[0]["goal_purpose"] == "Bike"  # chained
    prefs = db.get_preferences("alice")
    assert prefs["temporary_protections"] == {"Food & Dining": "2027-03"} and prefs["income_override"] == 40000
    assert db.list_goals("alice")[0]["purpose"] == "Bike"
    assert "proposal" not in ctx and res["changed_categories"]


def test_infeasible_preview_cannot_be_confirmed(ctx):
    out = call("update_preferences", {"protect": ["food", "shopping"]}, ctx)
    assert out["feasible"] is False and out["shortfall_per_month"] > 0 and out["options"]
    with pytest.raises(ValueError):
        K.confirm_budget_proposal(ctx, lambda p: None)


def test_expired_temporary_protection_is_dropped():
    plan, expired = K.apply_expired_protections({"protected": ["Food & Dining", "Shopping"]},
                                                {"Food & Dining": "2026-11"}, today=date(2026, 12, 12))
    assert plan["protected"] == ["Shopping"] and expired == ["Food & Dining"]


# ---------- the chat loop: failures ----------
def _client_returning(message=None, fail=None):
    def create(**req):
        if fail:
            raise fail
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_empty_reply_gets_fallback(ctx):
    msg = SimpleNamespace(content="   ", tool_calls=None)
    assert K.chat([{"role": "user", "content": "hi"}], ctx, client=_client_returning(msg)) == K.EMPTY_REPLY


def test_malformed_response_gets_fallback(ctx):
    bad = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **r: SimpleNamespace(choices=[]))))
    assert K.chat([{"role": "user", "content": "hi"}], ctx, client=bad) == K.EMPTY_REPLY


def test_timeout_gets_friendly_message(ctx):
    class APITimeoutError(Exception):
        pass
    reply = K.chat([{"role": "user", "content": "hi"}], ctx, client=_client_returning(fail=APITimeoutError()))
    assert "took too long" in reply


def test_endless_tool_calls_stop(ctx):
    tc = SimpleNamespace(id="1", function=SimpleNamespace(name="get_report", arguments="{}"))

    class Loop:
        content, tool_calls = None, [tc]

        def model_dump(self, exclude_none=True):
            return {"role": "assistant", "tool_calls": [{"id": "1", "type": "function",
                                                         "function": {"name": "get_report", "arguments": "{}"}}]}
    reply = K.chat([{"role": "user", "content": "hi"}], ctx, client=_client_returning(Loop()))
    assert reply == K.TOO_MANY_STEPS and len(ctx["last_tools"]) == K.MAX_TOOL_ROUNDS


def test_system_prompt_is_kat_and_limits_are_sent(ctx):
    fc = FakeClient()
    K.chat([{"role": "user", "content": "hello"}], ctx, client=fc)
    req = fc.requests[0]
    assert req["messages"][0]["content"].startswith("You are Kat")
    assert req["max_completion_tokens"] == K.MAX_REPLY_TOKENS
    assert "Ravi Kumar" not in json.dumps(req)


def test_usage_and_cost_estimate(ctx):
    K.chat([{"role": "user", "content": "where did my money go"}], ctx, client=FakeClient())
    u = K.usage_summary("alice")
    assert u["calls"] == 2 and u["prompt_tokens"] == 2000 and u["completion_tokens"] == 200
    assert u["usd"] == pytest.approx(2000 / 1e6 * K.PRICE_IN_PER_M + 200 / 1e6 * K.PRICE_OUT_PER_M, abs=1e-4)


# ---------- item 10: the full multi-turn run ----------
def test_multi_turn_protect_infeasible_tradeoff_confirm(ctx):
    fc, history = FakeClient(), []

    def say(text):
        history.append({"role": "user", "content": text})
        reply = K.chat(history, ctx, client=fc)
        history.append({"role": "assistant", "content": reply})
        return reply

    # 1. set a protection -> the goal no longer fits
    say("don't touch food and shopping")
    assert ctx["last_tools"] == ["update_preferences"]
    p = ctx["proposal"]
    assert p["feasible"] is False and p["shortfall"] > 0
    assert any("Extend the timeline to about 13 months" in o for o in p["options"])

    # 2. accept the tradeoff -> builds on the pending preview, protections kept
    say("ok, extend to 13 months")
    assert ctx["last_tools"] == ["propose_budget_change"]
    p = ctx["proposal"]
    assert p["feasible"] is True and p["plan"]["months"] == 13
    assert p["plan"]["protected"] == ["Food & Dining", "Shopping"]
    assert "Why it matters:" in history[-1]["content"]

    # 3. the user presses Confirm (the model can't)
    saved = []
    K.confirm_budget_proposal(ctx, saved.append)
    assert saved[0]["months"] == 13 and saved[0]["protected"] == ["Food & Dining", "Shopping"]
    after = B.build(ctx["spend"], ctx["income"], **saved[0])
    assert after["feasible"] is True


# ---------- the eval set itself (item 9) ----------
def test_eval_set_is_well_formed():
    import kat_eval
    names = {t["function"]["name"] for t in K.tool_specs()} | {"none"}
    assert 20 <= len(kat_eval.EVAL_SET) <= 30
    assert all(set(exp) <= names for _, exp in kat_eval.EVAL_SET)
    assert {t for _, exp in kat_eval.EVAL_SET for t in exp} >= {
        "get_report", "get_anomalies", "explain_insight", "get_budget", "propose_budget_change",
        "update_preferences", "add_financial_goal", "none"}


def test_eval_context_builds_from_test_statement():
    import kat_eval
    ctx = kat_eval.build_ctx()
    assert ctx["spend"] and ctx["income"] == 45000 and ctx["plan"]["goal"] > 0
