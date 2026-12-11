"""Debt chat tools: preview, confirm, validation, and the chat can reach them."""
import json

import pytest

import cashtrail_db as db
from cashtrail_debt_tools import (DEBT_TOOLS, PROPOSAL_KEY, confirm_debt_changes,
                                  discard_debt_changes, run_debt_tool)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    db.init_db()


CARD = '{"name": "Credit card", "balance": 45000, "apr": 42, "min_payment": 2250}'
GOLD = '{"name": "Gold loan", "balance": 20000, "apr": 12, "min_payment": 1000}'


def test_add_debt_previews_and_saves_nothing():
    ctx = {}
    out = run_debt_tool("add_debt", CARD, "alice", ctx)
    assert out["needs_confirmation"] and out["change"] == "added"
    assert out["plan"]["minimums"] == 2250 and out["plan"]["avalanche"]["feasible"]
    assert db.list_debts("alice") == []          # nothing saved
    assert len(ctx[PROPOSAL_KEY]) == 1


def test_confirm_saves_and_returns_protected_budget_line():
    ctx = {}
    run_debt_tool("add_debt", CARD, "alice", ctx)
    run_debt_tool("add_debt", GOLD, "alice", ctx)
    line = confirm_debt_changes("alice", ctx)
    assert [d["name"] for d in db.list_debts("alice")] == ["Credit card", "Gold loan"]
    assert line["protected"] and line["amount"] == 3250
    assert PROPOSAL_KEY not in ctx


def test_plan_with_extra_payment_matches_debt_module():
    ctx = {}
    run_debt_tool("add_debt", CARD, "alice", ctx)
    run_debt_tool("add_debt", GOLD, "alice", ctx)
    plan = run_debt_tool("get_debt_plan", '{"monthly_payment": 6000}', "alice", ctx)
    assert plan["recommended"] == "avalanche" and plan["avalanche"]["order"][0] == "Credit card"
    assert plan["interest_saved_by_avalanche"] > 0 and plan["includes_unconfirmed_changes"]


def test_same_name_updates_instead_of_duplicating():
    ctx = {}
    run_debt_tool("add_debt", CARD, "alice", ctx)
    out = run_debt_tool("add_debt", CARD.replace("45000", "40000"), "alice", ctx)
    assert out["change"] == "updated" and ctx[PROPOSAL_KEY][0]["balance"] == 40000


def test_remove_and_discard():
    db.replace_debts("alice", [json.loads(CARD)])
    ctx = {}
    assert "error" in run_debt_tool("remove_debt", '{"name": "Car loan"}', "alice", ctx)
    run_debt_tool("remove_debt", '{"name": "credit card"}', "alice", ctx)
    assert ctx[PROPOSAL_KEY] == []
    discard_debt_changes(ctx)
    assert len(db.list_debts("alice")) == 1      # discard kept the saved debt


def test_payment_below_minimum_is_explained_not_crashed():
    ctx = {}
    run_debt_tool("add_debt", CARD, "alice", ctx)
    plan = run_debt_tool("get_debt_plan", '{"monthly_payment": 1000}', "alice", ctx)
    assert "below the minimum" in plan["error"]


@pytest.mark.parametrize("bad", [
    '{"name": "Card", "balance": 45000, "apr": 42}',                          # missing minimum
    '{"name": "Card", "balance": -5, "apr": 42, "min_payment": 100}',          # negative
    '{"name": "Card", "balance": 5, "apr": 42, "min_payment": 1, "user_id": "bob"}',  # extra field
])
def test_bad_arguments_rejected(bad):
    with pytest.raises(Exception):
        run_debt_tool("add_debt", bad, "alice", {})


def test_users_are_separate():
    ctx = {}
    run_debt_tool("add_debt", CARD, "alice", ctx)
    confirm_debt_changes("alice", ctx)
    assert run_debt_tool("get_debt_plan", "{}", "bob", {})["debts"] == []


def test_chat_can_call_debt_tools():
    chat_mod = pytest.importorskip("cashtrail_chat")
    assert set(DEBT_TOOLS) <= set(chat_mod.TOOLS)
    ctx = {"user_id": "alice"}
    out = chat_mod.run_tool("add_debt", CARD, ctx)
    assert out["needs_confirmation"] and db.list_debts("alice") == []
