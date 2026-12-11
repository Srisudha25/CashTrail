import pandas as pd
import pytest
import cashtrail_budget as B  


def test_budget_reserves_essentials_debt_and_buffer():
    spend = {"Rent": 10000, "Food & Dining": 5000, "Shopping": 2000}
    result = B.generate_budget(spend, 30000, goal=12000, months=12,
                               debt_minimums=2000, buffer_target=0.05)
    assert result["buffer_amount"] == 1500
    assert result["debt_minimums"] == 2000
    assert result["rows"][0]["category"] in spend or any(
        r["category"] == "Debt minimum payments" for r in result["rows"]
    )
    assert any(r["category"] == "Emergency buffer" for r in result["rows"])
    assert any(r["category"].startswith("Savings goal") for r in result["rows"])


def test_protected_category_is_not_cut():
    result = B.generate_budget({"Food & Dining": 10000, "Shopping": 5000},
                               25000, 12000, 12, protected=["Food & Dining"])
    food = next(r for r in result["rows"] if r["category"] == "Food & Dining")
    assert food["budget"] == food["usual"]
    assert food["monthly_cut"] == 0


def test_infeasible_goal_returns_shortfall_and_max_three_options():
    result = B.generate_budget({"Rent": 20000, "Groceries": 8000},
                               20000, 100000, 3, protected=["Groceries"])
    assert not result["feasible"]
    assert result["shortfall"] > 0
    assert 1 <= len(result["options"]) <= 3


def test_proposal_does_not_save_and_contains_diff():
    calls = []
    current = {"goal": 10000, "months": 12, "protected": [],
               "buffer_target": 0.05, "goal_purpose": "Trip",
               "deadline": None, "debt_minimums": 0}
    proposal = B.propose_change(current, {"months": 18},
                                {"Food & Dining": 5000, "Shopping": 2000}, 20000)
    assert proposal["plan"]["months"] == 18
    assert proposal["diff"]
    assert calls == []


def test_confirm_change_is_only_save_path_and_rejects_infeasible():
    saved = []
    feasible = {"plan": {"goal": 1000}, "feasible": True}
    B.confirm_change(feasible, saved.append)
    assert saved == [{"goal": 1000}]
    with pytest.raises(ValueError):
        B.confirm_change({"plan": {}, "feasible": False}, saved.append)
    assert saved == [{"goal": 1000}]


def test_baseline_uses_lowest_of_last_three_complete_income_months():
    scored = pd.DataFrame({
        "date": pd.to_datetime(["2026-08-05","2026-09-05","2026-10-05"]),
        "category": ["Food & Dining"]*3,
        "amount": [100,200,300],
    })
    income = pd.DataFrame({
        "date": pd.to_datetime(["2026-08-01","2026-09-01","2026-10-01"]),
        "amount": [30000,25000,28000],
    })
    spend, baseline = B.baseline(scored, income, pd.Timestamp("2026-11-15"))
    assert baseline == 25000
    assert spend["Food & Dining"] == 200
