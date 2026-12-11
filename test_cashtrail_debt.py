"""Debt maths tests. Expected numbers worked out by hand (1% a month = 12% APR)."""
from datetime import date

import pytest

from cashtrail_debt import Debt, DebtPlanError, add_months, as_budget_line, compare, simulate

START = date(2027, 1, 15)


def test_zero_interest_is_simple_division():
    r = simulate([Debt("Phone EMI", 3000, 0, 500)], 1000, start=START)
    assert (r.months, r.total_interest, r.total_paid) == (3, 0.0, 3000.0)
    assert r.debt_free_date == date(2027, 4, 1)


def test_one_month_with_interest():
    # 1000 + 1% = 1010, paid in full in month 1
    r = simulate([Debt("Card", 1000, 12, 100)], 1010, start=START)
    assert (r.months, r.total_interest, r.total_paid) == (1, 10.0, 1010.0)


def test_three_months_hand_checked():
    # m1: 1200+12.00=1212.00-500=712.00
    # m2: 712+7.12=719.12-500=219.12
    # m3: 219.12+2.19=221.31, paid off
    r = simulate([Debt("Card", 1200, 12, 100)], 500, start=START)
    assert r.months == 3
    assert r.total_interest == pytest.approx(21.31)
    assert r.total_paid == pytest.approx(1221.31)
    assert [row["balance"] for row in r.schedule] == [712.0, 219.12, 0.0]


def test_avalanche_vs_snowball_first_month_and_totals():
    debts = [Debt("Credit card", 5000, 36, 200), Debt("Loan from friend", 1000, 0, 100)]
    av = simulate(debts, 1000, "avalanche", START)
    sb = simulate(debts, 1000, "snowball", START)
    # month 1 both: card 5000+150=5150, minimums 200 and 100, extra 700
    av_m1 = {row["debt"]: row["balance"] for row in av.schedule if row["month"] == 1}
    sb_m1 = {row["debt"]: row["balance"] for row in sb.schedule if row["month"] == 1}
    assert av_m1 == {"Credit card": 4250.0, "Loan from friend": 900.0}
    assert sb_m1 == {"Credit card": 4950.0, "Loan from friend": 200.0}
    assert av.total_interest < sb.total_interest
    assert sb.payoff_month["Loan from friend"] < av.payoff_month["Loan from friend"]
    c = compare(debts, 1000, START)
    assert c["recommended"] == "avalanche"
    assert c["interest_saved_by_avalanche"] == pytest.approx(sb.total_interest - av.total_interest)
    assert "₹" in c["why"]


def test_payment_below_minimums_is_rejected():
    with pytest.raises(DebtPlanError):
        simulate([Debt("A", 5000, 24, 300), Debt("B", 2000, 18, 200)], 400)


def test_interest_bigger_than_payment_is_infeasible_not_endless():
    # 10000 at 36% = 300 interest a month, paying only 200
    r = simulate([Debt("Moneylender", 10000, 36, 200)], 200, start=START)
    assert r.feasible is False and r.debt_free_date is None and r.months == 1


def test_bad_inputs():
    with pytest.raises(DebtPlanError):
        Debt("X", -1, 10, 10)
    with pytest.raises(DebtPlanError):
        simulate([Debt("Same", 100, 0, 10), Debt("Same", 200, 0, 10)], 100)


def test_no_debt():
    r = simulate([Debt("Done", 0, 20, 0)], 0, start=START)
    assert r.feasible and r.months == 0


def test_budget_line_is_protected_and_at_least_minimums():
    debts = [Debt("Card", 5000, 36, 200), Debt("Loan", 1000, 0, 100)]
    assert as_budget_line(debts, 250) == {**as_budget_line(debts, 250), "amount": 300.0, "protected": True}
    assert as_budget_line(debts, 1000)["amount"] == 1000.0


def test_add_months_wraps_year():
    assert add_months(date(2026, 11, 30), 3) == date(2027, 2, 1)
