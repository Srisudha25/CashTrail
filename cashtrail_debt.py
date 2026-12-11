"""Debt payoff maths for CashTrail (Person 3).

Pure Python, no Streamlit, no LLM. The LLM may *explain* these results but never
computes them.

Interest assumption (show INTEREST_ASSUMPTION on screen wherever results appear):
APR / 12 is charged once a month on the balance at the start of the month, before
that month's payment. APR stays fixed, no fees, no new borrowing. Cards usually
charge interest daily, so real figures will differ a little.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

INTEREST_ASSUMPTION = (
    "Assumption: each debt's yearly interest rate (APR) is divided by 12 and charged "
    "once a month, before your payment. Rates stay fixed, with no fees or new borrowing. "
    "Cards often charge interest daily, so real numbers will differ slightly."
)
MAX_MONTHS = 600  # 50 years: anything longer is treated as "never paid off"
STRATEGIES = ("avalanche", "snowball")


class DebtPlanError(ValueError):
    """Raised when the inputs can't produce a plan (bad data or payment below minimums)."""


@dataclass(frozen=True)
class Debt:
    name: str
    balance: float
    apr: float  # percent per year, e.g. 36 for 36%
    min_payment: float

    def __post_init__(self):
        if not str(self.name).strip():
            raise DebtPlanError("Every debt needs a name.")
        if self.balance < 0:
            raise DebtPlanError(f"{self.name}: balance can't be negative.")
        if not 0 <= self.apr <= 400:
            raise DebtPlanError(f"{self.name}: interest rate should be between 0% and 400% a year.")
        if self.min_payment < 0:
            raise DebtPlanError(f"{self.name}: minimum payment can't be negative.")


@dataclass
class PayoffResult:
    strategy: str
    feasible: bool
    months: int
    total_interest: float
    total_paid: float
    debt_free_date: date | None
    payoff_month: dict[str, int]
    order: list[str]
    schedule: list[dict] = field(default_factory=list)
    message: str = ""


def add_months(start: date, n: int) -> date:
    """First day of the month that is n months after `start`'s month."""
    idx = start.year * 12 + (start.month - 1) + n
    return date(idx // 12, idx % 12 + 1, 1)


def minimums_total(debts: list[Debt]) -> float:
    return round(sum(min(d.min_payment, d.balance) for d in debts if d.balance > 0), 2)


def _order(debts: list[Debt], strategy: str) -> list[Debt]:
    if strategy == "avalanche":  # highest rate first; ties: smaller balance first
        return sorted(debts, key=lambda d: (-d.apr, d.balance, d.name))
    if strategy == "snowball":  # smallest balance first; ties: higher rate first
        return sorted(debts, key=lambda d: (d.balance, -d.apr, d.name))
    raise DebtPlanError(f"Unknown strategy '{strategy}'. Use one of {STRATEGIES}.")


def simulate(debts: list[Debt], monthly_payment: float, strategy: str = "avalanche",
             start: date | None = None) -> PayoffResult:
    """Month-by-month payoff with a fixed total monthly payment.

    Each month: charge interest, pay every minimum, then send whatever is left to
    debts in strategy order. When a debt is cleared, its minimum rolls into the
    extra payment because the monthly total stays the same.
    """
    start = start or date.today()
    names = [d.name for d in debts]
    if len(set(names)) != len(names):
        raise DebtPlanError("Two debts have the same name. Give each one a different name.")
    order = _order(debts, strategy)
    order_names = [d.name for d in order]
    balances = {d.name: round(d.balance, 2) for d in debts}

    if sum(balances.values()) <= 0.005:
        return PayoffResult(strategy, True, 0, 0.0, 0.0, start, {}, order_names,
                            message="No debt to pay off.")

    mins = minimums_total(debts)
    if monthly_payment + 0.005 < mins:
        raise DebtPlanError(
            f"The monthly amount (₹{monthly_payment:,.0f}) is below the minimum payments "
            f"(₹{mins:,.0f}). Missing minimums usually adds fees and hurts your credit score."
        )

    total_interest = total_paid = 0.0
    payoff_month: dict[str, int] = {n: 0 for n, b in balances.items() if b <= 0.005}
    schedule: list[dict] = []
    month = 0
    while sum(balances.values()) > 0.005:
        month += 1
        before = sum(balances.values())
        interest, paid = {}, {}
        for d in order:
            if balances[d.name] > 0.005:
                i = round(balances[d.name] * d.apr / 1200, 2)
                balances[d.name] = round(balances[d.name] + i, 2)
                interest[d.name] = i
                total_interest += i
        budget = round(monthly_payment, 2)
        for d in order:  # minimums first
            if balances[d.name] > 0.005 and budget > 0:
                p = round(min(d.min_payment, balances[d.name], budget), 2)
                balances[d.name] = round(balances[d.name] - p, 2)
                paid[d.name] = paid.get(d.name, 0.0) + p
                budget = round(budget - p, 2)
        for d in order:  # then the extra, in strategy order
            if balances[d.name] > 0.005 and budget > 0:
                p = round(min(balances[d.name], budget), 2)
                balances[d.name] = round(balances[d.name] - p, 2)
                paid[d.name] = paid.get(d.name, 0.0) + p
                budget = round(budget - p, 2)
        total_paid += monthly_payment - budget
        for d in order:
            if d.name in interest:
                schedule.append({
                    "month": month, "date": add_months(start, month), "debt": d.name,
                    "interest": interest[d.name], "payment": round(paid.get(d.name, 0.0), 2),
                    "balance": balances[d.name],
                })
            if balances[d.name] <= 0.005 and d.name not in payoff_month:
                payoff_month[d.name] = month

        after = sum(balances.values())
        if after >= before - 0.005 or month >= MAX_MONTHS:
            return PayoffResult(
                strategy, False, month, round(total_interest, 2), round(total_paid, 2), None,
                payoff_month, order_names, schedule,
                message=("At this monthly amount the interest grows as fast as you pay, so the "
                         "debt never shrinks. Raise the monthly amount or tackle the "
                         "highest-rate debt first."),
            )

    return PayoffResult(strategy, True, month, round(total_interest, 2), round(total_paid, 2),
                        add_months(start, month), payoff_month, order_names, schedule)


def compare(debts: list[Debt], monthly_payment: float, start: date | None = None) -> dict:
    """Avalanche vs snowball with a plain-language 'why' line (the FinTeach link)."""
    av = simulate(debts, monthly_payment, "avalanche", start)
    sb = simulate(debts, monthly_payment, "snowball", start)
    saved = round(sb.total_interest - av.total_interest, 2)
    if not av.feasible:
        why = av.message
    elif saved >= 1:
        why = (f"Avalanche clears the highest-interest debt first, so less of each payment "
               f"goes to interest: it saves ₹{saved:,.0f} compared with snowball. Snowball "
               f"clears {sb.order[0]} sooner, which some people find motivating.")
    else:
        why = ("Both orders cost about the same here, so pick snowball if quick wins help "
               "you stick to the plan.")
    return {
        "avalanche": av, "snowball": sb, "interest_saved_by_avalanche": saved,
        "months_difference": sb.months - av.months,
        "recommended": "avalanche" if saved >= 1 else "snowball",
        "why": why, "assumption": INTEREST_ASSUMPTION,
    }


def as_budget_line(debts: list[Debt], monthly_payment: float | None = None) -> dict:
    """Debt payments as a protected budget line for Person 2's generate_budget()."""
    mins = minimums_total(debts)
    amount = round(max(monthly_payment or 0.0, mins), 2)
    return {
        "category": "Debt repayment", "amount": amount, "minimum": mins, "protected": True,
        "why": "Debt payments are protected: missing a minimum adds fees and interest.",
    }
