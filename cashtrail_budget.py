
"""CashTrail budget engine.

All budget calculations are deterministic. No LLM calls or database writes
belong in this module.
"""
import math
from copy import deepcopy

import pandas as pd


# Maximum proportion of usual spending that may be reduced.
# Categories not listed here are treated as essential and cannot be cut.
MAX_CUT = {
    "Food & Dining": 0.50,
    "Shopping": 0.70,
    "Entertainment": 0.70,
    "Travel": 0.70,
    "Subscriptions": 0.60,
    "Groceries": 0.15,
    "Transport": 0.20,
    "Cash Withdrawal": 0.30,
    "Transfers to people": 0.20,
    "Other": 0.30,
}

DEFAULT_BUFFER = 0.05
MIN_FEASIBILITY_GAP = 0.50


def baseline(scored, income, end):
    """Return median monthly category spend and lowest recent monthly income.

    Uses up to the last 3 complete months. If the latest month is incomplete,
    it is excluded.
    """
    dates = scored["date"] if scored is not None and not scored.empty else pd.Series(dtype="datetime64[ns]")
    month_series = dates.dt.to_period("M") if not dates.empty else pd.Series(dtype="period[M]")
    spend_months = list(month_series.dropna().unique())

    income_months_all = []
    if income is not None and not income.empty:
        income_months_all = list(income["date"].dt.to_period("M").dropna().unique())

    months = sorted(set(spend_months) | set(income_months_all))
    if end is not None and getattr(end, "day", 1) < getattr(end, "days_in_month", 31):
        months = [m for m in months if m < end.to_period("M")]

    months = months[-3:]
    if not months:
        return {}, 0

    if scored is not None and not scored.empty:
        spend_table = (
            scored.assign(month=month_series)
            .groupby(["month", "category"])["amount"]
            .sum()
            .unstack(fill_value=0)
        )
        spend_table = spend_table.reindex(months, fill_value=0)
        median_spend = spend_table.median()
    else:
        median_spend = pd.Series(dtype=float)

    spend = {
        category: round(float(amount), 2)
        for category, amount in median_spend.items()
        if amount > 0
    }

    monthly_income = 0.0
    if income is not None and not income.empty:
        income_months = income["date"].dt.to_period("M")
        income_by_month = (
            income.assign(month=income_months)
            .groupby("month")["amount"]
            .sum()
            .reindex(months, fill_value=0)
        )
        if not income_by_month.empty:
            monthly_income = float(income_by_month.min())

    return spend, round(monthly_income, 2)


def generate_budget(
    spend,
    income,
    goal,
    months,
    protected=None,
    buffer_target=DEFAULT_BUFFER,
    goal_purpose="",
    deadline=None,
    debt_minimums=0.0,
):
    """Build a budget, prioritising essentials, buffer and the savings goal.

    The savings goal is treated as a monthly target: goal / months.
    Protected categories are never reduced.
    Flexible categories are reduced proportionally, within their cut caps.
    """
    protected = set(protected or [])

    if income < 0:
        raise ValueError("Income cannot be negative.")
    if goal <= 0:
        raise ValueError("Savings goal must be greater than zero.")
    if months < 1:
        raise ValueError("Months must be at least 1.")
    if not 0 <= buffer_target < 1:
        raise ValueError("Emergency buffer must be between 0% and 100%.")
    if debt_minimums < 0:
        raise ValueError("Debt minimum payments cannot be negative.")
    if deadline is not None and not str(deadline).strip():
        raise ValueError("Deadline cannot be blank.")

    if not isinstance(spend, dict):
        raise TypeError("Spend must be a category-to-amount dictionary.")
    clean_spend = {
        str(category): max(float(amount), 0.0)
        for category, amount in spend.items()
    }

    unknown_protected = protected - set(clean_spend)
    if unknown_protected:
        raise ValueError(
            f"Unknown protected categories: {', '.join(sorted(unknown_protected))}"
        )

    # Reserve the emergency buffer before calculating money available
    # for regular spending and the savings goal.
    buffer_amount = income * buffer_target
    essential_and_usual_spend = sum(clean_spend.values())
    available_for_goal = (
        income - essential_and_usual_spend - debt_minimums - buffer_amount
    )

    monthly_need = goal / months
    initial_gap = max(monthly_need - available_for_goal, 0.0)

    # Calculate the maximum permitted cut for each flexible category.
    cut_caps = {
        category: amount * MAX_CUT.get(category, 0.0)
        for category, amount in clean_spend.items()
        if category not in protected
    }
    total_cut_capacity = sum(cut_caps.values())

    # Share the required reduction proportionally across flexible categories.
    cut_share = (
        min(initial_gap / total_cut_capacity, 1.0)
        if total_cut_capacity > 0
        else 0.0
    )

    rows = []
    for category, usual in sorted(
        clean_spend.items(), key=lambda item: -item[1]
    ):
        maximum_cut = cut_caps.get(category, 0.0)
        proposed_cut = maximum_cut * cut_share
        proposed_budget = max(usual - proposed_cut, 0.0)

        if category in protected:
            reason = "Protected by you"
        elif category not in MAX_CUT:
            reason = "Essential category; not reduced"
        elif proposed_cut > 0:
            reason = "Flexible; reduced within its cut limit"
        else:
            reason = "Flexible; no reduction needed"

        rows.append({
            "category": category,
            "usual": round(usual, 2),
            "budget": round(proposed_budget, 2),
            "monthly_cut": round(proposed_cut, 2),
            "why": reason,
        })

    # Add explicit priority rows so the plan communicates the order of allocation.
    rows.extend([
        {
            "category": "Debt minimum payments",
            "usual": round(float(debt_minimums), 2),
            "budget": round(float(debt_minimums), 2),
            "monthly_cut": 0.0,
            "why": "Reserved before discretionary goal savings",
        },
        {
            "category": "Emergency buffer",
            "usual": round(float(buffer_amount), 2),
            "budget": round(float(buffer_amount), 2),
            "monthly_cut": 0.0,
            "why": "Reserved before discretionary goal savings",
        },
        {
            "category": f"Savings goal — {goal_purpose or 'Goal'}",
            "usual": round(float(monthly_need), 2),
            "budget": round(float(min(monthly_need, max(0.0, available_for_goal + sum(r['monthly_cut'] for r in rows if r['category'] not in {'Debt minimum payments', 'Emergency buffer'})))), 2),
            "monthly_cut": 0.0,
            "why": "Monthly target; subject to feasibility",
        },
    ])

    # How much could be saved if every permitted flexible cut were used?
    maximum_monthly_capacity = (
        available_for_goal + total_cut_capacity
    )
    shortfall = max(monthly_need - maximum_monthly_capacity, 0.0)
    feasible = shortfall <= MIN_FEASIBILITY_GAP

    options = []
    if not feasible:
        if maximum_monthly_capacity > 0:
            longer_timeline = math.ceil(goal / maximum_monthly_capacity)
            options.append(
                f"Extend the timeline to about {longer_timeline} months."
            )

            affordable_goal = max(maximum_monthly_capacity, 0) * months
            options.append(
                f"Reduce the goal to about ₹{affordable_goal:,.0f}."
            )

        options.append(
            f"Increase reliable monthly income by about ₹{shortfall:,.0f}."
        )

        # Offer one possible protection trade-off.
        protected_options = sorted(
            protected,
            key=lambda category: (
                clean_spend.get(category, 0)
                * MAX_CUT.get(category, 0)
            ),
            reverse=True,
        )
        for category in protected_options:
            possible_cut = (
                clean_spend.get(category, 0)
                * MAX_CUT.get(category, 0)
            )
            if possible_cut > 0:
                options.append(
                    f"Allow a limited cut to {category} to free up "
                    f"up to ₹{possible_cut:,.0f} per month."
                )
                break

    # Explain the cost of protecting categories in terms of goal delay.
    tradeoffs = []
    for category in sorted(protected):
        possible_cut = (
            clean_spend.get(category, 0)
            * MAX_CUT.get(category, 0)
        )
        if possible_cut <= 0:
            continue

        with_protection = max(maximum_monthly_capacity, 0)
        without_protection = with_protection + possible_cut

        if with_protection > 0 and without_protection > 0:
            delay = (
                goal / with_protection
                - goal / without_protection
            )
            tradeoffs.append(
                f"Protecting {category} may add about "
                f"{delay:.1f} months compared with allowing its maximum cut."
            )
        elif without_protection > 0:
            tradeoffs.append(
                f"Protecting {category} makes this goal currently unreachable."
            )

    return {
        "rows": rows,
        "feasible": feasible,
        "monthly_need": round(monthly_need, 2),
        "shortfall": round(shortfall, 2),
        "buffer_target": buffer_target,
        "buffer_amount": round(buffer_amount, 2),
        "debt_minimums": round(float(debt_minimums), 2),
        "available_before_goal": round(available_for_goal, 2),
        "maximum_monthly_capacity": round(maximum_monthly_capacity, 2),
        "options": options[:3],
        "tradeoffs": tradeoffs,
        "goal_purpose": goal_purpose,
        "deadline": deadline,
    }


def build(spend, income, goal, months, protected=None, **kwargs):
    """Backward-compatible name used by the existing dashboard and chatbot."""
    return generate_budget(
        spend=spend,
        income=income,
        goal=goal,
        months=months,
        protected=protected,
        **kwargs,
    )


def propose_change(current_plan, changes, spend, income, new_income=None):
    """Create a before/after proposal. This function never saves anything.

    new_income (optional) previews an income change such as a salary hike:
    "before" uses income, "after" uses new_income.
    """
    allowed_fields = {
        "goal",
        "months",
        "protected",
        "buffer_target",
        "goal_purpose",
        "deadline",
        "debt_minimums",
    }
    unknown_fields = set(changes) - allowed_fields
    if unknown_fields:
        raise ValueError(
            f"Unsupported plan fields: {', '.join(sorted(unknown_fields))}"
        )

    proposed_plan = deepcopy(current_plan)
    proposed_plan.update(changes)

    before = generate_budget(spend, income, **current_plan)
    after_income = income if new_income is None else new_income
    after = generate_budget(spend, after_income, **proposed_plan)

    before_budgets = {
        row["category"]: row["budget"] for row in before["rows"]
    }
    after_budgets = {
        row["category"]: row["budget"] for row in after["rows"]
    }

    diff = []
    for category in sorted(set(before_budgets) | set(after_budgets)):
        old_value = before_budgets.get(category, 0.0)
        new_value = after_budgets.get(category, 0.0)
        diff.append({
            "category": category,
            "before": round(old_value, 2),
            "after": round(new_value, 2),
            "change": round(new_value - old_value, 2),
        })

    return {
        "plan": proposed_plan,
        "diff": diff,
        "feasible": after["feasible"],
        "shortfall": after["shortfall"],
        "options": after["options"],
        "budget": after,
        "income_before": round(float(income), 2),
        "income_after": round(float(after_income), 2),
    }


def confirm_change(proposal, save_callback):
    """The only budget-engine function that permits a proposed plan to save.

    save_callback is supplied by the UI and performs the actual database write.
    """
    if not proposal.get("feasible", False):
        raise ValueError("Cannot confirm an infeasible budget proposal.")

    plan = deepcopy(proposal["plan"])
    save_callback(plan)
    return plan


def payoff(debts, extra, method):
    """Return (months, total_interest), or None if debts aren't cleared in 50 years.

    debts: list of dictionaries with name, balance, apr and min_payment.
    """
    if method not in {"avalanche", "snowball"}:
        raise ValueError("Method must be 'avalanche' or 'snowball'.")
    if extra < 0:
        raise ValueError("Extra payment cannot be negative.")

    debt_list = [dict(debt) for debt in debts]
    if any(
        debt["balance"] < 0
        or debt["apr"] < 0
        or debt["min_payment"] < 0
        for debt in debt_list
    ):
        raise ValueError("Debt values cannot be negative.")

    monthly_pot = sum(
        debt["min_payment"] for debt in debt_list
    ) + extra
    total_interest = 0.0

    for month in range(1, 601):
        # Add monthly interest.
        for debt in debt_list:
            interest = debt["balance"] * debt["apr"] / 1200
            debt["balance"] += interest
            total_interest += interest

        remaining_payment = monthly_pot

        # Pay minimums first.
        for debt in debt_list:
            payment = min(
                debt["min_payment"],
                debt["balance"],
                remaining_payment,
            )
            debt["balance"] -= payment
            remaining_payment -= payment

        # Then apply extra money using the selected strategy.
        if method == "avalanche":
            ordered = sorted(
                debt_list, key=lambda debt: -debt["apr"]
            )
        else:
            ordered = sorted(
                debt_list, key=lambda debt: debt["balance"]
            )

        for debt in ordered:
            payment = min(remaining_payment, debt["balance"])
            debt["balance"] -= payment
            remaining_payment -= payment

        if all(debt["balance"] < 0.5 for debt in debt_list):
            return month, round(total_interest, 2)

    return None
