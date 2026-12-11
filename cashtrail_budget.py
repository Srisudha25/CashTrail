"""Deterministic budget and debt maths. No LLM here."""
import math
import pandas as pd

# Largest share of a category that may be cut (defaults, not tuned). Unlisted = never cut.
MAX_CUT = {"Food & Dining": .5, "Shopping": .7, "Entertainment": .7, "Travel": .7, "Subscriptions": .6,
           "Groceries": .15, "Transport": .2, "Cash Withdrawal": .3, "Transfers to people": .2, "Other": .3}
BUFFER = .05  # share of income held back for emergencies


def baseline(scored, income, end):
    """Median spend per category and the LOWEST income of the last 3 complete months."""
    month = scored["date"].dt.to_period("M")
    months = sorted(month.unique())
    if len(months) > 1 and end.day < end.days_in_month:
        months = months[:-1]
    months = months[-3:]
    table = scored.groupby([month, "category"])["amount"].sum().unstack(fill_value=0)
    spend = table.reindex(months, fill_value=0).median()
    inc = 0.0
    if not income.empty:
        inc = income.groupby(income["date"].dt.to_period("M"))["amount"].sum().reindex(months, fill_value=0).min()
    return {c: round(float(v)) for c, v in spend.items() if v > 0}, round(float(inc))


def build(spend, income, goal, months, protected):
    cap = {c: v * MAX_CUT.get(c, 0) for c, v in spend.items() if c not in protected}
    total_cap = sum(cap.values())
    need = goal / months
    free = income * (1 - BUFFER) - sum(spend.values())
    gap = max(need - free, 0)
    share = min(gap / total_cap, 1) if total_cap else 0
    rows = []
    for c, v in sorted(spend.items(), key=lambda x: -x[1]):
        cut = cap.get(c, 0) * share
        why = ("You protected it" if c in protected else "Treated as essential" if c not in MAX_CUT
               else "Flexible, trimmed to fund the goal" if cut else "Flexible, no cut needed")
        rows.append({"category": c, "usual": v, "budget": round(v - cut), "why": why})
    best = free + total_cap
    short = max(need - best, 0)
    options = []
    if short > 0.5:
        if best > 0:
            options += [f"Take {math.ceil(goal / best)} months instead of {months}",
                        f"Lower the goal to ₹{best * months:,.0f}"]
        for c in sorted(protected, key=lambda c: -spend.get(c, 0) * MAX_CUT.get(c, 0))[:1]:
            gain = min(spend.get(c, 0) * MAX_CUT.get(c, 0), short)
            if gain:
                options.append(f"Unprotect {c}: closes ₹{gain:,.0f} of the monthly gap")
        options.append(f"Find ₹{short:,.0f} more income a month")
    prices = []
    for c in protected:
        gain = spend.get(c, 0) * MAX_CUT.get(c, 0)
        if not gain:
            continue
        if best > 0:
            delay = goal / best - goal / (best + gain)
            prices.append(f"Protecting {c} delays your fastest finish by {delay:.1f} months")
        elif best + gain > 0:
            prices.append(f"With {c} protected the goal can't be reached at all")
    return {"rows": rows, "feasible": short <= 0.5, "monthly_need": round(need), "shortfall": round(short),
            "options": options, "tradeoffs": prices}


def payoff(debts, extra, method):
    """debts: [{name, balance, apr, min_payment}]. Returns (months, interest) or None if never paid off."""
    d = [dict(x) for x in debts]
    pot = sum(x["min_payment"] for x in d) + extra
    interest = 0.0
    for month in range(1, 601):
        for x in d:
            i = x["balance"] * x["apr"] / 1200
            x["balance"] += i
            interest += i
        left = pot
        for x in d:
            pay = min(x["min_payment"], x["balance"], left)
            x["balance"] -= pay
            left -= pay
        key = (lambda x: -x["apr"]) if method == "avalanche" else (lambda x: x["balance"])
        for x in sorted(d, key=key):
            pay = min(left, x["balance"])
            x["balance"] -= pay
            left -= pay
        if all(x["balance"] < 0.5 for x in d):
            return month, round(interest)
    return None
