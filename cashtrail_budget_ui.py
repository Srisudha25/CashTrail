"""Streamlit budget UI (Person 2's screen, wired to Kat and shared storage).

Saving always goes through B.confirm_change() with save_plan() as the callback,
and save_plan() writes through cashtrail_state.save_confirmed_budget().
Chat lives in Kat's sidebar panel (cashtrail_kat_ui); this screen shows Kat's
pending preview beside the budget table with changed rows highlighted.
"""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import cashtrail_budget as B
import cashtrail_db as db
from cashtrail_chat import apply_expired_protections
from cashtrail_debt import Debt, minimums_total
from cashtrail_state import KEY_DEBT_PLAN, save_confirmed_budget, user_id

PURPOSES = ["General savings", "Emergency fund", "Travel", "Education",
            "Home", "Vehicle", "Debt-free milestone", "Other"]
HIGHLIGHT = "background-color: rgba(250, 204, 21, 0.28)"
PLAN_FIELDS = ("goal", "months", "protected", "buffer_target", "goal_purpose", "deadline", "debt_minimums")


def default_plan():
    return {
        "goal": 30000.0,
        "months": 12,
        "protected": [],
        "buffer_target": B.DEFAULT_BUFFER,
        "goal_purpose": "General savings",
        "deadline": (date.today() + timedelta(days=365)).isoformat(),
        "debt_minimums": 0.0,
    }


def save_plan(plan):
    """The only callback allowed to persist a budget plan (passed to B.confirm_change)."""
    save_confirmed_budget({k: plan.get(k) for k in PLAN_FIELDS})


def load_plan():
    """Saved plan merged over defaults, with expired temporary protections dropped."""
    db.init_db()
    plan = default_plan()
    saved = db.load_budget_state(user_id())
    if isinstance(saved, dict):
        plan.update({k: v for k, v in saved.items() if k in PLAN_FIELDS and v is not None})
    temp = db.get_preferences(user_id()).get("temporary_protections") or {}
    plan, _ = apply_expired_protections(plan, temp)
    return plan


def debt_reserve() -> float:
    """Monthly debt payment the budget must protect: saved debts' minimums, or the
    larger monthly amount the user chose in the debt planner."""
    rows = db.list_debts(user_id())
    mins = minimums_total([Debt(r["name"], r["balance"], r["apr"], r["min_payment"]) for r in rows]) if rows else 0.0
    chosen = (st.session_state.get(KEY_DEBT_PLAN) or {}).get("budget_line", {}).get("amount", 0.0)
    return round(max(mins, chosen if rows else 0.0), 2)


def income_default(base_income: float) -> float:
    override = db.get_preferences(user_id()).get("income_override")
    return float(override) if override is not None else float(base_income)


def budget_context(scored, income_df, end):
    """spend, income and plan exactly as the budget screen uses them, for Kat.
    Works whether or not the budget section is open."""
    s = st.session_state
    spend, base_income = B.baseline(scored, income_df, end)
    inc = s.get("budget_income")
    inc = float(inc) if inc and not s.get("_budget_resync") else income_default(base_income)
    plan = dict(s["plan"]) if "plan" in s else load_plan()
    plan["protected"] = [c for c in plan.get("protected", []) if c in spend]
    plan["debt_minimums"] = debt_reserve()
    return spend, inc, plan, base_income


def _sync_widgets(plan, inc, flexible):
    """Fill widget values from the plan on first show, or after Kat's change is confirmed."""
    s = st.session_state
    force = s.pop("_budget_resync", False)

    def put(key, value):
        if force or key not in s:
            s[key] = value

    put("budget_income", int(round(inc)))
    put("bud_purpose", plan.get("goal_purpose") or "General savings")
    put("bud_goal", float(plan.get("goal", 30000.0)))
    put("bud_months", max(1, min(600, int(plan.get("months", 12)))))
    try:
        dl = date.fromisoformat(str(plan.get("deadline")))
    except ValueError:
        dl = date.today() + timedelta(days=365)
    put("bud_deadline", dl)
    put("bud_buffer", int(round(float(plan.get("buffer_target", B.DEFAULT_BUFFER)) * 100)))
    put("bud_protected", [c for c in plan.get("protected", []) if c in flexible])


def _styled(df, changed):
    money = {c: "₹{:,.0f}" for c in ("usual", "budget", "monthly_cut", "before", "after") if c in df.columns}
    if "change" in df.columns:
        money["change"] = "{:+,.0f}"
    return df.style.apply(
        lambda r: [HIGHLIGHT if r["category"] in changed else "" for _ in r], axis=1).format(money)


def render(scored, income, end):
    st.subheader("4. Your budget")
    s = st.session_state
    spend, inc, plan, base_income = budget_context(scored, income, end)
    flexible_categories = [c for c in spend if c in B.MAX_CUT]
    _sync_widgets(plan, inc, flexible_categories)

    inc = st.number_input(
        "Monthly income you can count on (₹)", min_value=0, step=500, key="budget_income",
        help=f"Starts at your lowest of the last 3 complete months (₹{base_income:,.0f}), "
             "or the income you confirmed with Kat.",
    )
    if not inc:
        st.info("Enter a monthly income to build a budget. You can also tell Kat your usual income.")
        return

    st.markdown("#### Your savings goal")
    options = list(PURPOSES)
    if s["bud_purpose"] not in options:
        options.insert(0, s["bud_purpose"])
    purpose = st.selectbox("What are you saving for?", options, key="bud_purpose")
    col1, col2 = st.columns(2)
    goal = col1.number_input("Savings goal (₹)", min_value=1.0, step=1000.0, key="bud_goal")
    months = col2.number_input("Months to reach it", min_value=1, max_value=600, key="bud_months")
    deadline = st.date_input("Target date", key="bud_deadline")

    st.markdown("#### Your monthly priorities")
    buffer_percent = st.slider(
        "Emergency-buffer target (% of monthly income)", min_value=0, max_value=40, step=1, key="bud_buffer",
        help="This amount is set aside before calculating money available for the goal.")
    protected = st.multiselect("Protect these categories (don't cut them)", flexible_categories,
                               key="bud_protected")
    temp = db.get_preferences(user_id()).get("temporary_protections") or {}
    for c in protected:
        if c in temp:
            st.caption(f"⏳ {c} is protected until the end of {temp[c]}, then it becomes flexible again.")

    debt_minimums = plan["debt_minimums"]
    st.caption(f"💳 Debt payments reserved: ₹{debt_minimums:,.0f}/month, from your saved debts. "
               "Add or change debts in the Debt payoff plan below, or tell Kat.")

    current_plan = {
        "goal": float(goal), "months": int(months), "protected": list(protected),
        "buffer_target": buffer_percent / 100.0, "goal_purpose": purpose,
        "deadline": deadline.isoformat(), "debt_minimums": float(debt_minimums),
    }
    s.plan = current_plan

    result = B.build(spend, inc, **current_plan)
    proposal = (s.get("kat_ctx") or {}).get("proposal")
    changed_after_confirm = set(s.get("kat_changed") or [])

    left, right = (st.columns([3, 2]) if proposal else (st.container(), None))
    with left:
        st.markdown("#### Your monthly budget")
        st.caption(f"Goal: {purpose} · Target date: {deadline:%d %b %Y} · "
                   f"Emergency buffer: ₹{result['buffer_amount']:,.0f} · Debt reserved: ₹{debt_minimums:,.0f}")
        st.dataframe(_styled(pd.DataFrame(result["rows"]), changed_after_confirm), hide_index=True,
                     width="stretch")
        if changed_after_confirm:
            st.caption("Highlighted rows changed with your last confirmed change.")
        if not result["feasible"]:
            st.error(f"This plan falls short by ₹{result['shortfall']:,.0f} per month. Consider these trade-offs:\n\n"
                     + "\n".join(f"- {option}" for option in result["options"]))
        for line in result["tradeoffs"]:
            st.caption(f"⚖️ {line}")

    if right is not None:
        with right:
            st.markdown("#### Kat's preview (not saved)")
            diff = pd.DataFrame(proposal["diff"])
            changed = set(proposal.get("changed_categories") or [])
            st.dataframe(_styled(diff, changed), hide_index=True, width="stretch")
            if proposal.get("income_after") != proposal.get("income_before"):
                st.caption(f"Income: ₹{proposal['income_before']:,.0f} → ₹{proposal['income_after']:,.0f}")
            if proposal["feasible"]:
                st.success("This preview works. Confirm it in Kat's panel.")
            else:
                st.error(f"Short by ₹{proposal['shortfall']:,.0f}/month. Ask Kat to pick one of the options.")
            st.caption(f"Why it matters: {proposal.get('why', '')}")

    # Saving always passes through the budget engine's confirmation function.
    save_proposal = B.propose_change(current_plan, {}, spend, inc)
    if st.button("Confirm & save this budget", disabled=not result["feasible"]):
        try:
            B.confirm_change(save_proposal, save_plan)
            s.pop("kat_changed", None)
            st.success("Your budget has been saved.")
        except ValueError as exc:
            st.error(str(exc))
    st.caption("💬 Ask Kat in the sidebar to change this plan, e.g. \"don't touch food till March\" "
               "or \"I got a ₹5k raise\".")
