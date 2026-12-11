"""Debt planner screen (Person 3). Call render_debt_planner() from a tab in cashtrail_app.py."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import cashtrail_db as db
from cashtrail_debt import (INTEREST_ASSUMPTION, Debt, DebtPlanError, as_budget_line,
                            compare, minimums_total)
from cashtrail_state import KEY_DEBT_PLAN, KEY_DEBTS, user_id

COLUMNS = ["name", "balance", "apr", "min_payment"]


def _rows_to_debts(df: pd.DataFrame) -> list[Debt]:
    debts = []
    for _, r in df.dropna(how="all").iterrows():
        if pd.isna(r.get("name")) or str(r.get("name")).strip() == "":
            continue
        for col in ("balance", "apr", "min_payment"):
            if pd.isna(r.get(col)):
                raise DebtPlanError(f"{r['name']}: fill in {col.replace('_', ' ')}.")
        debts.append(Debt(str(r["name"]).strip(), float(r["balance"]), float(r["apr"]),
                          float(r["min_payment"])))
    return debts


def render_debt_planner() -> None:
    st.subheader("Debt payoff plan")
    st.write("List what you owe. CashTrail compares paying the highest-interest debt first "
             "(avalanche) with paying the smallest debt first (snowball).")
    saved = st.session_state.get(KEY_DEBTS) or db.list_debts(user_id())
    df = pd.DataFrame(saved, columns=COLUMNS)
    edited = st.data_editor(
        df, num_rows="dynamic", key="ct_debt_editor",
        column_config={
            "name": st.column_config.TextColumn("Debt", help="e.g. Credit card, Gold loan"),
            "balance": st.column_config.NumberColumn("Balance (₹)", min_value=0, step=500),
            "apr": st.column_config.NumberColumn("Interest % per year", min_value=0, max_value=400),
            "min_payment": st.column_config.NumberColumn("Minimum per month (₹)", min_value=0, step=100),
        },
    )
    try:
        debts = _rows_to_debts(edited)
    except DebtPlanError as e:
        st.error(str(e))
        return
    mins = minimums_total(debts)
    payment = st.number_input("How much can go to debts each month (₹)", min_value=0.0,
                              value=float(max(mins, 0.0)), step=500.0,
                              help=f"At least the minimums: ₹{mins:,.0f}")

    if st.button("Save debts and compare plans"):
        try:
            plan = compare(debts, payment)
        except DebtPlanError as e:
            st.error(str(e))
            return
        db.replace_debts(user_id(), [d.__dict__ for d in debts])
        st.session_state[KEY_DEBTS] = db.list_debts(user_id())
        st.session_state[KEY_DEBT_PLAN] = {"plan": plan, "budget_line": as_budget_line(debts, payment)}

    stored = st.session_state.get(KEY_DEBT_PLAN)
    if not stored:
        st.caption(INTEREST_ASSUMPTION)
        return
    plan = stored["plan"]
    av, sb = plan["avalanche"], plan["snowball"]
    c1, c2 = st.columns(2)
    for col, res, label in ((c1, av, "Avalanche: highest interest first"),
                            (c2, sb, "Snowball: smallest balance first")):
        with col:
            st.markdown(f"**{label}**")
            if res.feasible:
                st.metric("Debt-free by", res.debt_free_date.strftime("%b %Y"), f"{res.months} months",
                          delta_color="off")
                st.metric("Total interest", f"₹{res.total_interest:,.0f}")
                st.caption("Order: " + " → ".join(res.order))
            else:
                st.warning(res.message)
    st.info(plan["why"])
    if av.feasible:
        sched = pd.DataFrame(av.schedule if plan["recommended"] == "avalanche" else sb.schedule)
        chart = sched.pivot_table(index="month", columns="debt", values="balance", aggfunc="sum").fillna(0)
        st.line_chart(chart, x_label="Month", y_label="Balance (₹)")
    line = stored["budget_line"]
    st.caption(f"Your budget will protect ₹{line['amount']:,.0f}/month for debt repayment "
               f"(minimums: ₹{line['minimum']:,.0f}).")
    st.caption(INTEREST_ASSUMPTION)


def render_debt_confirm(ctx: dict) -> None:
    """Show debt changes the chatbot proposed, with Confirm / Discard buttons.
    Put this under the chat. `ctx` is the same dict passed to cashtrail_chat.chat()."""
    from cashtrail_debt_tools import PROPOSAL_KEY, confirm_debt_changes, discard_debt_changes

    rows = ctx.get(PROPOSAL_KEY)
    if rows is None:
        return
    st.markdown("**Debt changes from the chat (not saved yet)**")
    before = pd.DataFrame(db.list_debts(user_id()), columns=COLUMNS)
    after = pd.DataFrame(rows, columns=COLUMNS)
    c1, c2 = st.columns(2)
    c1.caption("Saved now")
    c1.dataframe(before, hide_index=True)
    c2.caption("After this change")
    c2.dataframe(after, hide_index=True)
    b1, b2 = st.columns(2)
    if b1.button("Confirm debts", type="primary", key="ct_debt_confirm"):
        line = confirm_debt_changes(user_id(), ctx)
        st.session_state[KEY_DEBTS] = db.list_debts(user_id())
        st.session_state.pop(KEY_DEBT_PLAN, None)  # debt screen recalculates from saved debts
        st.session_state["ct_debt_budget_line"] = line
        st.rerun()
    if b2.button("Discard", key="ct_debt_discard"):
        discard_debt_changes(ctx)
        st.rerun()
