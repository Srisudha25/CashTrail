"""Streamlit budget UI. All plan persistence goes through B.confirm_change."""
import json
import os
import sqlite3
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import cashtrail_budget as B
import cashtrail_chat as C

DB = "cashtrail.db"


def db(sql, args=()):
    con = sqlite3.connect(DB)
    try:
        with con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS plans(user_id TEXT PRIMARY KEY, plan TEXT)"
            )
            out = con.execute(sql, args).fetchall()
        return out
    finally:
        con.close()


def _save_plan(plan):
    """The only UI callback allowed to persist a budget plan."""
    db(
        "INSERT OR REPLACE INTO plans(user_id, plan) VALUES(?, ?)",
        ("local", json.dumps(plan, ensure_ascii=False)),
    )


def _default_plan():
    return {
        "goal": 30000.0,
        "months": 12,
        "protected": [],
        "buffer_target": B.DEFAULT_BUFFER,
        "goal_purpose": "General savings",
        "deadline": (date.today() + timedelta(days=365)).isoformat(),
        "debt_minimums": 0.0,
    }


def _load_plan():
    saved = db("SELECT plan FROM plans WHERE user_id=?", ("local",))
    if not saved:
        return _default_plan()
    try:
        plan = json.loads(saved[0][0])
        defaults = _default_plan()
        defaults.update(plan)
        # Normalize date values for date_input and JSON persistence.
        if not defaults.get("deadline"):
            defaults["deadline"] = _default_plan()["deadline"]
        return defaults
    except (TypeError, ValueError, json.JSONDecodeError):
        return _default_plan()


def render(scored, income, end):
    st.subheader("4. Your budget")
    spend, base_income = B.baseline(scored, income, end)

    inc = st.number_input(
        "Monthly income you can count on (₹)",
        min_value=0,
        value=max(0, int(base_income)),
        step=500,
        help="Starts at your lowest of the last 3 complete months.",
        key="budget_income",
    )
    if not inc:
        st.info("Enter a monthly income to build a budget.")
        return

    s = st.session_state
    if "plan" not in s:
        s.plan = _load_plan()
    plan = dict(s.plan)

    st.markdown("#### Your savings goal")
    purpose_options = [
        "General savings", "Emergency fund", "Travel", "Education",
        "Home", "Vehicle", "Debt-free milestone", "Other"
    ]
    current_purpose = plan.get("goal_purpose", "General savings")
    purpose_index = (
        purpose_options.index(current_purpose)
        if current_purpose in purpose_options else 0
    )
    purpose = st.selectbox(
        "What are you saving for?",
        purpose_options,
        index=purpose_index,
    )
    col1, col2 = st.columns(2)
    goal = col1.number_input(
        "Savings goal (₹)", min_value=1.0,
        value=float(plan.get("goal", 30000.0)), step=1000.0
    )
    months = col2.number_input(
        "Months to reach it", min_value=1, max_value=600,
        value=max(1, min(600, int(plan.get("months", 12))))
    )
    deadline_default = date.fromisoformat(plan["deadline"])
    deadline = st.date_input("Target date", value=deadline_default)

    st.markdown("#### Your monthly priorities")
    buffer_percent = st.slider(
        "Emergency-buffer target (% of monthly income)",
        min_value=0, max_value=40,
        value=int(round(float(plan.get("buffer_target", B.DEFAULT_BUFFER)) * 100)),
        step=1,
        help="This amount is set aside before calculating money available for the goal."
    )
    buffer_target = buffer_percent / 100.0

    flexible_categories = [c for c in spend if c in B.MAX_CUT]
    protected_default = [
        c for c in plan.get("protected", []) if c in flexible_categories
    ]
    protected = st.multiselect(
        "Protect these categories (don't cut them)",
        flexible_categories,
        default=protected_default,
    )

    # Debt editor is above budget generation so minimum payments are reserved
    # in the budget engine, not merely shown in the payoff simulator.
    with st.expander("Debt details and payoff strategy", expanded=False):
        debt_seed = s.get(
            "budget_debts",
            [{"name": "Credit card", "balance": 0.0, "apr": 36.0, "min_payment": 0.0}],
        )
        debts = st.data_editor(
            pd.DataFrame(debt_seed),
            num_rows="dynamic",
            hide_index=True,
            key="budget_debt_editor",
            column_config={
                "name": st.column_config.TextColumn("Debt name"),
                "balance": st.column_config.NumberColumn("Balance (₹)", min_value=0.0),
                "apr": st.column_config.NumberColumn("APR (%)", min_value=0.0),
                "min_payment": st.column_config.NumberColumn("Monthly minimum (₹)", min_value=0.0),
            },
        )
        debt_rows = debts.dropna(subset=["name"]).to_dict("records")
        debt_rows = [
            {
                "name": str(row.get("name", "Debt")),
                "balance": max(0.0, float(row.get("balance", 0) or 0)),
                "apr": max(0.0, float(row.get("apr", 0) or 0)),
                "min_payment": max(0.0, float(row.get("min_payment", 0) or 0)),
            }
            for row in debt_rows
        ]
        s.budget_debts = debt_rows
        debt_minimums = round(sum(row["min_payment"] for row in debt_rows), 2)
        extra = st.number_input(
            "Extra you can pay toward debt each month (₹)",
            min_value=0, step=500, key="budget_extra_debt"
        )
        payoff_rows = [row for row in debt_rows if row["balance"] > 0]
        if payoff_rows:
            for method, why in [
                ("avalanche", "highest interest first, usually cheapest"),
                ("snowball", "smallest balance first, quicker early wins"),
            ]:
                outcome = B.payoff(payoff_rows, extra, method)
                if outcome:
                    when = pd.Timestamp.today() + pd.DateOffset(months=outcome[0])
                    st.write(
                        f"**{method.title()}** ({why}): debt-free "
                        f"{when:%b %Y}, interest ₹{outcome[1]:,.0f}"
                    )
                else:
                    st.write(
                        f"**{method.title()}**: not paid off in 50 years. "
                        "Consider increasing payments."
                    )
        else:
            st.caption("Add a debt balance to compare payoff strategies.")

    current_plan = {
        "goal": float(goal),
        "months": int(months),
        "protected": list(protected),
        "buffer_target": float(buffer_target),
        "goal_purpose": purpose,
        "deadline": deadline.isoformat(),
        "debt_minimums": float(debt_minimums),
    }
    s.plan = current_plan

    result = B.build(spend, inc, **current_plan)
    st.markdown("#### Your proposed monthly budget")
    st.caption(
        f"Goal: {purpose} · Target date: {deadline:%d %b %Y} · "
        f"Emergency buffer: ₹{result['buffer_amount']:,.0f} · "
        f"Debt minimums reserved: ₹{debt_minimums:,.0f}"
    )
    st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, width="stretch")
    if not result["feasible"]:
        st.error(
            f"This plan falls short by ₹{result['shortfall']:,.0f} per month. "
            "Consider these trade-offs:\n\n"
            + "\n".join(f"- {option}" for option in result["options"])
        )
    for line in result["tradeoffs"]:
        st.caption(f"⚖️ {line}")

    # Saving always passes through the budget engine's confirmation function.
    save_proposal = B.propose_change(current_plan, {}, spend, inc)
    if st.button("Confirm & save this budget", disabled=not result["feasible"]):
        try:
            B.confirm_change(save_proposal, _save_plan)
            st.success("Your budget has been saved.")
        except ValueError as exc:
            st.error(str(exc))

    st.markdown("#### Ask about your budget")
    if not (os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_MODEL")):
        st.info(
            "To enable chat, add OPENAI_API_KEY and OPENAI_MODEL to a .env file "
            "and restart the app."
        )
    else:
        st.caption(
            "Your messages, category totals, amounts and merchant names go to "
            "OpenAI. Detected people's names and account details are masked."
        )
        history = s.setdefault("history", [])
        question = st.chat_input("e.g. Don't touch food, cut shopping")
        if question:
            history.append({"role": "user", "content": question})
            ctx = {
                "scored": scored,
                "spend": spend,
                "income": inc,
                "plan": current_plan,
            }
            try:
                answer = C.chat(history, ctx)
                history.append({"role": "assistant", "content": answer})
                if ctx.get("proposal"):
                    s.proposal = ctx["proposal"]
            except Exception as exc:
                st.error(f"Chat failed: {exc}")

        for message in history:
            st.chat_message(message["role"]).write(message["content"])

        if s.get("proposal"):
            proposal = s.proposal
            st.markdown("#### Review proposed change")
            st.write("**Proposed settings**", proposal["plan"])
            st.dataframe(pd.DataFrame(proposal["diff"]), hide_index=True)
            if not proposal["feasible"]:
                st.error(
                    f"Proposed budget is short by ₹{proposal['shortfall']:,.0f} "
                    "per month.\n\n"
                    + "\n".join(f"- {x}" for x in proposal["options"])
                )
            if st.button(
                "Confirm proposed change",
                disabled=not proposal["feasible"],
                key="confirm_chat_budget_change",
            ):
                try:
                    B.confirm_change(proposal, _save_plan)
                    s.plan = dict(proposal["plan"])
                    s.pop("proposal", None)
                    st.success("Change confirmed and saved.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    if st.button("Delete my saved data"):
        db("DELETE FROM plans WHERE user_id=?", ("local",))
        if os.path.exists(C.LOG):
            os.remove(C.LOG)
        for key in ("plan", "proposal", "history", "budget_debts"):
            s.pop(key, None)
        st.rerun()
