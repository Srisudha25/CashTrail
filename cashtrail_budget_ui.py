import json
import os
import sqlite3

import pandas as pd
import streamlit as st

import cashtrail_budget as B
import cashtrail_chat as C

DB = "cashtrail.db"


def db(sql, args=()):
    con = sqlite3.connect(DB)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS plans(user_id TEXT PRIMARY KEY, plan TEXT)")
        out = con.execute(sql, args).fetchall()
    con.close()
    return out


def render(scored, income, end):
    st.subheader("4. Your budget")
    spend, base_income = B.baseline(scored, income, end)
    inc = st.number_input("Monthly income you can count on (₹)", 0, value=int(base_income), step=500,
                          help="Starts at your lowest of the last 3 complete months")
    if not inc:
        st.info("Enter a monthly income to build a budget.")
        return
    saved = db("SELECT plan FROM plans WHERE user_id=?", ("local",))
    s = st.session_state
    if "plan" not in s:
        s.plan = json.loads(saved[0][0]) if saved else {"goal": 30000.0, "months": 12, "protected": []}
    a, b = st.columns(2)
    goal = a.number_input("Savings goal (₹)", 1.0, value=float(s.plan["goal"]), step=1000.0)
    months = b.number_input("Months to reach it", 1, 600, int(s.plan["months"]))
    flexible = [c for c in spend if c in B.MAX_CUT]
    protected = st.multiselect("Don't touch these", flexible, [c for c in s.plan["protected"] if c in flexible])
    form = {"goal": goal, "months": months, "protected": protected}
    if form != s.plan:
        s.plan = form
        s.pop("proposal", None)

    result = B.build(spend, inc, **s.plan)
    st.dataframe(pd.DataFrame(result["rows"]), hide_index=True, width="stretch")
    if not result["feasible"]:
        st.error(f"This plan falls short by ₹{result['shortfall']:,} a month. Your options:\n\n"
                 + "\n".join(f"- {o}" for o in result["options"]))
    for line in result["tradeoffs"]:
        st.caption(f"⚖️ {line}")
    if st.button("Save this budget"):
        db("INSERT OR REPLACE INTO plans VALUES(?,?)", ("local", json.dumps(s.plan)))
        st.success("Saved.")

    with st.expander("Debt payoff: avalanche vs snowball"):
        debts = st.data_editor(pd.DataFrame({"name": ["Credit card"], "balance": [0.0], "apr": [36.0],
                                             "min_payment": [0.0]}), num_rows="dynamic", hide_index=True)
        extra = st.number_input("Extra you can pay each month (₹)", 0, step=500)
        rows = debts.dropna().query("balance > 0").to_dict("records")
        if rows:
            for method, why in [("avalanche", "highest interest first, usually cheapest"),
                                ("snowball", "smallest balance first, quicker early wins")]:
                r = B.payoff(rows, extra, method)
                if r:
                    when = pd.Timestamp.today() + pd.DateOffset(months=r[0])
                    st.write(f"**{method.title()}** ({why}): debt-free {when:%b %Y}, interest ₹{r[1]:,}")
                else:
                    st.write(f"**{method.title()}**: not paid off in 50 years. Pay more each month.")

    st.markdown("#### Ask about your budget")
    if not (os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_MODEL")):
        st.info("To enable chat, add OPENAI_API_KEY and OPENAI_MODEL to a .env file and restart.")
    else:
        st.caption("Your messages, category totals, amounts and merchant names go to OpenAI. "
                   "Detected people's names and account details are masked.")
        history = s.setdefault("history", [])
        question = st.chat_input("e.g. Don't touch food, cut shopping")
        if question:
            history.append({"role": "user", "content": question})
            ctx = {"scored": scored, "spend": spend, "income": inc, "plan": s.plan}
            try:
                history.append({"role": "assistant", "content": C.chat(history, ctx)})
                if "proposal" in ctx:
                    s.proposal = ctx["proposal"]
            except Exception as e:
                st.error(f"Chat failed: {e}")
        for m in history:
            st.chat_message(m["role"]).write(m["content"])
        if "proposal" in s:
            new = B.build(spend, inc, **s.proposal)
            diff = pd.DataFrame(result["rows"])[["category", "budget"]].rename(columns={"budget": "before"})
            diff["after"] = [r["budget"] for r in new["rows"]]
            st.write("**Proposed change**", s.proposal)
            st.dataframe(diff, hide_index=True)
            if st.button("Confirm change", disabled=not new["feasible"]):
                s.plan = s.pop("proposal")
                db("INSERT OR REPLACE INTO plans VALUES(?,?)", ("local", json.dumps(s.plan)))
                st.rerun()

    if st.button("Delete my saved data"):
        db("DELETE FROM plans WHERE user_id=?", ("local",))
        if os.path.exists(C.LOG):
            os.remove(C.LOG)
        for k in ("plan", "proposal", "history"):
            s.pop(k, None)
        st.rerun()
