"""Streamlit state + privacy controls (Person 3).

Call init_state() once at the top of cashtrail_app.py. It loads the user's saved
budget, chat, preferences, debts and goals from SQLite into st.session_state the
first time, so a rerun or a page refresh doesn't wipe them.

Session keys (use these constants, don't invent new names for the same data):
    KEY_USER, KEY_BUDGET, KEY_CHAT, KEY_PREFS, KEY_DEBTS, KEY_GOALS, KEY_DEBT_PLAN
"""
from __future__ import annotations

import os

import streamlit as st

import cashtrail_db as db

KEY_USER = "user_id"
KEY_BUDGET = "ct_budget"
KEY_CHAT = "ct_chat_history"
KEY_PREFS = "ct_preferences"
KEY_DEBTS = "ct_debts"
KEY_GOALS = "ct_goals"
KEY_DEBT_PLAN = "ct_debt_plan"
_LOADED = "_ct_loaded"

NOTICE = ("CashTrail gives planning estimates to help you understand your money. "
          "It is not financial advice.")

WHAT_IS_SENT = """
**What the AI assistant sees.** When you use the chat, CashTrail sends OpenAI category
totals, merchant names, amounts and dates. UPI IDs, phone numbers, emails, card and
account numbers are masked before anything is sent. Every message sent is logged
on this machine so you can check it.

**What stays here.** Your statement, budget, goals and debts are stored in a local
database on this computer. *Delete my data* removes all of it, plus the message log.
"""


def init_state() -> None:
    db.init_db()
    ss = st.session_state
    if KEY_USER not in ss:
        # Login is future work: one local user per install for the demo.
        ss[KEY_USER] = os.getenv("CASHTRAIL_USER_ID", "local-user")
    if not ss.get(_LOADED):
        uid = ss[KEY_USER]
        ss[KEY_BUDGET] = db.load_budget_state(uid)
        ss[KEY_CHAT] = db.load_chat(uid)
        ss[KEY_PREFS] = db.get_preferences(uid)
        ss[KEY_DEBTS] = db.list_debts(uid)
        ss[KEY_GOALS] = db.list_goals(uid)
        ss[_LOADED] = True


def user_id() -> str:
    return st.session_state[KEY_USER]


def add_chat_message(role: str, content: str) -> None:
    st.session_state.setdefault(KEY_CHAT, []).append({"role": role, "content": content})
    db.append_chat(user_id(), role, content)


def save_confirmed_budget(budget) -> None:
    """The one place a budget is persisted. Call it from confirm_change()'s button."""
    db.save_budget_state(user_id(), budget)
    st.session_state[KEY_BUDGET] = db.load_budget_state(user_id())


def save_preference(key: str, value, scope: str = "permanent", expires_on=None) -> None:
    db.set_preference(user_id(), key, value, scope, expires_on)
    st.session_state[KEY_PREFS] = db.get_preferences(user_id())


def add_goal(purpose: str, amount: float, deadline, emergency_buffer: float = 0.0) -> int:
    gid = db.add_goal(user_id(), purpose, amount, deadline, emergency_buffer)
    st.session_state[KEY_GOALS] = db.list_goals(user_id())
    return gid


def render_notice() -> None:
    st.caption(NOTICE)


def render_privacy_panel() -> None:
    with st.expander("Your data and privacy"):
        st.markdown(WHAT_IS_SENT)
        try:
            from cashtrail_gateway import read_payload_log
            log = read_payload_log(user_id(), limit=5)
        except Exception:
            log = []
        if log and st.checkbox("Show the last messages sent to the AI"):
            st.json(log)
        sure = st.checkbox("I understand this permanently deletes my saved data", key="ct_del_confirm")
        if st.button("Delete my data", type="primary", disabled=not sure):
            uid = user_id()
            counts = db.delete_user_data(uid)
            try:
                from cashtrail_gateway import delete_user_logs
                counts["llm_log_lines"] = delete_user_logs(uid)
            except Exception:
                pass
            for k in list(st.session_state.keys()):
                if k != KEY_USER:
                    del st.session_state[k]
            st.success(f"Deleted: {sum(counts.values())} saved records.")
            st.rerun()
