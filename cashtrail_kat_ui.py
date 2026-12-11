"""Kat's panel: always in the sidebar, from before the first upload to the end of the session.

- Chat history is saved (cashtrail_state.add_chat_message), so a refresh keeps it.
- Budget and debt previews appear here with Confirm / Discard buttons. Only these
  buttons save. Kat (the model) cannot press them.
"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

import cashtrail_budget_ui as budget_ui
import cashtrail_chat as K
import cashtrail_db as db
from cashtrail_debt_ui import render_debt_confirm
from cashtrail_state import KEY_CHAT, add_chat_message, user_id

CTX_KEY = "kat_ctx"
MAX_MESSAGES = int(os.getenv("KAT_MAX_MESSAGES_PER_SESSION", "40"))
HIGHLIGHT = "background-color: rgba(250, 204, 21, 0.28)"
SUGGEST_NO_DATA = ["What can you help me with?", "I have a credit card debt",
                   "How does CashTrail keep my data safe?"]
SUGGEST_DATA = ["Where did most of my money go?", "Don't touch food, cut shopping",
                "I want to save ₹50,000 in 10 months", "Any unusual payments?"]
FAILED = "Something went wrong on my side. Your data wasn't changed. Please try again."


def _has_key() -> bool:
    from cashtrail_gateway import has_api_key
    return has_api_key()


def kat_ctx() -> dict:
    return st.session_state.setdefault(CTX_KEY, {})


def update_ctx(data: dict | None) -> dict:
    """Refresh the data Kat sees on every run. Previews already in ctx are kept."""
    ctx = kat_ctx()
    ctx["user_id"] = user_id()
    for k in ("scored", "spend", "income", "plan", "insights"):
        ctx[k] = (data or {}).get(k)
    return ctx


def _greeting(has_data: bool) -> str:
    if has_data:
        return ("Hi, I'm Kat 👋 I've read your statement. Ask me where your money went, tell me what you "
                "won't give up, set a savings goal, or tell me about a loan, and I'll reshape your plan.")
    return ("Hi, I'm Kat 👋 Upload a bank statement and I'll explain your spending and help you plan a "
            "budget. You can already tell me about any debts or loans.")


def _send(prompt: str, ctx: dict) -> None:
    s = st.session_state
    if s.get("kat_sent", 0) >= MAX_MESSAGES:
        s["kat_flash"] = ("warning", f"You've reached {MAX_MESSAGES} messages this session, a limit that keeps "
                                     "API costs in check. Refresh the page to start a new session.")
        return
    s["kat_sent"] = s.get("kat_sent", 0) + 1
    add_chat_message("user", prompt)
    history = s.get(KEY_CHAT, [])
    with st.spinner("Kat is thinking…"):
        try:
            reply = K.chat(history, ctx)
        except Exception:
            reply = FAILED
    add_chat_message("assistant", reply or K.EMPTY_REPLY)
    if ctx.get("proposal"):
        s["show_budget"] = True  # open the budget so the preview shows beside the table


def _render_budget_preview(ctx: dict) -> None:
    p = ctx.get("proposal")
    if not p:
        return
    st.markdown("**📝 Budget preview (not saved)**")
    changed = set(p.get("changed_categories") or [])
    diff = pd.DataFrame(p["diff"])
    rows = (diff[diff["category"].isin(changed)] if changed else diff)[["category", "after", "change"]]
    st.dataframe(rows.style.apply(lambda r: [HIGHLIGHT for _ in r], axis=1)
                 .format({"after": "₹{:,.0f}", "change": "{:+,.0f}"}),
                 hide_index=True, width="stretch",
                 column_config={"category": "Changed", "after": "New ₹/month", "change": "Change"})
    if p.get("income_after") != p.get("income_before"):
        st.caption(f"Income: ₹{p['income_before']:,.0f} → ₹{p['income_after']:,.0f}")
    temp = (p.get("meta") or {}).get("temporary") or {}
    for c, until in temp.items():
        st.caption(f"⏳ {c} protected until the end of {until}")
    if not p["feasible"]:
        st.error(f"Short by ₹{p['shortfall']:,.0f}/month. Pick an option with Kat:\n\n"
                 + "\n".join(f"- {o}" for o in p["options"]))
    st.caption(f"Why it matters: {p.get('why', '')}")
    c1, c2 = st.columns(2)
    if c1.button("✅ Confirm", key="kat_confirm", type="primary", disabled=not p["feasible"],
                 help=None if p["feasible"] else "Can't save a plan that doesn't add up. Pick an option first."):
        try:
            res = K.confirm_budget_proposal(ctx, budget_ui.save_plan)
        except ValueError as e:
            st.error(str(e))
        else:
            s = st.session_state
            s["plan"] = res["plan"]
            s["_budget_resync"] = True
            s["kat_changed"] = res["changed_categories"]
            s["kat_flash"] = ("success", "Saved. Your budget is updated.")
            add_chat_message("assistant", "Done, that change is saved to your budget ✅")
            st.rerun()
    if c2.button("Discard", key="kat_discard"):
        K.discard_budget_proposal(ctx)
        add_chat_message("assistant", "Okay, I've thrown that preview away. Nothing changed.")
        st.rerun()


def render_kat(data: dict | None) -> None:
    """Call once at the end of every run of cashtrail_app.py."""
    s = st.session_state
    ctx = update_ctx(data)
    with st.sidebar:
        st.markdown("## 🐾 Kat")
        st.caption("Your CashTrail money assistant")
        flash = s.pop("kat_flash", None)
        if flash:
            getattr(st, flash[0])(flash[1])
        if not _has_key():
            st.info("Kat needs an AI key. Add GROQ_API_KEY (or OPENAI_API_KEY) to your .env file and restart the app.")
            return

        history = s.setdefault(KEY_CHAT, [])
        box = st.container(height=420)
        with box:
            if not history:
                st.chat_message("assistant", avatar="🐾").write(_greeting(data is not None))
            for m in history:
                st.chat_message(m["role"], avatar="🐾" if m["role"] == "assistant" else None).write(m["content"])

        picked = None
        if not history:
            for i, text in enumerate(SUGGEST_DATA if data else SUGGEST_NO_DATA):
                if st.button(text, key=f"kat_suggest_{i}", width="stretch"):
                    picked = text
        prompt = st.chat_input("Message Kat…", key="kat_input") or picked
        if prompt:
            _send(prompt, ctx)
            st.rerun()

        _render_budget_preview(ctx)
        render_debt_confirm(ctx)

        st.caption("Kat sends the AI provider your messages, category totals, merchant names and amounts. UPI IDs, "
                   "phone, account, card, Aadhaar and PAN numbers, and the names of people you pay, are "
                   "masked first. Planning estimates, not financial advice.")
        u = K.usage_summary(user_id())
        if u["calls"]:
            st.caption(f"AI use so far: {u['calls']} calls · {u['prompt_tokens'] + u['completion_tokens']:,} "
                       f"tokens · about ${u['usd']:.4f}")
        if history and st.button("Clear chat", key="kat_clear"):
            db.clear_chat(user_id())
            s[KEY_CHAT] = []
            K.discard_budget_proposal(ctx)
            st.rerun()
