"""Kat in the real Streamlit app (headless). A scripted fake replaces OpenAI."""
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import cashtrail_db as db  # noqa: E402
import cashtrail_gateway as gw  # noqa: E402
from kat_fake_llm import FakeClient  # noqa: E402

REPO = Path(__file__).parent


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setattr(gw, "LOG_PATH", tmp_path / "log.jsonl")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(gw, "_client", FakeClient())
    db.init_db()


def sidebar_buttons(at):
    return {b.label: b for b in at.sidebar.button}


def test_kat_is_there_before_upload_and_handles_a_debt():
    at = AppTest.from_file(str(REPO / "cashtrail_app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("Kat" in m.value for m in at.sidebar.markdown)
    assert len(at.chat_input) == 1

    at.chat_input[0].set_value("I have a credit card debt of 45k at 42%, minimum 2250").run()
    assert not at.exception, at.exception
    buttons = sidebar_buttons(at)
    assert "Confirm debts" in buttons and db.list_debts("local-user") == []   # preview only

    buttons["Confirm debts"].click().run()
    assert not at.exception, at.exception
    assert [d["name"] for d in db.list_debts("local-user")] == ["Credit card"]

    at2 = AppTest.from_file(str(REPO / "cashtrail_app.py"), default_timeout=60).run()  # "refresh"
    assert any("credit card" in m.value.lower() for m in at2.sidebar.chat_message[0].markdown)


DATA_APP = textwrap.dedent(f"""
    import sys; sys.path.insert(0, {str(REPO)!r})
    import streamlit as st
    import cashtrail_engine as e, cashtrail_india as india, cashtrail_budget_ui as bui
    from cashtrail_state import init_state
    from cashtrail_kat_ui import render_kat
    init_state()
    raw = e.load_tables("test_statement.csv", open({str(REPO / 'test_statement.csv')!r}, "rb").read())[0][1]
    m = e.detect_columns(raw); tx, _ = e.build_transactions(raw, m); inc = e.extract_income(raw, m)
    tx["paid_for_friends"] = False; tx["repaid"] = float("nan"); tx, inc = india.apply_splits(tx, inc)
    scored, info = e.run_detection(tx, inc); end = e._to_date(raw[m["date"]]).max()
    st.session_state.setdefault("budget_income", 60000)
    if st.session_state.get("show_budget"):
        bui.render(scored, inc, end)
    spend, k_inc, plan, _ = bui.budget_context(scored, inc, end)
    render_kat({{"scored": scored, "spend": spend, "income": k_inc, "plan": plan, "insights": []}})
""")


def test_budget_change_preview_highlight_and_confirm(tmp_path):
    script = tmp_path / "data_app.py"
    script.write_text(DATA_APP.replace("60000", "45000"), encoding="utf-8")   # cuts needed, so protecting food changes rows
    at = AppTest.from_file(str(script), default_timeout=60).run()
    assert not at.exception, at.exception

    at.chat_input[0].set_value("don't touch food").run()
    assert not at.exception, at.exception
    assert at.session_state["show_budget"] is True                       # budget opened beside the chat
    assert any("Kat's preview" in m.value for m in at.markdown)           # preview next to the table
    assert db.load_budget_state("local-user") is None                    # nothing saved yet

    sidebar_buttons(at)["✅ Confirm"].click().run()
    assert not at.exception, at.exception
    saved = db.load_budget_state("local-user")
    assert "Food & Dining" in saved["protected"]
    assert "Food & Dining" in at.session_state["bud_protected"]           # form updated to match
    assert at.session_state["kat_changed"]                                # rows highlighted


def test_infeasible_preview_has_disabled_confirm(tmp_path):
    script = tmp_path / "data_app.py"
    script.write_text(DATA_APP.replace("60000", "45000"), encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=60).run()
    at.chat_input[0].set_value("don't touch food and shopping").run()
    assert not at.exception, at.exception
    assert sidebar_buttons(at)["✅ Confirm"].disabled is True
    assert any("Short by" in e.value for e in at.sidebar.error)


FULL_APP = textwrap.dedent(f"""
    import sys; sys.path.insert(0, {str(REPO)!r})
    import streamlit as st
    class _Upload:
        name = "test_statement.csv"
        _data = open({str(REPO / 'test_statement.csv')!r}, "rb").read()
        size = len(_data)
        def getvalue(self):
            return self._data
    st.file_uploader = lambda *a, **k: _Upload()          # the test tool can't upload files
    exec(compile(open({str(REPO / 'cashtrail_app.py')!r}, encoding='utf-8').read(), "cashtrail_app.py", "exec"))
""")


def test_full_app_with_statement_plan_button_and_kat(tmp_path):
    script = tmp_path / "full_app.py"
    script.write_text(FULL_APP, encoding="utf-8")
    at = AppTest.from_file(str(script), default_timeout=90).run()
    assert not at.exception, at.exception
    assert any("Analysed" in s.value for s in at.success)
    assert len(at.chat_input) == 1                                          # Kat still there with data

    next(b for b in at.button if "Plan a budget" in b.label).click().run()
    assert not at.exception, at.exception
    at.number_input(key="budget_income").set_value(45000).run()
    assert any("Your monthly budget" in m.value for m in at.markdown)

    at.chat_input[0].set_value("where did my money go?").run()
    assert not at.exception, at.exception
    replies = [m for m in at.sidebar.chat_message if m.name == "assistant"]
    assert "Why it matters" in replies[-1].markdown[0].value

    at.chat_input[0].set_value("don't touch food").run()
    assert not at.exception, at.exception
    sidebar_buttons(at)["✅ Confirm"].click().run()
    assert not at.exception, at.exception
    assert "Food & Dining" in db.load_budget_state("local-user")["protected"]
