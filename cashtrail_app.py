import pandas as pd
import plotly.express as px
import streamlit as st

import cashtrail_budget_ui as budget_ui
import cashtrail_india as india
from cashtrail_engine import (
    _to_date,
    HIGH_CUTOFF, MEDIUM_CUTOFF, SUPPORTED_TYPES,
    build_insights, build_report_xlsx, build_transactions, category_mom, category_summary,
    detect_columns, extract_income, load_tables, merchant_summary, monthly_summary,
    recurring_table, run_detection, weekday_summary,
)

st.set_page_config(page_title="CashTrail", page_icon="💸", layout="wide", initial_sidebar_state="expanded")
from cashtrail_state import init_state, render_notice, render_privacy_panel
from cashtrail_debt_ui import render_debt_planner
from cashtrail_kat_ui import render_kat

init_state()
render_notice()


def finish(data=None):
    """End every run the same way: debt planner, privacy panel, and Kat in the sidebar.
    Used instead of st.stop() so Kat is on screen for the whole session."""
    st.divider()
    render_debt_planner()
    render_privacy_panel()
    render_kat(data)
    st.stop()

st.title("💸 CashTrail")
st.caption("See where your money went, spot unusual spending, and get a risk score for every transaction. "
           "Account numbers, UPI IDs and phone numbers are masked before anything is displayed.")

# ---------------------------------------------------------------- upload (central)
st.subheader("1. Upload your transaction record")
uploaded = st.file_uploader(
    "Drop a bank statement here",
    type=SUPPORTED_TYPES,
    help="CSV, TSV, TXT, XLSX/XLS or JSON",
)

if uploaded is None:
    st.info("Upload a statement to begin. Supported formats: CSV, Excel and JSON.")
    a, b, c = st.columns(3)
    a.markdown("**Understand**  \nMonthly trends, category and merchant breakdowns, income vs spending.")
    b.markdown("**Detect**  \nIQR, Isolation Forest and rule checks combine into a 0–100 risk score per transaction.")
    c.markdown("**Act**  \nDownload a full report, then plan a budget around what you found.")
    st.caption("💬 Kat, your money assistant, is in the sidebar from the start. Ask anything, any time.")
    finish(None)

try:
    tables = load_tables(uploaded.name, uploaded.getvalue())
except Exception as e:
    st.error(f"Couldn't read this file: {e}")
    finish(None)

label = tables[0][0]
if len(tables) > 1:
    label = st.selectbox("Sheet / table", [t[0] for t in tables])
raw = dict(tables)[label]

# ---------------------------------------------------------------- column mapping
detected = detect_columns(raw)
NONE = "(none)"
with st.expander("Column mapping (auto-detected, change if wrong)"):
    cols = [NONE] + list(raw.columns)
    mapping, grid = {}, st.columns(3)
    names = {"date": "Date", "desc": "Description", "debit": "Debit / withdrawal",
             "credit": "Credit / deposit", "amount": "Amount (single column)", "type": "Dr/Cr indicator"}
    for i, (key, nice) in enumerate(names.items()):
        default = cols.index(detected[key]) if detected[key] in cols else 0
        choice = grid[i % 3].selectbox(nice, cols, index=default, key=f"map_{key}")
        mapping[key] = None if choice == NONE else choice

try:
    tx, notes = build_transactions(raw, mapping)
except Exception as e:
    st.error(str(e))
    finish(None)
for n in notes:
    st.caption(f"ℹ️ {n}")
if len(tx) < 10:
    st.warning("Fewer than 10 expense rows were found. Results will be unreliable.")

income = extract_income(raw, mapping)
end = _to_date(raw[mapping["date"]]).max()

with st.expander("Raw strings → clean merchants"):
    st.dataframe(tx[["raw", "channel", "merchant", "party", "category"]].drop_duplicates("raw"),
                 hide_index=True, width="stretch")

with st.expander("Split payments: did you pay for friends?"):
    st.caption("Tick the payment. Enter what you'll be repaid, or leave blank if all of it comes back.")
    pick = tx[["date", "merchant", "amount"]].assign(
        hint=india.split_hints(tx, income), paid_for_friends=False, repaid=float("nan"))
    edited = st.data_editor(pick, hide_index=True, width="stretch", disabled=["date", "merchant", "amount", "hint"],
                            key=f"split_{uploaded.name}_{uploaded.size}_{label}_{mapping}")
tx["paid_for_friends"], tx["repaid"] = edited["paid_for_friends"], edited["repaid"]
tx, income = india.apply_splits(tx, income)
if tx.empty:
    st.warning("Every payment is marked as repaid, so there is nothing to analyse.")
    finish(None)
if income.attrs.get("refunds"):
    st.caption(f"ℹ️ ₹{income.attrs['refunds']:,.0f} of refunds/reversals left out of money in.")
scored, info = run_detection(tx, income)
st.caption(f"ℹ️ {info['context']}")
if not info["isolation_forest_ran"]:
    st.warning("Fewer than 30 transactions: Isolation Forest was skipped and its weight moved to IQR and rules.")

monthly = monthly_summary(scored, income)
cats = category_summary(scored)
merchants = merchant_summary(scored)
recurring = recurring_table(scored)
insights = build_insights(scored, monthly, cats, income, end)
has_income = "income" in monthly.columns and monthly["income"].sum() > 0

st.success(f"Analysed {len(scored):,} transactions from {scored['date'].min():%d %b %Y} "
           f"to {scored['date'].max():%d %b %Y}.")

# ---------------------------------------------------------------- tabs
st.subheader("2. Your results")
tab_dash, tab_tx, tab_merch, tab_method = st.tabs(
    ["📊 Dashboard", "🚨 Transaction risk", "🏪 Merchant risk", "ℹ️ How scores work"])

ICON = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}
COLORS = {"High": "#E5484D", "Medium": "#F5A524", "Low": "#30A46C"}

# ================================================================ DASHBOARD
with tab_dash:
    high = int((scored["risk_level"] == "High").sum())
    med = int((scored["risk_level"] == "Medium").sum())
    n_months = max(monthly.shape[0], 1)
    total_spend = scored["amount"].sum()

    k = st.columns(6 if has_income else 5)
    k[0].metric("Total spend", f"₹{total_spend:,.0f}")
    k[1].metric("Avg per month", f"₹{total_spend / n_months:,.0f}")
    idx = 2
    if has_income:
        inc_total = monthly["income"].sum()
        k[2].metric("Money in", f"₹{inc_total:,.0f}")
        k[3].metric("Savings rate", f"{100 * (inc_total - total_spend) / inc_total:.0f}%")
        idx = 4
    k[idx].metric("🔴 High / 🟠 Medium", f"{high} / {med}")
    k[idx + 1].metric("Recurring / month", f"₹{recurring['typical_amount'].sum():,.0f}" if len(recurring) else "₹0")

    st.markdown("#### Key insights")
    for line in insights:
        st.markdown(f"- {line}")

    st.divider()
    r1a, r1b = st.columns([3, 2])
    with r1a:
        st.markdown("##### Monthly spending" + (" vs money in" if has_income else ""))
        long = monthly.melt(id_vars="month", value_vars=["spend", "income"] if has_income else ["spend"],
                            var_name="type", value_name="amount")
        long["type"] = long["type"].map({"spend": "Spending", "income": "Money in"})
        fig = px.bar(long, x="month", y="amount", color="type", barmode="group",
                     color_discrete_map={"Spending": "#6E56CF", "Money in": "#30A46C"},
                     labels={"amount": "₹", "month": "", "type": ""})
        fig.update_layout(margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, theme="streamlit", width="stretch")
    with r1b:
        st.markdown("##### Spending by category")
        fig = px.pie(cats, names="category", values="total_spend", hole=0.55)
        fig.update_traces(textposition="inside", textinfo="percent")
        fig.update_layout(margin=dict(t=10, b=10), legend=dict(font=dict(size=11)))
        st.plotly_chart(fig, theme="streamlit", width="stretch")

    r2a, r2b = st.columns(2)
    with r2a:
        st.markdown("##### Top 10 merchants by spend")
        top = merchants.nlargest(10, "total_spend").sort_values("total_spend")
        fig = px.bar(top, x="total_spend", y="merchant", orientation="h",
                     labels={"total_spend": "₹", "merchant": ""})
        fig.update_traces(marker_color="#6E56CF")
        fig.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig, theme="streamlit", width="stretch")
    with r2b:
        st.markdown("##### Which days you spend most")
        wk = weekday_summary(scored)
        fig = px.bar(wk, x="day", y="total_spend", labels={"total_spend": "₹", "day": ""})
        fig.update_traces(marker_color="#3E63DD")
        fig.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig, theme="streamlit", width="stretch")

    r3a, r3b = st.columns(2)
    with r3a:
        st.markdown("##### Category trend by month")
        piv = (scored.assign(month=scored["date"].dt.to_period("M").astype(str))
               .groupby(["month", "category"])["amount"].sum().reset_index())
        fig = px.bar(piv, x="month", y="amount", color="category", labels={"amount": "₹", "month": ""})
        fig.update_layout(margin=dict(t=10, b=10), legend=dict(font=dict(size=10)))
        st.plotly_chart(fig, theme="streamlit", width="stretch")
    with r3b:
        st.markdown("##### Transactions by risk level")
        counts = scored["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).reset_index()
        counts.columns = ["risk_level", "count"]
        fig = px.bar(counts, x="risk_level", y="count", color="risk_level", color_discrete_map=COLORS,
                     labels={"count": "Transactions", "risk_level": ""}, text="count")
        fig.update_layout(margin=dict(t=10, b=10), showlegend=False)
        st.plotly_chart(fig, theme="streamlit", width="stretch")

    st.divider()
    d1, d2 = st.columns(2)
    with d1:
        mom, cur, prev = category_mom(scored, end)
        st.markdown(f"##### What changed: {cur} vs {prev}" if mom is not None else "##### Month-on-month change")
        if mom is None:
            st.caption("Needs at least two months of data.")
        else:
            st.dataframe(mom, hide_index=True, width="stretch", column_config={
                "previous": st.column_config.NumberColumn(f"{prev} (₹)", format="₹%.0f"),
                "latest": st.column_config.NumberColumn(f"{cur} (₹)", format="₹%.0f"),
                "change": st.column_config.NumberColumn("Change (₹)", format="%+.0f"),
                "change_%": st.column_config.NumberColumn("Change %", format="%+.0f%%"),
            })
    with d2:
        st.markdown("##### Recurring payments")
        if recurring.empty:
            st.caption("No steady monthly payments found (needs 3+ months of similar amounts).")
        else:
            st.dataframe(recurring, hide_index=True, width="stretch", column_config={
                "typical_amount": st.column_config.NumberColumn("Per month (₹)", format="₹%.0f"),
                "yearly_cost": st.column_config.NumberColumn("Per year (₹)", format="₹%.0f"),
            })

# ================================================================ TRANSACTION RISK
with tab_tx:
    levels = st.multiselect("Show risk levels", ["High", "Medium", "Low"], default=["High", "Medium"])
    view = scored[scored["risk_level"].isin(levels)].sort_values("risk_score", ascending=False).copy()
    view["date"] = view["date"].dt.strftime("%d %b %Y")
    view["risk_level"] = view["risk_level"].map(ICON)
    view = view[["date", "merchant", "category", "amount", "iqr_score", "iso_score", "rule_score",
                 "base_score", "adjustment", "risk_score", "risk_level", "why_flagged", "pattern"]]
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.0f"),
            "iqr_score": st.column_config.NumberColumn("IQR", help="0-100"),
            "iso_score": st.column_config.NumberColumn("Isolation Forest", help="0-100"),
            "rule_score": st.column_config.NumberColumn("Rules", help="0-100"),
            "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"),
            "why_flagged": st.column_config.TextColumn("Why flagged", width="large"),
        },
    )

# ================================================================ MERCHANT RISK
with tab_merch:
    st.dataframe(
        merchants, hide_index=True, width="stretch",
        column_config={
            "total_spend": st.column_config.NumberColumn("Total spend (₹)", format="₹%.0f"),
            "avg_amount": st.column_config.NumberColumn("Avg (₹)", format="₹%.0f"),
            "merchant_risk": st.column_config.ProgressColumn("Merchant risk", min_value=0, max_value=100, format="%.1f"),
        },
    )
    st.caption("Merchant risk = 0.6 × highest transaction risk + 0.4 × average transaction risk.")

# ================================================================ METHOD
with tab_method:
    w = info["weights"]
    st.markdown(f"""
**Risk score (0–100)** = 100 × ( {w['iqr']:.2f} × IQR + {w['iso']:.2f} × Isolation Forest + {w['rules']:.2f} × Rules ),
where each detector outputs a value between 0 and 1.

| Detector | What it checks | Output |
|---|---|---|
| **IQR** | Is the amount above Q3 + 1.5×IQR for that merchant (or category / all spending when a merchant has fewer than 8 payments)? | 0 if normal; 0.4 at the fence, rising to 1.0 at 3×IQR beyond it |
| **Isolation Forest** | Is the mix of amount, weekday, day of month, merchant frequency and amount-vs-category unusual? (200 trees, needs ≥ 30 rows) | 0 if inlier; 0.3–1.0 by how isolated |
| **Rules** | Duplicate within 3 days, 3+ payments same merchant same day, large payment to one-time merchant, top 2% by value, large round amount, category spike vs earlier months | Strongest rule hit, +0.15 for each extra rule |

**Bands:** 🔴 High ≥ {HIGH_CUTOFF}, 🟠 Medium ≥ {MEDIUM_CUTOFF}, 🟢 Low below that.
Because weights are split across three detectors, a High score generally means at least two detectors agree.

**Recurring payments** are exempt from the Isolation Forest (IQR and rules still apply).

**Context:** discretionary scores are multiplied by 0.80 near festivals, or 0.85 after payday if your own spending
really rises then. Never for duplicates or same-day bursts. These factors are defaults, not tuned.

⚠️ A high score means "worth a look", not "wrong". Rent, EMIs and planned one-off purchases can legitimately score high.
""")

# ---------------------------------------------------------------- next steps
st.divider()
st.subheader("3. Next steps")
report = build_report_xlsx(scored, merchants, monthly, cats, recurring, insights, info)
b1, b2, _ = st.columns([1, 1, 2])
with b1:
    st.download_button("⬇️ Download report", report, file_name="cashtrail_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", width="stretch",
                       help="Excel workbook: summary, flagged transactions, merchants, categories, monthly trend")
with b2:
    plan_clicked = st.button("🧮 Plan a budget", width="stretch")
if plan_clicked:
    st.session_state.show_budget = True
if st.session_state.get("show_budget"):
    budget_ui.render(scored, income, end)

spend, kat_income, kat_plan, _ = budget_ui.budget_context(scored, income, end)
finish({"scored": scored, "spend": spend, "income": kat_income, "plan": kat_plan, "insights": insights})
