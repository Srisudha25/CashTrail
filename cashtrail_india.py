"""India-specific logic: narration parsing, payday/festival adjustments, split payments."""
import re
import pandas as pd

ALIASES = {r"bundl": "SWIGGY", r"swiggy": "SWIGGY", r"zomato|eternal ltd": "ZOMATO",
           r"ani tech\w*|olacabs": "OLA", r"uber": "UBER", r"roppen": "RAPIDO",
           r"kiranakart|zepto": "ZEPTO", r"blink commerce|grofers|blinkit": "BLINKIT",
           r"avenue supermart\w*|dmart": "DMART", r"innovative retail|bigbasket": "BIGBASKET",
           r"one ?97|paytm": "PAYTM", r"amazon|amzn": "AMAZON", r"flipkart": "FLIPKART",
           r"bigtree|bookmyshow": "BOOKMYSHOW"}
_SKIP = re.compile(r"^(upi|imps|neft|rtgs|pos|ecom|pur|dr|cr|p2a|p2m|p2p|to|by|mob|inb|txn|ref|"
                   r"payment|sbin|hdfc|icic|utib|ybl|okaxis)( (dr|cr))?$|^[a-z]{4}0\w{6}$|\d{5,}|^x+\d+$|@|^\[", re.I)
_BUSINESS = re.compile(r"\b(store|stores|mart|pvt|ltd|limited|traders?|enterprises?|services?|foods?|"
                       r"hotel|medicals?|agency|shop|centre|center|technologies|india|bank|bill|rent)\b", re.I)
FESTIVALS = {2026: {"Holi": "03-04", "Eid al-Fitr": "03-21", "Onam": "08-26", "Raksha Bandhan": "08-28",
                    "Ganesh Chaturthi": "09-14", "Dussehra": "10-20", "Diwali": "11-08"}}
DISCRETIONARY = ["Food & Dining", "Shopping", "Travel", "Entertainment"]
FESTIVAL_FACTOR, PAYDAY_FACTOR, PAYDAY_DAYS, MIN_UPLIFT = 0.80, 0.85, 6, 1.25
REFUND = re.compile(r"refund|reversal|\brev\b|cashback|chargeback", re.I)


def parse_narration(raw):
    """Return (channel, name, 'merchant' | 'person' | 'unknown')."""
    text = str(raw).strip()
    m = re.match(r"\W*(UPI|IMPS|NEFT|RTGS|POS|ECOM|ATM)", text, re.I)
    channel = m.group(1).upper() if m else "OTHER"
    for pattern, brand in ALIASES.items():
        if re.search(r"(?<![a-z])(" + pattern + r")(?![a-z])", text, re.I):
            return channel, brand, "merchant"
    if channel in ("POS", "ECOM"):
        words = [w for w in re.split(r"[^A-Za-z&]+", text)
                 if len(w) > 1 and not re.fullmatch(r"(?i)pos|ecom|pur|x+", w)]
        return channel, " ".join(words[:2]).upper() or "UNKNOWN", "merchant"
    parts = [p.strip() for p in re.split(r"[/\-*|:]+", re.sub(r"(?i)\bx{2,}\d*\b", " ", text))]
    name = next((p for p in parts if re.search("[A-Za-z]{2}", p) and not _SKIP.search(p)), "")
    name = " ".join(re.sub(r"[^A-Za-z& ]", " ", name).split()[:3]).upper() or "UNKNOWN"
    if channel == "ATM" or name == "UNKNOWN":
        return channel, name, "unknown"
    if _BUSINESS.search(name):
        return channel, name, "merchant"
    phone_vpa = re.search(r"(?<!\d)[6-9]\d{9}(-\d)?@", text)
    if phone_vpa or channel == "IMPS" or "P2A" in text.upper() or (channel == "UPI" and " " in name):
        return channel, name, "person"
    return channel, name, "unknown"


def apply_splits(tx, income):
    """Keep only your own share; drop the matching repayment from money in."""
    tx, income = tx.copy(), income.copy()
    tx["paid_amount"] = tx["amount"]
    for i, r in tx[tx["paid_for_friends"]].iterrows():
        repaid = r["repaid"] if pd.notna(r["repaid"]) and r["repaid"] > 0 else r["amount"]
        repaid = min(repaid, r["amount"])
        tx.loc[i, "amount"] = r["amount"] - repaid
        days = (income["date"] - r["date"]).dt.days
        match = income[days.between(0, 30) & ((income["amount"] - repaid).abs() < 1)]
        if len(match):
            income = income.drop(match.index[0])
    return tx[tx["amount"] > 0].reset_index(drop=True), income.reset_index(drop=True)


def split_hints(tx, income):
    people = income[income["party"] == "person"]
    def hint(r):
        if r["category"] not in ["Food & Dining", "Travel", "Entertainment"]:
            return ""
        near = people[(people["date"] - r["date"]).dt.days.between(0, 3)]
        return "Likely split" if near["amount"].between(.15 * r["amount"], .8 * r["amount"]).any() else ""
    return tx.apply(hint, axis=1)


def payday_uplift(tx, income):
    """Payday = largest credit each month. Compare discretionary spend per day inside vs outside."""
    none = (pd.Series(False, index=tx.index), "Payday: not enough income history (needs 2+ paydays).")
    if income.empty:
        return none
    paydays = income.loc[income.groupby(income["date"].dt.to_period("M"))["amount"].idxmax(), "date"]
    end = tx["date"].max()
    paydays = [p.normalize() for p in paydays if p <= end - pd.Timedelta(days=PAYDAY_DAYS - 1)]
    if len(paydays) < 2:
        return none
    days = pd.date_range(min(tx["date"].min(), paydays[0]).normalize(), end.normalize())
    daily = (tx[tx["category"].isin(DISCRETIONARY)].groupby(tx["date"].dt.normalize())["amount"]
             .sum().reindex(days, fill_value=0))
    windows = [pd.date_range(p, periods=PAYDAY_DAYS) for p in paydays]
    inside = days.isin(windows[0].append(windows[1:]))
    usual = daily[~inside].mean()
    if not usual or pd.isna(usual):
        return none
    uplift = daily[inside].mean() / usual
    repeats = sum(daily.reindex(w).mean() > usual for w in windows)
    real = uplift >= MIN_UPLIFT and repeats > len(windows) / 2
    note = (f"Payday: your discretionary spend is {uplift:.2f}x usual in the {PAYDAY_DAYS} days from payday "
            f"({repeats}/{len(windows)} cycles). " + ("Scores reduced there." if real else "No reduction."))
    return (tx["date"].dt.normalize().isin(days[inside]) if real else none[0]), note


def festival_for(date):
    for name, md in FESTIVALS.get(date.year, {}).items():
        gap = (pd.Timestamp(f"{date.year}-{md}") - date.normalize()).days
        if -1 <= gap <= (10 if name == "Diwali" else 3):
            return name
    return ""


def adjust_scores(tx, income):
    """Soften discretionary scores around payday/festivals. Never for duplicates or bursts."""
    in_payday, note = payday_uplift(tx, income)
    tx["base_score"], tx["adjustment"] = tx["risk_score"], ""
    protected = tx["why_flagged"].str.contains("Possible duplicate|on one day")
    for i in tx.index[tx["category"].isin(DISCRETIONARY) & ~protected & (tx["risk_score"] > 0)]:
        options = []
        fest = festival_for(tx.at[i, "date"])
        if fest:
            options.append((FESTIVAL_FACTOR, fest))
        if in_payday[i]:
            options.append((PAYDAY_FACTOR, "post-payday"))
        if options:  # strongest single reduction, never stacked
            factor, why = min(options)
            tx.at[i, "risk_score"] = round(tx.at[i, "base_score"] * factor, 1)
            tx.at[i, "adjustment"] = f"{why}: ×{factor}"
    missing = sorted(set(tx["date"].dt.year) - set(FESTIVALS))
    if missing:
        note += f" No festival calendar for {', '.join(map(str, missing))}, so none applied."
    return note
