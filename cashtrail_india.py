"""India-specific narration parsing, payday/festival adjustments and split payments."""
import re
import pandas as pd

# Match distinctive merchant strings before attempting generic UPI counterparty parsing.
ALIASES = {
    r"bundl|swiggy": "SWIGGY", r"zomato|eternal ltd": "ZOMATO",
    r"ani tech\w*|olacabs": "OLA", r"uber": "UBER", r"roppen|rapido": "RAPIDO",
    r"kiranakart|zepto": "ZEPTO", r"blink commerce|grofers|blinkit": "BLINKIT",
    r"avenue supermart\w*|dmart": "DMART", r"innovative retail|bigbasket": "BIGBASKET",
    r"one ?97|paytm": "PAYTM", r"amazon|amzn": "AMAZON", r"flipkart": "FLIPKART",
    r"bigtree|bookmyshow": "BOOKMYSHOW", r"mcdonald'?s|mcdonalds": "MCDONALD'S",
    r"bmtc|bangalore metropolitan transport": "BMTC", r"ksrtc": "KSRTC",
    r"metro rail|namma metro": "NAMMA METRO", r"domino'?s|dominos": "DOMINO'S",
    r"burger king": "BURGER KING", r"starbucks": "STARBUCKS", r"kfc": "KFC",
}
_SKIP_WORDS = {
    "UPI", "IMPS", "NEFT", "RTGS", "POS", "ECOM", "PUR", "DR", "CR", "P2A", "P2M", "P2P",
    "TO", "BY", "MOB", "INB", "TXN", "REF", "PAYMENT", "PAYMNT", "TRANSFER", "WDL", "TFR",
    "WITHDRAWAL", "DEBIT", "CREDIT", "BANK", "HDFC", "ICIC", "SBIN", "UTIB", "YBL", "OKAXIS",
    "AXIS", "SBI", "INDIA", "LIMITED", "LTD", "PRIVATE", "PVT", "ACCOUNT", "A/C",
}
_BUSINESS = re.compile(r"\b(store|stores|mart|pvt|ltd|limited|traders?|enterprises?|services?|foods?|hotel|medicals?|agency|shop|centre|center|technologies|india|bank|bill|rent|restaurant|cafe)\b", re.I)
FESTIVALS = {2026: {"Holi": "03-04", "Eid al-Fitr": "03-21", "Onam": "08-26", "Raksha Bandhan": "08-28", "Ganesh Chaturthi": "09-14", "Dussehra": "10-20", "Diwali": "11-08"}}
DISCRETIONARY = ["Food & Dining", "Shopping", "Travel", "Entertainment"]
FESTIVAL_FACTOR, PAYDAY_FACTOR, PAYDAY_DAYS, MIN_UPLIFT = 0.80, 0.85, 6, 1.25
REFUND = re.compile(r"refund|reversal|\brev\b|cashback|chargeback", re.I)


def _clean_segment(value):
    value = re.sub(r"(?i)\b(?:UPI|IMPS|NEFT|RTGS|POS|ECOM|PUR|DR|CR|P2A|P2M|P2P|WDL|TFR)\b", " ", value)
    value = re.sub(r"[A-Z]{2,}\d{2,}[A-Z0-9]*", " ", value, flags=re.I)
    value = re.sub(r"\b\d{5,}\b", " ", value)
    value = re.sub(r"[\w.+-]+@[\w.-]+", " ", value)
    value = re.sub(r"(?<!\d)[6-9]\d{9}(?!\d)", " ", value)
    words = re.findall(r"[A-Za-z][A-Za-z&'.]{1,}", value)
    words = [w for w in words if w.upper() not in _SKIP_WORDS and len(w) > 1]
    return " ".join(words[:4]).strip(" .'-").upper()


def parse_narration(raw):
    """Return (channel, counterparty, 'merchant'|'person'|'unknown')."""
    text = re.sub(r"\s+", " ", str(raw)).strip()
    upper = text.upper()
    # Many Indian bank statements prefix UPI with WDL TFR / WDL-TRF.
    if re.search(r"\bUPI\b", upper):
        channel = "UPI"
    elif re.search(r"\bIMPS\b", upper): channel = "IMPS"
    elif re.search(r"\bNEFT\b", upper): channel = "NEFT"
    elif re.search(r"\bRTGS\b", upper): channel = "RTGS"
    elif re.search(r"\bPOS\b", upper): channel = "POS"
    elif re.search(r"\bECOM\b", upper): channel = "ECOM"
    elif re.search(r"\bATM\b", upper): channel = "ATM"
    elif re.search(r"\bWDL\s*TFR\b|\bWDL\s*TRF\b", upper): channel = "TRANSFER"
    else: channel = "OTHER"

    for pattern, brand in ALIASES.items():
        if re.search(r"(?<![A-Za-z])(?:" + pattern + r")(?![A-Za-z])", text, re.I):
            return channel, brand, "merchant"

    # Use slash-delimited narration chunks; bank codes and VPA handles are poor names.
    chunks = [c.strip() for c in re.split(r"[/\\*|:;]+", text) if c.strip()]
    candidates = []
    for chunk in chunks:
        cleaned = _clean_segment(chunk)
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    # Prefer a meaningful name near the tail of common UPI narrations, but avoid handles/codes.
    name = next((c for c in candidates if c not in {"UNKNOWN", "WDL", "TFR"}), "UNKNOWN")
    if name == "UNKNOWN":
        return channel, name, "unknown"
    if channel in ("POS", "ECOM"):
        return channel, name, "merchant"
    if _BUSINESS.search(name):
        return channel, name, "merchant"
    # A personal name in UPI/IMPS narration is not a merchant. Do not guess category.
    if channel in ("UPI", "IMPS", "TRANSFER"):
        return channel, name, "person"
    return channel, name, "unknown"


def apply_splits(tx, income):
    tx, income = tx.copy(), income.copy()
    tx["paid_amount"] = tx["amount"]
    for i, r in tx[tx["paid_for_friends"]].iterrows():
        repaid = r["repaid"] if pd.notna(r["repaid"]) and r["repaid"] > 0 else r["amount"]
        repaid = min(repaid, r["amount"])
        tx.loc[i, "amount"] = r["amount"] - repaid
        days = (income["date"] - r["date"]).dt.days
        match = income[days.between(0, 30) & ((income["amount"] - repaid).abs() < 1)]
        if len(match): income = income.drop(match.index[0])
    return tx[tx["amount"] > 0].reset_index(drop=True), income.reset_index(drop=True)


def split_hints(tx, income):
    people = income[income["party"] == "person"]
    def hint(r):
        if r["category"] not in ["Food & Dining", "Travel", "Entertainment"]: return ""
        near = people[(people["date"] - r["date"]).dt.days.between(0, 3)]
        return "Likely split" if near["amount"].between(.15*r["amount"], .8*r["amount"]).any() else ""
    return tx.apply(hint, axis=1)


def payday_uplift(tx, income):
    none = (pd.Series(False, index=tx.index), "Payday: not enough income history (needs 2+ paydays).")
    if income.empty: return none
    paydays = income.loc[income.groupby(income["date"].dt.to_period("M"))["amount"].idxmax(), "date"]
    end = tx["date"].max()
    paydays = [p.normalize() for p in paydays if p <= end - pd.Timedelta(days=PAYDAY_DAYS-1)]
    if len(paydays) < 2: return none
    days = pd.date_range(min(tx["date"].min(), paydays[0]).normalize(), end.normalize())
    daily = tx[tx["category"].isin(DISCRETIONARY)].groupby(tx["date"].dt.normalize())["amount"].sum().reindex(days, fill_value=0)
    windows = [pd.date_range(p, periods=PAYDAY_DAYS) for p in paydays]
    inside = days.isin(windows[0].append(windows[1:]))
    usual = daily[~inside].mean()
    if not usual or pd.isna(usual): return none
    uplift = daily[inside].mean()/usual
    repeats = sum(daily.reindex(w).mean() > usual for w in windows)
    real = uplift >= MIN_UPLIFT and repeats > len(windows)/2
    note = (f"Payday: your discretionary spend is {uplift:.2f}x usual in the {PAYDAY_DAYS} days from payday ({repeats}/{len(windows)} cycles). " + ("Scores reduced there." if real else "No reduction."))
    return (tx["date"].dt.normalize().isin(days[inside]) if real else none[0]), note


def festival_for(date):
    for name, md in FESTIVALS.get(date.year, {}).items():
        gap = (pd.Timestamp(f"{date.year}-{md}") - date.normalize()).days
        if -1 <= gap <= (10 if name == "Diwali" else 3): return name
    return ""


def adjust_scores(tx, income):
    in_payday, note = payday_uplift(tx, income)
    tx["base_score"], tx["adjustment"] = tx["risk_score"], ""
    protected = tx["why_flagged"].str.contains("Possible duplicate|on one day")
    for i in tx.index[tx["category"].isin(DISCRETIONARY) & ~protected & (tx["risk_score"] > 0)]:
        options = []
        fest = festival_for(tx.at[i, "date"])
        if fest: options.append((FESTIVAL_FACTOR, fest))
        if in_payday[i]: options.append((PAYDAY_FACTOR, "post-payday"))
        if options:
            factor, why = min(options)
            tx.at[i, "risk_score"] = round(tx.at[i, "base_score"]*factor, 1)
            tx.at[i, "adjustment"] = f"{why}: ×{factor}"
    missing = sorted(set(tx["date"].dt.year)-set(FESTIVALS))
    if missing: note += f" No festival calendar for {', '.join(map(str, missing))}, so none applied."
    return note
