"""
CashTrail detection engine.

Pipeline: load file -> find header -> map columns -> clean/mask -> categorise
          -> IQR + Isolation Forest + rule checks -> weighted risk score (0-100).

All maths is plain pandas/numpy/scikit-learn. No LLM is involved here.
"""
import io
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import cashtrail_india as india

SUPPORTED_TYPES = ["csv", "tsv", "txt", "xlsx", "xls", "json", "pdf"]

# Risk score weights (sum to 1). If Isolation Forest can't run (too little data),
# its weight is redistributed to the other two.
WEIGHTS = {"iqr": 0.30, "iso": 0.35, "rules": 0.35}
HIGH_CUTOFF = 50
MEDIUM_CUTOFF = 25
MIN_ROWS_FOR_ISOLATION_FOREST = 30
MIN_GROUP_SIZE_FOR_IQR = 8

# ----------------------------------------------------------------------------
# Categorisation (simple keyword rules; an LLM fallback can be added later)
# ----------------------------------------------------------------------------
CATEGORY_KEYWORDS = {
    "Food & Dining": ["swiggy", "zomato", "restaurant", "cafe", "dominos", "pizza", "mcdonalds",
                      "kfc", "starbucks", "bakery", "eatery", "food", "biryani", "dhaba"],
    "Groceries": ["bigbasket", "blinkit", "zepto", "dmart", "grocery", "supermarket",
                  "instamart", "vegetables", "kirana"],
    "Transport": ["uber", "ola", "rapido", "metro", "irctc", "fuel", "petrol", "hpcl", "bpcl",
                  "iocl", "fastag", "redbus", "diesel"],
    "Shopping": ["amazon", "flipkart", "myntra", "ajio", "meesho", "nykaa", "decathlon",
                 "croma", "shopping", "mall"],
    "Bills & Utilities": ["electricity", "bescom", "airtel", "jio", "vodafone", "broadband",
                          "recharge", "bill", "fibernet", "water", "gas"],
    "Subscriptions": ["netflix", "spotify", "prime", "hotstar", "youtube", "gym", "cult",
                      "subscription"],
    "Health": ["pharmacy", "apollo", "medplus", "hospital", "clinic", "diagnostic", "pharmeasy",
               "doctor", "medical"],
    "Education": ["school", "college", "course", "udemy", "coursera", "tuition"],
    "Loans & EMI": ["emi", "loan", "bajaj", "repayment", "cred", "interest"],
    "Rent": ["rent", "landlord"],
    "Travel": ["makemytrip", "goibibo", "indigo", "airlines", "booking", "oyo", "airbnb",
               "cleartrip", "flight"],
    "Entertainment": ["bookmyshow", "pvr", "inox", "movie", "steam"],
    "Cash Withdrawal": ["atm", "cash"],
}
_CATEGORY_REGEX = {
    cat: re.compile(r"\b(" + "|".join(re.escape(k) for k in kws) + r")\b", re.I)
    for cat, kws in CATEGORY_KEYWORDS.items()
}
_MERCHANT_STOP = {
    "UPI", "NEFT", "IMPS", "RTGS", "POS", "ATM", "PAYMENT", "PAYMNT", "TXN", "TO", "FROM",
    "THE", "VIA", "REF", "ACCT", "PHONE", "ECOM", "PUR", "DEBIT", "CARD", "TRANSFER", "BY",
}


def mask_text(text) -> str:
    """Strip UPI IDs, emails, phone numbers and account numbers."""
    t = str(text)
    t = re.sub(r"[\w.+]+@[\w]+\.[\w.]+", "[EMAIL]", t)   # emails (have a dot after @)
    t = re.sub(r"[\w.]+@[A-Za-z]+", "[UPI]", t)           # UPI IDs like name@okaxis
    t = re.sub(r"\b[6-9]\d{9}\b", "[PHONE]", t)
    t = re.sub(r"\b\d{9,18}\b", "[ACCT]", t)
    return t


def extract_merchant(masked: str) -> str:
    tokens = re.split(r"[^A-Za-z0-9&]+", masked)
    keep = [t.upper() for t in tokens if t.isalpha() and len(t) >= 3 and t.upper() not in _MERCHANT_STOP]
    return " ".join(keep[:2]) if keep else "UNKNOWN"


def categorise(merchant: str, description: str) -> str:
    text = f"{merchant} {description}"
    for cat, rx in _CATEGORY_REGEX.items():
        if rx.search(text):
            return cat
    return "Other"


# ----------------------------------------------------------------------------
# File loading (CSV / TSV / XLSX / XLS / JSON / PDF)
# ----------------------------------------------------------------------------
def _dedupe_columns(cols):
    seen, out = {}, []
    for c in cols:
        c = str(c).strip() if pd.notna(c) and str(c).strip() else "col"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        out.append(c)
    return out


def _promote_header(raw: pd.DataFrame) -> pd.DataFrame:
    """Bank exports often have junk rows above the header. Find the real header row."""
    raw = raw.dropna(how="all").reset_index(drop=True)
    if raw.empty:
        return raw
    chosen = 0
    for i in range(min(30, len(raw))):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist() if pd.notna(c)]
        has_date = any("date" in c for c in cells)
        has_money = any(re.search(r"amount|debit|withdraw|credit|deposit|\bdr\b|\bcr\b", c) for c in cells)
        if has_date and has_money and len(cells) >= 3:
            chosen = i
            break
    body = raw.iloc[chosen + 1:].copy()
    body.columns = _dedupe_columns(raw.iloc[chosen].tolist())
    return body.reset_index(drop=True)


def _read_text_table(data: bytes, sep=None) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), sep=sep, engine="python", header=None,
                               dtype=str, encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the file as text.")



def _ocr_pdf_to_table(data: bytes) -> pd.DataFrame:
    """
    Best-effort OCR fallback for scanned bank statements.

    OCR is inherently less reliable than a digital PDF table. This parser expects
    transaction rows to begin with a date and have debit/credit amounts near the
    end of the line. Review the imported rows before using the results.
    """
    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise ValueError(
            "Scanned-PDF OCR needs PyMuPDF, pytesseract and Pillow. "
            "Run: python -m pip install pymupdf pytesseract pillow"
        ) from e

    date_rx = re.compile(
        r"^(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
    )
    amount_rx = re.compile(r"(?<![A-Za-z])\(?-?\d[\d,]*\.\d{2}\)?")
    records = []

    try:
        doc = fitz.open(stream=data, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_text = pytesseract.image_to_string(image, config="--psm 6")
            for raw_line in page_text.splitlines():
                line = re.sub(r"\s+", " ", raw_line).strip()
                date_match = date_rx.match(line)
                if not date_match:
                    continue

                date_text = date_match.group(1)
                remainder = line[date_match.end():].strip(" -|")
                amounts = list(amount_rx.finditer(remainder))
                if not amounts:
                    continue

                # Remove amount tokens from narration, retaining the transaction text.
                description = remainder[:amounts[0].start()].strip(" -|")
                values = []
                for match in amounts:
                    token = match.group(0).replace(",", "")
                    negative = token.startswith("-") or (token.startswith("(") and token.endswith(")"))
                    token = token.strip("()")
                    try:
                        value = abs(float(token))
                        values.append(-value if negative else value)
                    except ValueError:
                        pass

                if not values:
                    continue

                upper = line.upper()
                debit = 0.0
                credit = 0.0
                # Common bank statement layout: withdrawal, deposit, balance.
                if len(values) >= 3:
                    debit_value, credit_value = values[-3], values[-2]
                    debit = abs(debit_value) if debit_value else 0.0
                    credit = abs(credit_value) if credit_value else 0.0
                elif len(values) == 2:
                    txn_value = abs(values[0])
                    if values[0] < 0 or re.search(r"\b(DR|DEBIT|WITHDRAWAL)\b", upper):
                        debit = txn_value
                    elif re.search(r"\b(CR|CREDIT|DEPOSIT)\b", upper):
                        credit = txn_value
                    else:
                        # Without a debit/credit marker, don't guess whether this is income.
                        continue
                else:
                    txn_value = abs(values[0])
                    if values[0] < 0 or re.search(r"\b(DR|DEBIT|WITHDRAWAL)\b", upper):
                        debit = txn_value
                    elif re.search(r"\b(CR|CREDIT|DEPOSIT)\b", upper):
                        credit = txn_value
                    else:
                        continue

                records.append({
                    "Date": date_text,
                    "Description": description or "OCR transaction",
                    "Debit": debit if debit > 0 else None,
                    "Credit": credit if credit > 0 else None,
                })
        doc.close()
    except Exception as e:
        raise ValueError(
            "Could not OCR this PDF. Check that Tesseract OCR is installed and "
            "the PDF is readable."
        ) from e

    if not records:
        raise ValueError(
            "OCR ran, but no transaction rows could be confidently recognised. "
            "Try a clearer PDF or export the statement as CSV/Excel."
        )
    return pd.DataFrame(records)


def load_tables(filename: str, data: bytes):
    """Return a list of (label, DataFrame) found in the uploaded file."""
    ext = filename.rsplit(".", 1)[-1].lower()
    tables = []
    if ext not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type .{ext}. Use CSV, TSV, TXT, Excel or JSON.")
    if not data.strip():
        raise ValueError("This file is empty.")

    if ext in ("csv", "txt"):
        tables.append(("Table 1", _promote_header(_read_text_table(data))))
    elif ext == "tsv":
        tables.append(("Table 1", _promote_header(_read_text_table(data, sep="\t"))))
    elif ext in ("xlsx", "xls"):
        try:
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=str)
        except Exception as x:
            raise ValueError("This Excel file is damaged, or isn't really an Excel file.") from x
        for name, raw in sheets.items():
            tables.append((f"Sheet: {name}", _promote_header(raw)))
    elif ext == "json":
        try:
            obj = json.loads(data.decode("utf-8-sig"))
        except ValueError as x:
            raise ValueError("This isn't valid JSON.") from x
        records = obj
        if isinstance(obj, dict):
            lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            records = lists[0] if lists else [obj]
        tables.append(("JSON records", pd.json_normalize(records).astype(str)))
    elif ext == "pdf":
        # Prefer embedded digital tables; use OCR only when no table is extractable.
        try:
            import pdfplumber
        except ImportError as e:
            raise ValueError("PDF support needs `pip install pdfplumber`.") from e
        rows = []
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages:
                    for table in page.extract_tables():
                        rows.extend(table)
        except Exception:
            rows = []

        if rows:
            df = _promote_header(pd.DataFrame(rows))
            first_col = df.columns[0]
            df = df[df[first_col].astype(str).str.strip().str.lower() != str(first_col).strip().lower()]
            tables.append(("PDF tables", df.reset_index(drop=True)))
        else:
            tables.append(("PDF OCR (review rows)", _ocr_pdf_to_table(data)))
    else:
        raise ValueError(f"Unsupported file type: .{ext}")

    tables = [(n, d) for n, d in tables if not d.empty]
    if not tables:
        raise ValueError("No usable table found in the file.")
    return tables


# ----------------------------------------------------------------------------
# Column mapping + cleaning
# ----------------------------------------------------------------------------
_COLUMN_PATTERNS = {
    "type": [r"dr\s*/\s*cr", r"cr\s*/\s*dr", r"^type$", r"txn type", r"transaction type"],
    "date": [r"transaction date", r"txn date", r"^date$", r"value date", r"date"],
    "desc": [r"narration", r"description", r"particulars", r"remarks", r"details", r"merchant",
             r"payee", r"beneficiary"],
    "debit": [r"withdraw", r"debit", r"^dr\b", r"paid out", r"money out"],
    "credit": [r"deposit", r"credit", r"^cr\b", r"paid in", r"money in"],
    "amount": [r"^amount", r"amount"],
}


def detect_columns(df: pd.DataFrame) -> dict:
    used, mapping = set(), {}
    for field in ["type", "date", "desc", "debit", "credit", "amount"]:
        mapping[field] = None
        for pattern in _COLUMN_PATTERNS[field]:
            hit = next((c for c in df.columns if c not in used and re.search(pattern, str(c).lower())), None)
            if hit:
                mapping[field] = hit
                used.add(hit)
                break
    return mapping


def _to_number(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.replace(r"(?i)rs\.?|inr|₹|,|\s", "", regex=True)
    s = s.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    s = s.str.replace(r"(?i)(dr|cr)\.?$", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _to_date(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.8
    try:
        return pd.to_datetime(s, dayfirst=not iso, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return pd.to_datetime(s, dayfirst=not iso, errors="coerce")


def build_transactions(df: pd.DataFrame, mapping: dict):
    """Return (expense transactions, notes). Only money going out is analysed."""
    notes = []
    if not mapping.get("date"):
        raise ValueError("Couldn't find a date column. Pick one under 'Column mapping'.")
    if not (mapping.get("debit") or mapping.get("amount")):
        raise ValueError("Couldn't find an amount or debit column. Pick one under 'Column mapping'.")

    dates = _to_date(df[mapping["date"]])

    if mapping.get("debit"):
        out = _to_number(df[mapping["debit"]]).abs()
    else:
        amt = _to_number(df[mapping["amount"]])
        if mapping.get("type"):
            is_debit = df[mapping["type"]].astype(str).str.contains(r"dr|debit|withdraw", case=False, regex=True)
            out = amt.abs().where(is_debit)
        elif (amt < 0).any():
            out = (-amt).where(amt < 0)
        else:
            out = amt
            notes.append("No debit/credit indicator found, so every row was treated as an expense.")

    desc_raw = df[mapping["desc"]].astype(str) if mapping.get("desc") else pd.Series("", index=df.index)
    masked = desc_raw.map(mask_text)
    parsed = [india.parse_narration(d) for d in desc_raw]
    merchant = pd.Series([mask_text(p[1]) for p in parsed], index=df.index)

    tx = pd.DataFrame({
        "date": dates,
        "description": masked,
        "merchant": merchant,
        "amount": out,
        "raw": masked,
        "channel": [p[0] for p in parsed],
        "party": [p[2] for p in parsed],
    })
    tx["category"] = [categorise(m, d) for m, d in zip(tx["merchant"], tx["description"])]

    tx.loc[(tx["party"] == "person") & (tx["category"] == "Other"), "category"] = "Transfers to people"
    if dates.notna().sum() == 0:
        raise ValueError(f"Column '{mapping['date']}' has no readable dates. Change it under 'Column mapping'.")
    if _to_number(df[mapping.get("debit") or mapping["amount"]]).notna().sum() == 0:
        raise ValueError("The chosen amount column has no numbers. Change it under 'Column mapping'.")
    before = len(tx)
    tx = tx[tx["date"].notna() & tx["amount"].notna() & (tx["amount"] > 0)]
    dropped = before - len(tx)
    if dropped:
        notes.append(f"{dropped} rows were skipped (income, or missing date/amount).")
    tx = tx.sort_values("date").reset_index(drop=True)
    if tx.empty:
        raise ValueError("No expense rows found. Check the date and debit columns under 'Column mapping'.")
    return tx, notes


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
def _iqr_detector(tx: pd.DataFrame):
    """IQR outlier check against the transaction's own merchant (or category, or all spend)."""
    merchant_n = tx.groupby("merchant")["amount"].transform("size")
    category_n = tx.groupby("category")["amount"].transform("size")
    group = np.where(
        (merchant_n >= MIN_GROUP_SIZE_FOR_IQR) & (tx["merchant"] != "UNKNOWN"), "merchant:" + tx["merchant"],
        np.where(category_n >= MIN_GROUP_SIZE_FOR_IQR, "category:" + tx["category"], "all spending"),
    )
    score = pd.Series(0.0, index=tx.index)
    reason = pd.Series("", index=tx.index, dtype=object)
    for g, idx in tx.groupby(group).groups.items():
        a = tx.loc[idx, "amount"]
        q1, q3 = a.quantile(0.25), a.quantile(0.75)
        iqr = max(q3 - q1, 0.1 * a.median(), 1.0)
        upper = q3 + 1.5 * iqr
        over = a > upper
        s = 0.4 + 0.6 * ((a - upper) / (3 * iqr)).clip(0, 1)
        score.loc[idx] = np.where(over, s, 0.0)
        label = g.split(":", 1)[-1].title() if ":" in g else g
        for i in a[over].index:
            reason.loc[i] = f"Amount is above the usual range for {label} (fence ≈ ₹{upper:,.0f})"
    return score, reason


def _isolation_forest_detector(tx: pd.DataFrame):
    if len(tx) < MIN_ROWS_FOR_ISOLATION_FOREST:
        return pd.Series(0.0, index=tx.index), pd.Series("", index=tx.index, dtype=object), False

    cat_median = tx.groupby("category")["amount"].transform("median").replace(0, 1)
    features = pd.DataFrame({
        "log_amount": np.log1p(tx["amount"]),
        "day_of_week": tx["date"].dt.dayofweek,
        "day_of_month": tx["date"].dt.day,
        "merchant_freq": np.log1p(tx.groupby("merchant")["amount"].transform("size")),
        "amount_vs_category": np.log1p(tx["amount"] / cat_median),
    })
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
    model.fit(features)
    raw = pd.Series(-model.decision_function(features), index=tx.index)  # >0 means outlier
    score = np.where(raw > 0, 0.3 + 0.7 * (raw / 0.15).clip(0, 1), 0.0)
    reason = pd.Series(np.where(raw > 0, "Unusual mix of amount, timing and merchant history (Isolation Forest)", ""),
                       index=tx.index, dtype=object)
    return pd.Series(score, index=tx.index), reason, True


def _rule_detector(tx: pd.DataFrame):
    """Transparent business rules. Each rule has a fixed strength between 0 and 1."""
    hits = {i: [] for i in tx.index}  # index -> [(strength, message)]

    def add(idx, strength, msg):
        for i in idx:
            hits[i].append((strength, msg))

    # 1. Possible duplicate: same merchant + same amount within 3 days
    for _, g in tx.assign(_amt=tx["amount"].round(2)).groupby(["merchant", "_amt"]):
        if len(g) > 1:
            g = g.sort_values("date")
            gap = g["date"].diff().dt.days
            add(g.index[gap <= 3], 1.0, "Possible duplicate: same merchant and amount within 3 days")

    # 2. Burst: 3+ payments to the same merchant on one day
    named = tx[tx["merchant"] != "UNKNOWN"]
    for _, g in named.groupby(["merchant", named["date"].dt.date]):
        if len(g) >= 3:
            add(g.index, 0.7, f"{len(g)} payments to the same merchant on one day")

    # 3. First-time merchant with a large amount
    p90 = tx["amount"].quantile(0.90)
    merchant_n = tx.groupby("merchant")["amount"].transform("size")
    add(tx.index[(merchant_n == 1) & (tx["amount"] > p90) & (tx["merchant"] != "UNKNOWN")], 0.6,
        "Large payment to a merchant seen only once")

    # 4. Very high value overall
    p98 = tx["amount"].quantile(0.98)
    add(tx.index[tx["amount"] > p98], 0.5, "Among the top 2% of all payments by value")

    # 5. Large round-number payment well above the category norm
    cat_median = tx.groupby("category")["amount"].transform("median")
    round_big = (tx["amount"] >= 5000) & (tx["amount"] % 1000 == 0) & (tx["amount"] > 2 * cat_median)
    add(tx.index[round_big], 0.4, "Large round-number payment, well above this category's norm")

    # 6. Category spike: month total > 1.5x the average of earlier months
    month = tx["date"].dt.to_period("M")
    monthly = tx.groupby(["category", month])["amount"].sum()
    for cat in tx["category"].unique():
        series = monthly.xs(cat, level=0).sort_index()
        for k in range(2, len(series)):
            prev_avg = series.iloc[:k].mean()
            if series.iloc[k] > 1.5 * prev_avg and (series.iloc[k] - prev_avg) > 1000:
                rows = tx.index[(tx["category"] == cat) & (month == series.index[k]) & (tx["amount"] >= cat_median)]
                add(rows, 0.4, f"{cat} spending jumped vs earlier months ({series.index[k]})")

    score = pd.Series(0.0, index=tx.index)
    reason = pd.Series("", index=tx.index, dtype=object)
    for i, h in hits.items():
        if h:
            strengths = sorted((s for s, _ in h), reverse=True)
            score.loc[i] = min(1.0, strengths[0] + 0.15 * (len(strengths) - 1))
            reason.loc[i] = "; ".join(dict.fromkeys(m for _, m in sorted(h, reverse=True)))
    return score, reason


def _recurring_label(tx: pd.DataFrame) -> pd.Series:
    """Informational tag (not part of the risk score): steady payments across 3+ months."""
    label = pd.Series("", index=tx.index, dtype=object)
    month = tx["date"].dt.to_period("M")
    for m, g in tx[tx["merchant"] != "UNKNOWN"].groupby("merchant"):
        if len(g) >= 3 and month[g.index].nunique() >= 3:
            cv = g["amount"].std(ddof=0) / g["amount"].mean()
            if cv < 0.10:
                label.loc[g.index] = "Recurring payment"
    return label


def run_detection(tx: pd.DataFrame, income=None):
    """Return (scored transactions, info dict)."""
    tx = tx.copy()
    iqr_s, iqr_r = _iqr_detector(tx)
    pattern = _recurring_label(tx)
    s, r, iso_ran = _isolation_forest_detector(tx[pattern == ""])
    iso_s = s.reindex(tx.index, fill_value=0.0)
    iso_r = r.reindex(tx.index, fill_value="")
    rule_s, rule_r = _rule_detector(tx)

    w = dict(WEIGHTS)
    if not iso_ran:
        spare = w.pop("iso")
        total = w["iqr"] + w["rules"]
        w = {"iqr": w["iqr"] + spare * w["iqr"] / total, "rules": w["rules"] + spare * w["rules"] / total, "iso": 0.0}

    tx["iqr_score"] = (iqr_s * 100).round(1)
    tx["iso_score"] = (iso_s * 100).round(1)
    tx["rule_score"] = (rule_s * 100).round(1)
    tx["risk_score"] = (100 * (w["iqr"] * iqr_s + w["iso"] * iso_s + w["rules"] * rule_s)).round(1)
    tx["why_flagged"] = pd.concat([iqr_r, iso_r, rule_r], axis=1).apply(
        lambda r: "; ".join(x for x in r if x), axis=1)
    info_note = india.adjust_scores(tx, income if income is not None else pd.DataFrame())
    tx["risk_level"] = np.select(
        [tx["risk_score"] >= HIGH_CUTOFF, tx["risk_score"] >= MEDIUM_CUTOFF], ["High", "Medium"], default="Low"
    )
    tx["pattern"] = pattern
    info = {"weights": w, "isolation_forest_ran": iso_ran, "context": info_note}
    return tx, info


def merchant_summary(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby("merchant")
    out = pd.DataFrame({
        "category": g["category"].agg(lambda s: s.mode().iat[0]),
        "transactions": g.size(),
        "total_spend": g["amount"].sum().round(0),
        "avg_amount": g["amount"].mean().round(0),
        "flagged": g["risk_level"].agg(lambda s: int((s != "Low").sum())),
        "max_risk": g["risk_score"].max(),
        "avg_risk": g["risk_score"].mean().round(1),
    })
    out["merchant_risk"] = (0.6 * out["max_risk"] + 0.4 * out["avg_risk"]).round(1)
    out["share_of_spend_%"] = (100 * out["total_spend"] / out["total_spend"].sum()).round(1)
    return out.sort_values("merchant_risk", ascending=False).reset_index()


# ----------------------------------------------------------------------------
# Income (money in) - used only for the dashboard, never for risk scoring
# ----------------------------------------------------------------------------
def extract_income(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Return rows of money coming in (date, amount). Empty if it can't be determined."""
    empty = pd.DataFrame({"date": pd.to_datetime([]), "amount": [], "party": []})
    if not mapping.get("date"):
        return empty
    dates = _to_date(df[mapping["date"]])
    if mapping.get("credit"):
        inc = _to_number(df[mapping["credit"]]).abs()
    elif mapping.get("amount"):
        amt = _to_number(df[mapping["amount"]])
        if mapping.get("type"):
            is_credit = df[mapping["type"]].astype(str).str.contains(r"cr|credit|deposit", case=False, regex=True)
            inc = amt.abs().where(is_credit)
        elif (amt < 0).any():
            inc = amt.where(amt > 0)
        else:
            return empty
    else:
        return empty
    desc = df[mapping["desc"]].astype(str) if mapping.get("desc") else pd.Series("", index=df.index)
    out = pd.DataFrame({"date": dates, "amount": inc, "party": [india.parse_narration(d)[2] for d in desc],
                        "refund": desc.str.contains(india.REFUND)})
    out = out[out["date"].notna() & (out["amount"] > 0)]
    refunds = out.loc[out["refund"], "amount"].sum()
    out = out[~out["refund"]].reset_index(drop=True)
    out.attrs["refunds"] = float(refunds)
    return out


# ----------------------------------------------------------------------------
# Dashboard aggregates
# ----------------------------------------------------------------------------
def _month_label(s: pd.Series) -> pd.Series:
    return s.dt.to_period("M").astype(str)


def monthly_summary(scored: pd.DataFrame, income: pd.DataFrame) -> pd.DataFrame:
    spend = scored.groupby(_month_label(scored["date"]))["amount"].sum().rename("spend")
    out = spend.to_frame()
    if not income.empty:
        out["income"] = income.groupby(_month_label(income["date"]))["amount"].sum()
        out["income"] = out["income"].fillna(0.0)
        out["saved"] = out["income"] - out["spend"]
    out["flagged_spend"] = (
        scored[scored["risk_level"] != "Low"].groupby(_month_label(scored.loc[scored["risk_level"] != "Low", "date"]))
        ["amount"].sum()
    )
    out["flagged_spend"] = out["flagged_spend"].fillna(0.0)
    return out.sort_index().reset_index(names="month")


def category_summary(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby("category")["amount"]
    out = pd.DataFrame({"total_spend": g.sum().round(0), "transactions": g.size(), "avg_amount": g.mean().round(0)})
    out["share_%"] = (100 * out["total_spend"] / out["total_spend"].sum()).round(1)
    return out.sort_values("total_spend", ascending=False).reset_index()


def weekday_summary(scored: pd.DataFrame) -> pd.DataFrame:
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    g = scored.groupby(scored["date"].dt.dayofweek)["amount"].agg(["sum", "size"])
    g = g.reindex(range(7), fill_value=0)
    return pd.DataFrame({"day": days, "total_spend": g["sum"].values, "transactions": g["size"].values})


def category_mom(scored: pd.DataFrame, end=None):
    """Latest month vs the month before, by category. Returns (table, latest, previous) or (None, None, None)."""
    months = sorted(_month_label(scored["date"]).unique())
    if len(months) < 2:
        return None, None, None
    cur, prev = months[-1], months[-2]
    end = end or scored["date"].max()
    labels = (cur, prev)
    if end.day < end.days_in_month:  # partial month: compare the same days of both
        scored = scored[scored["date"].dt.day <= end.day]
        labels = (f"{cur} (days 1-{end.day})", f"{prev} (days 1-{end.day})")
    piv = scored.assign(month=_month_label(scored["date"])).pivot_table(
        index="category", columns="month", values="amount", aggfunc="sum", fill_value=0.0)
    tbl = pd.DataFrame({"previous": piv.get(prev, 0.0), "latest": piv.get(cur, 0.0)})
    tbl["change"] = tbl["latest"] - tbl["previous"]
    tbl["change_%"] = np.where(tbl["previous"] > 0, 100 * tbl["change"] / tbl["previous"].replace(0, np.nan), np.nan)
    tbl = tbl.round(1).sort_values("change", key=lambda s: s.abs(), ascending=False).reset_index()
    return tbl, *labels


def recurring_table(scored: pd.DataFrame) -> pd.DataFrame:
    rec = scored[scored["pattern"] == "Recurring payment"]
    if rec.empty:
        return pd.DataFrame(columns=["merchant", "category", "typical_amount", "months_seen", "yearly_cost"])
    g = rec.groupby("merchant")
    out = pd.DataFrame({
        "category": g["category"].first(),
        "typical_amount": g["amount"].median().round(0),
        "months_seen": g["date"].agg(lambda s: s.dt.to_period("M").nunique()),
    })
    out["yearly_cost"] = (out["typical_amount"] * 12).round(0)
    return out.sort_values("typical_amount", ascending=False).reset_index()


def build_insights(scored, monthly, cats, income, end=None) -> list:
    total = scored["amount"].sum()
    notes = []
    top = cats.iloc[0]
    notes.append(f"**{top['category']}** is your biggest category: ₹{top['total_spend']:,.0f} "
                 f"({top['share_%']:.0f}% of all spending).")
    if len(monthly) >= 2:
        cur, prev = monthly.iloc[-1], monthly.iloc[-2]
        end = end or scored["date"].max()
        if prev["spend"] > 0 and end.day == end.days_in_month:
            ch = 100 * (cur["spend"] - prev["spend"]) / prev["spend"]
            word = "up" if ch >= 0 else "down"
            notes.append(f"Spending in **{cur['month']}** is {word} {abs(ch):.0f}% vs {prev['month']} "
                         f"(₹{cur['spend']:,.0f} vs ₹{prev['spend']:,.0f}).")
        tbl, c, p = category_mom(scored, end)
        if tbl is not None and (tbl["change"] > 0).any():
            r = tbl[tbl["change"] > 0].iloc[0]
            notes.append(f"Biggest increase in {c}: **{r['category']}** (+₹{r['change']:,.0f} vs {p}).")
    flagged = scored[scored["risk_level"] != "Low"]
    if len(flagged):
        notes.append(f"**{len(flagged)}** transactions worth ₹{flagged['amount'].sum():,.0f} "
                     f"({100 * flagged['amount'].sum() / total:.0f}% of spend) are flagged for review.")
    rec = recurring_table(scored)
    if len(rec):
        notes.append(f"Recurring payments add up to about **₹{rec['typical_amount'].sum():,.0f} a month** "
                     f"across {len(rec)} merchants.")
    if "income" in monthly.columns and monthly["income"].sum() > 0:
        inc, spent = monthly["income"].sum(), monthly["spend"].sum()
        notes.append(f"Money in was ₹{inc:,.0f} against ₹{spent:,.0f} spent: an overall savings rate of "
                     f"**{100 * (inc - spent) / inc:.0f}%**.")
    return notes


def build_report_xlsx(scored, merchants, monthly, cats, recurring, insights, info) -> bytes:
    """Excel report with a summary sheet and the supporting tables."""
    def tidy(df):
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.strftime("%Y-%m-%d")
        return df

    flagged = scored[scored["risk_level"] != "Low"].sort_values("risk_score", ascending=False)
    w = info["weights"]
    summary_rows = [
        ("CashTrail – Spending & Risk Report", ""),
        ("Generated", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")),
        ("Period", f"{scored['date'].min():%d %b %Y} to {scored['date'].max():%d %b %Y}"),
        ("Transactions analysed", len(scored)),
        ("Total spend (₹)", round(scored["amount"].sum(), 2)),
        ("High-risk transactions", int((scored["risk_level"] == "High").sum())),
        ("Medium-risk transactions", int((scored["risk_level"] == "Medium").sum())),
        ("", ""),
        ("Key insights", ""),
    ] + [("•", t.replace("**", "")) for t in insights] + [
        ("", ""),
        ("Method", f"Risk = 100 x ({w['iqr']:.2f} IQR + {w['iso']:.2f} Isolation Forest + {w['rules']:.2f} Rules). "
                   f"High >= {HIGH_CUTOFF}, Medium >= {MEDIUM_CUTOFF}."),
        ("Note", "A high score means 'worth reviewing', not 'wrong'. Account numbers, UPI IDs and phone numbers are masked."),
    ]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(summary_rows, columns=["Item", "Detail"]).to_excel(xw, sheet_name="Summary", index=False)
        tidy(flagged).to_excel(xw, sheet_name="Flagged transactions", index=False)
        tidy(scored).to_excel(xw, sheet_name="All transactions", index=False)
        merchants.to_excel(xw, sheet_name="Merchant risk", index=False)
        cats.to_excel(xw, sheet_name="Categories", index=False)
        monthly.to_excel(xw, sheet_name="Monthly", index=False)
        recurring.to_excel(xw, sheet_name="Recurring payments", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 70)
    return buf.getvalue()
