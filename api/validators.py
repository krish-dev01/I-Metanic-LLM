"""Deterministic billing / inventory / lending checks. Pure Python, no data leaves, no model.
Each check returns a list of issues: {code, severity, message, field?, expected?, found?}.
Money is handled with Decimal. Assumptions are in the docstrings; tax_rate defaults to 0.05 (5% VAT)."""
from decimal import Decimal as D, ROUND_HALF_UP
from datetime import date

def _d(x, default="0"):
    try: return D(str(x if x not in (None, "") else default))
    except Exception: return None
def _q(x): return x.quantize(D("0.01"), ROUND_HALF_UP)
def issue(code, severity, message, **kw): return {"code": code, "severity": severity, "message": message, **kw}

def check_invoice(inv, tax_rate=None, known_invoice_nos=(), price_history=None, tol="0.01"):
    """inv: {invoice_no, date, supplier, items:[{name, qty, rate, uom, amount?, discount?}], sub_total?, tax?, total?, discount?}"""
    out, tol = [], D(tol)
    items = inv.get("items") or []
    if not inv.get("invoice_no"): out.append(issue("MISSING_INVOICE_NO", "warn", "Invoice number is missing."))
    elif inv["invoice_no"] in set(known_invoice_nos): out.append(issue("DUPLICATE_INVOICE", "error", "This invoice number is already entered.", found=inv["invoice_no"]))
    if not inv.get("supplier"): out.append(issue("MISSING_SUPPLIER", "warn", "Supplier is missing."))
    try:
        if inv.get("date") and date.fromisoformat(inv["date"]) > date.today(): out.append(issue("FUTURE_DATE", "warn", "Invoice date is in the future.", found=inv["date"]))
    except ValueError: out.append(issue("BAD_DATE", "warn", "Invoice date is not a valid YYYY-MM-DD date.", found=inv.get("date")))
    if not items: out.append(issue("NO_ITEMS", "error", "Invoice has no items."))
    calc = D("0"); seen = {}
    for i, it in enumerate(items):
        n = it.get("name") or f"item {i+1}"
        q, r = _d(it.get("qty")), _d(it.get("rate"))
        if q is None or r is None: out.append(issue("BAD_NUMBER", "error", f"{n}: qty or rate is not a number.", field=f"items[{i}]")); continue
        if q <= 0: out.append(issue("QTY_NOT_POSITIVE", "error", f"{n}: quantity must be above 0.", field=f"items[{i}].qty", found=str(q)))
        if r < 0: out.append(issue("NEGATIVE_RATE", "error", f"{n}: rate is negative.", field=f"items[{i}].rate", found=str(r)))
        if r == 0: out.append(issue("ZERO_RATE", "warn", f"{n}: rate is 0.", field=f"items[{i}].rate"))
        if not it.get("uom"): out.append(issue("MISSING_UOM", "warn", f"{n}: unit of measure is missing.", field=f"items[{i}].uom"))
        disc = _d(it.get("discount"), "0") or D("0")
        line = _q(q * r - disc)
        calc += line
        if it.get("amount") not in (None, ""):
            a = _d(it["amount"])
            if a is not None and abs(a - line) > tol: out.append(issue("LINE_TOTAL_MISMATCH", "error", f"{n}: amount {a} does not equal qty x rate ({line}).", field=f"items[{i}].amount", expected=str(line), found=str(a)))
        key = (n.strip().lower(), (it.get("uom") or "").lower())
        if key in seen: out.append(issue("DUPLICATE_LINE", "warn", f"{n} appears twice; merge or confirm.", field=f"items[{i}]"))
        seen[key] = i
        hist = (price_history or {}).get(n.strip().lower())
        if hist and r is not None:
            h = _d(hist)
            if h and h > 0 and (r > h * D("1.5") or r < h * D("0.5")): out.append(issue("PRICE_OUTLIER", "warn", f"{n}: rate {r} is far from usual {h}. Check for a decimal slip.", field=f"items[{i}].rate", expected=str(h), found=str(r)))
    calc = _q(calc)
    if inv.get("sub_total") not in (None, ""):
        st = _d(inv["sub_total"])
        if st is not None and abs(st - calc) > tol: out.append(issue("SUBTOTAL_MISMATCH", "error", f"Sub total {st} does not match items ({calc}).", expected=str(calc), found=str(st)))
    base = _d(inv.get("sub_total"), str(calc)) if inv.get("sub_total") not in (None, "") else calc
    gdisc = _d(inv.get("discount"), "0") or D("0")
    expect_tax = None
    if tax_rate is not None and inv.get("tax") not in (None, ""):
        expect_tax = _q((base - gdisc) * _d(tax_rate))
        t = _d(inv["tax"])
        if t is not None and abs(t - expect_tax) > max(tol, D("0.02")): out.append(issue("TAX_MISMATCH", "error", f"Tax {t} differs from {tax_rate} x taxable amount ({expect_tax}).", expected=str(expect_tax), found=str(t)))
    if inv.get("total") not in (None, ""):
        tax = _d(inv.get("tax"), "0") or D("0")
        exp = _q(base - gdisc + tax); tot = _d(inv["total"])
        if tot is not None and abs(tot - exp) > tol: out.append(issue("TOTAL_MISMATCH", "error", f"Total {tot} should be {exp} (sub total - discount + tax).", expected=str(exp), found=str(tot)))
    return out

def check_stock(movements, opening=None):
    """movements: [{product, qty (+in/-out), ref?}]; opening: {product: qty}. Flags negative running stock."""
    out, bal = [], {k: _d(v) for k, v in (opening or {}).items()}
    for m in movements:
        p = m.get("product"); q = _d(m.get("qty"))
        if q is None: out.append(issue("BAD_NUMBER", "error", f"{p}: quantity is not a number.", field=p)); continue
        bal[p] = bal.get(p, D("0")) + q
        if bal[p] < 0: out.append(issue("NEGATIVE_STOCK", "error", f"{p}: stock goes below zero ({bal[p]}) at {m.get('ref','a movement')}. Check the sale/return entry or a missing purchase.", field=p, found=str(bal[p])))
    return out

def emi(principal, annual_rate_pct, months):
    """Reducing-balance EMI."""
    P, r, n = _d(principal), _d(annual_rate_pct) / 1200, int(months)
    if r == 0: return _q(P / n)
    f = (1 + r) ** n
    return _q(P * r * f / (f - 1))

def check_loan(loan):
    """loan: {principal, annual_rate_pct, months, emi?, paid:[{amount,date}], outstanding?}"""
    out = []
    e = emi(loan["principal"], loan["annual_rate_pct"], loan["months"])
    if loan.get("emi") not in (None, ""):
        got = _d(loan["emi"])
        if abs(got - e) > D("1"): out.append(issue("EMI_MISMATCH", "error", f"EMI {got} differs from reducing-balance EMI {e}. If flat-rate is intended, confirm it.", expected=str(e), found=str(got)))
    paid = sum((_d(p.get("amount")) or D("0")) for p in loan.get("paid", []))
    if loan.get("outstanding") not in (None, ""):
        total = _q(e * int(loan["months"]))
        exp_out = _q(total - paid)
        if abs(_d(loan["outstanding"]) - exp_out) > D("1"): out.append(issue("OUTSTANDING_MISMATCH", "warn", f"Outstanding {loan['outstanding']} does not match schedule total minus payments ({exp_out}).", expected=str(exp_out), found=str(loan["outstanding"])))
    if any((_d(p.get("amount")) or 0) <= 0 for p in loan.get("paid", [])): out.append(issue("BAD_PAYMENT", "error", "A payment amount is zero or negative."))
    return out

def check_day_end(d):
    """d: {opening_cash, cash_sales, other_sales?, expenses?, cash_deposited?, closing_cash}"""
    exp = (_d(d.get("opening_cash")) + _d(d.get("cash_sales")) - _d(d.get("expenses"), "0") - _d(d.get("cash_deposited"), "0"))
    got = _d(d.get("closing_cash"))
    return [] if abs(got - exp) <= D("0.01") else [issue("CASH_MISMATCH", "error", f"Closing cash {got} should be {exp}; difference {_q(got-exp)}. Check unrecorded expense, wrong change given, or a missed sale.", expected=str(exp), found=str(got))]

CHECKS = {"invoice": check_invoice, "stock": check_stock, "loan": check_loan, "day_end": check_day_end}
