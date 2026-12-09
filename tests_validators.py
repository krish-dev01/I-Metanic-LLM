import sys; sys.path.insert(0, "api")
from validators import *
inv = {"invoice_no": "INV-1", "date": "2026-12-01", "supplier": "S", "items": [{"name": "Rice", "qty": 10, "rate": "5.00", "uom": "kg", "amount": "50.00"}, {"name": "Oil", "qty": 2, "rate": "12.50", "uom": "l", "amount": "26.00"}], "sub_total": "75.00", "tax": "3.75", "total": "78.75"}
c = {i["code"] for i in check_invoice(inv, 0.05)}; assert c == {"LINE_TOTAL_MISMATCH"}, c
inv["items"][1]["amount"] = "25.00"; assert check_invoice(inv, 0.05) == []
assert {i["code"] for i in check_invoice(inv, 0.05, known_invoice_nos=["INV-1"])} == {"DUPLICATE_INVOICE"}
inv2 = dict(inv, total="80.00"); assert {i["code"] for i in check_invoice(inv2, 0.05)} == {"TOTAL_MISMATCH"}
assert {i["code"] for i in check_invoice(inv, 0.05, price_history={"rice": 0.5})} == {"PRICE_OUTLIER"}
assert [i["code"] for i in check_stock([{"product": "A", "qty": 5}, {"product": "A", "qty": -8}])] == ["NEGATIVE_STOCK"]
assert str(emi(100000, 12, 12)) == "8884.88", emi(100000, 12, 12)
assert check_loan({"principal": 100000, "annual_rate_pct": 12, "months": 12, "emi": "8884.88"}) == []
assert [i["code"] for i in check_loan({"principal": 100000, "annual_rate_pct": 12, "months": 12, "emi": "8000"})] == ["EMI_MISMATCH"]
assert check_day_end({"opening_cash": 100, "cash_sales": 500, "expenses": 50, "closing_cash": 550}) == []
assert check_day_end({"opening_cash": 100, "cash_sales": 500, "expenses": 50, "closing_cash": 500})[0]["code"] == "CASH_MISMATCH"
print("all validator tests passed")
