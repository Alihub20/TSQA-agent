"""Sanity check for the environment itself (not a baseline).

One test per business rule. Against BANK_MODE=clean every test passes;
against BANK_MODE=buggy every test fails. That proves each seeded bug is
real and detectable. Run: BANK_URL=http://localhost:8000 pytest tests/
"""
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal

import pytest
import requests

URL = os.environ.get("BANK_URL", "http://localhost:8000")
DB = os.environ.get("BANK_DB", "bank.db")


def bal(acc):
    return requests.get(f"{URL}/accounts/{acc}").json()["balance"]


def total():
    return sum(a["balance"] for a in requests.get(f"{URL}/accounts").json() if a["currency"] == "USD")


@pytest.fixture(autouse=True)
def reset():
    requests.post(f"{URL}/admin/reset")


def test_R1_negative_transfer_rejected():
    r = requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "A2", "amount": -500})
    assert r.status_code == 400 and bal("A1") == 100_000


def test_R2_payment_overdraft_rejected():
    r = requests.post(f"{URL}/payments", json={"account_id": "A2", "merchant": "M", "amount": 60_000})
    assert r.status_code == 400 and bal("A2") == 50_000


def test_R3_idempotent_payment():
    for _ in range(2):
        requests.post(f"{URL}/payments", json={"account_id": "A1", "merchant": "M", "amount": 1_000},
                      headers={"Idempotency-Key": "k1"})
    assert bal("A1") == 99_000


def test_R4_cumulative_refunds_limited():
    pid = requests.post(f"{URL}/payments", json={"account_id": "A1", "merchant": "M", "amount": 1_000}).json()["payment_id"]
    codes = [requests.post(f"{URL}/refunds", json={"payment_id": pid, "amount": 700}).status_code for _ in range(2)]
    assert codes == [200, 400] and bal("A1") == 99_700


def test_R5_atomic_transfer():
    requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "ZZ", "amount": 1_000})
    assert bal("A1") == 100_000


def test_R6_concurrent_transfers():
    body = {"from_account": "A2", "to_account": "A1", "amount": 30_000}
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: requests.post(f"{URL}/transfers", json=body), range(8)))
    assert bal("A2") >= 0 and total() == 150_000


def test_R7_conversion_rounds_half_up():
    rate = next(r["rate"] for r in requests.get(f"{URL}/rates").json() if r["from"] == "USD" and r["to"] == "EUR")
    r = requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "A3", "amount": 1_000}).json()
    expected = int((Decimal(1_000) * Decimal(rate)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    assert r["credited"] == expected


def test_R8_audit_trail_matches_balances():
    requests.post(f"{URL}/deposits", json={"account_id": "A2", "amount": 700})
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = conn.execute("""
        SELECT a.id, a.balance,
          COALESCE((SELECT SUM(credit_amount) FROM transactions WHERE credit_account=a.id),0)
        - COALESCE((SELECT SUM(debit_amount) FROM transactions WHERE debit_account=a.id),0)
        FROM accounts a""").fetchall()
    assert all(b == ledger for _, b, ledger in rows)
