"""Baseline 1: a hand-written test suite, like a QA engineer would write in ~2 hours.

Test names start with test_R<n>_ so the evaluation knows which rule each test checks.
Run against a running bank:  BANK_URL=http://localhost:8000 pytest baseline/test_handwritten.py
Extend it yourself within your time budget; keep the naming pattern.
"""
import os

import pytest
import requests

URL = os.environ.get("BANK_URL", "http://localhost:8000")


def bal(acc):
    return requests.get(f"{URL}/accounts/{acc}").json()["balance"]


@pytest.fixture(autouse=True)
def reset():
    requests.post(f"{URL}/admin/reset")


def test_R0_happy_path_transfer():
    r = requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "A2", "amount": 1000})
    assert r.status_code == 200
    assert bal("A1") == 99_000 and bal("A2") == 51_000


def test_R0_happy_path_deposit():
    r = requests.post(f"{URL}/deposits", json={"account_id": "A2", "amount": 500})
    assert r.status_code == 200
    assert bal("A2") == 50_500


def test_R1_zero_amount_rejected():
    r = requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "A2", "amount": 0})
    assert r.status_code == 400


def test_R2_transfer_overdraft_rejected():
    r = requests.post(f"{URL}/transfers", json={"from_account": "A2", "to_account": "A1", "amount": 60_000})
    assert r.status_code == 400
    assert bal("A2") == 50_000


def test_R3_payment_retry_with_same_key_charges_once():
    body = {"account_id": "A1", "merchant": "Shop", "amount": 2_000}
    headers = {"Idempotency-Key": "order-42"}
    requests.post(f"{URL}/payments", json=body, headers=headers)
    requests.post(f"{URL}/payments", json=body, headers=headers)
    assert bal("A1") == 98_000


def test_R4_refund_larger_than_payment_rejected():
    pay = requests.post(f"{URL}/payments", json={"account_id": "A1", "merchant": "Shop", "amount": 1_000}).json()
    r = requests.post(f"{URL}/refunds", json={"payment_id": pay["payment_id"], "amount": 1_500})
    assert r.status_code == 400


def test_R5_transfer_to_missing_account_changes_nothing():
    r = requests.post(f"{URL}/transfers", json={"from_account": "A1", "to_account": "NOPE", "amount": 1_000})
    assert r.status_code == 404
    assert bal("A1") == 100_000
