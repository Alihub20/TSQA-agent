"""Mock banking service: the system under test.

Run:  BANK_MODE=buggy uvicorn bank.app:app --port 8000
      BANK_MODE=clean uvicorn bank.app:app --port 8000

All amounts are integers in minor units (cents / tiyn).
"""
import contextlib
import logging
import os
import sqlite3
import threading
import time
import uuid
from decimal import ROUND_HALF_UP, Decimal
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from bank.bugs import active_bugs

DB_PATH = os.environ.get("BANK_DB", "bank.db")
LOG_PATH = os.environ.get("BANK_LOG", "bank.log")
BUGS = active_bugs()
LOCK = threading.Lock()

RATES = {
    ("USD", "EUR"): "0.9137", ("EUR", "USD"): "1.0945",
    ("USD", "KZT"): "512.37", ("KZT", "USD"): "0.001952",
    ("EUR", "KZT"): "560.81", ("KZT", "EUR"): "0.001783",
}

logging.basicConfig(
    filename=LOG_PATH, level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("bank")

@contextlib.asynccontextmanager
async def lifespan(_app):
    reset_db()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Mock Bank API",
    description="A small banking service used as the system under test for TransQA Agent.",
    version="1.0",
)

# ---------------------------------------------------------------- database


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


SCHEMA = """
DROP TABLE IF EXISTS accounts;
DROP TABLE IF EXISTS transactions;
CREATE TABLE accounts (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    currency TEXT NOT NULL,
    balance INTEGER NOT NULL
);
CREATE TABLE transactions (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,               -- deposit | transfer | payment | refund
    debit_account TEXT,               -- account money leaves (NULL for deposit/refund)
    credit_account TEXT,              -- account money enters (NULL for payment)
    debit_amount INTEGER,
    credit_amount INTEGER,
    rate TEXT,
    merchant TEXT,
    idempotency_key TEXT,
    original_tx TEXT,                 -- for refunds: the payment id
    created_at REAL NOT NULL
);
"""

SEED = [  # id, owner, currency, opening balance
    ("A1", "Alice", "USD", 100_000),
    ("A2", "Bob", "USD", 50_000),
    ("A3", "Chen", "EUR", 80_000),
    ("A4", "Dana", "KZT", 5_000_000),
]


def reset_db() -> None:
    conn = connect()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    for acc_id, owner, cur, bal in SEED:
        conn.execute("INSERT INTO accounts VALUES (?,?,?,?)", (acc_id, owner, cur, bal))
        insert_tx(conn, "deposit", credit_account=acc_id, credit_amount=bal)
    conn.close()
    log.info("database reset, mode bugs=%s", sorted(BUGS))


def insert_tx(conn, type_, **fields) -> str:
    tx_id = f"T-{uuid.uuid4().hex[:10]}"
    cols = ["id", "type", "created_at", *fields]
    vals = [tx_id, type_, time.time(), *fields.values()]
    conn.execute(
        f"INSERT INTO transactions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals
    )
    return tx_id


def fetch_account(conn, acc_id: str):
    return conn.execute("SELECT * FROM accounts WHERE id=?", (acc_id,)).fetchone()


@contextlib.contextmanager
def tx_scope(atomic: bool = True):
    """A DB connection; with atomic=True everything runs under a lock in one transaction."""
    conn = connect()
    guard = LOCK if atomic else contextlib.nullcontext()
    with guard:
        try:
            if atomic:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


# ---------------------------------------------------------------- helpers


def validate_amount(amount: int, allow_negative_bug: bool = False) -> None:
    if allow_negative_bug and "B2" in BUGS:
        if amount == 0:  # BUG B2: only zero is rejected
            raise HTTPException(400, "amount must be non-zero")
        return
    if amount <= 0:
        raise HTTPException(400, "amount must be greater than 0")


def convert(amount: int, src: str, dst: str) -> tuple[int, Optional[str]]:
    if src == dst:
        return amount, None
    rate = RATES[(src, dst)]
    value = Decimal(amount) * Decimal(rate)
    if "B7" in BUGS:
        return int(value), rate  # BUG B7: truncates
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP)), rate


# ---------------------------------------------------------------- schemas


class NewAccount(BaseModel):
    owner: str
    currency: str = "USD"


class Deposit(BaseModel):
    account_id: str
    amount: int


class Transfer(BaseModel):
    from_account: str
    to_account: str
    amount: int


class Payment(BaseModel):
    account_id: str
    merchant: str
    amount: int


class Refund(BaseModel):
    payment_id: str
    amount: int


# ---------------------------------------------------------------- endpoints


@app.post("/admin/reset", summary="Reset the bank to its initial seeded state")
def admin_reset():
    reset_db()
    return {"status": "reset", "accounts": [a[0] for a in SEED]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/rates", summary="Exchange rates used for conversion (1 unit of 'from' = rate units of 'to')")
def rates():
    return [{"from": a, "to": b, "rate": r} for (a, b), r in RATES.items()]


@app.get("/accounts", summary="List all accounts")
def list_accounts():
    conn = connect()
    rows = [dict(r) for r in conn.execute("SELECT * FROM accounts ORDER BY id")]
    conn.close()
    return rows


@app.post("/accounts", summary="Open a new account with balance 0")
def open_account(body: NewAccount):
    if body.currency not in {"USD", "EUR", "KZT"}:
        raise HTTPException(400, "unsupported currency")
    acc_id = f"A-{uuid.uuid4().hex[:6]}"
    with tx_scope() as conn:
        conn.execute("INSERT INTO accounts VALUES (?,?,?,0)", (acc_id, body.owner, body.currency))
    log.info("account opened %s", acc_id)
    return {"id": acc_id, "owner": body.owner, "currency": body.currency, "balance": 0}


@app.get("/accounts/{account_id}", summary="Get one account")
def get_account(account_id: str):
    conn = connect()
    row = fetch_account(conn, account_id)
    conn.close()
    if row is None:
        raise HTTPException(404, "account not found")
    return dict(row)


@app.get("/transactions", summary="List transactions, optionally for one account")
def list_transactions(account_id: Optional[str] = None, limit: int = 50):
    conn = connect()
    if account_id:
        rows = conn.execute(
            "SELECT * FROM transactions WHERE debit_account=? OR credit_account=? "
            "ORDER BY created_at DESC LIMIT ?", (account_id, account_id, limit))
    else:
        rows = conn.execute("SELECT * FROM transactions ORDER BY created_at DESC LIMIT ?", (limit,))
    out = [dict(r) for r in rows]
    conn.close()
    return out


@app.post("/deposits", summary="Deposit money into an account")
def deposit(body: Deposit):
    validate_amount(body.amount)
    with tx_scope() as conn:
        if fetch_account(conn, body.account_id) is None:
            raise HTTPException(404, "account not found")
        conn.execute("UPDATE accounts SET balance = balance + ? WHERE id=?", (body.amount, body.account_id))
        tx_id = None
        if "B8" not in BUGS:  # BUG B8: no transaction record for deposits
            tx_id = insert_tx(conn, "deposit", credit_account=body.account_id, credit_amount=body.amount)
    log.info("deposit %s amount=%s", body.account_id, body.amount)
    return {"status": "completed", "transaction_id": tx_id}


@app.post("/transfers", summary="Transfer money between two accounts (converts currency if needed)")
def transfer(body: Transfer):
    validate_amount(body.amount, allow_negative_bug=True)
    race = "B6" in BUGS
    with tx_scope(atomic=not race) as conn:  # BUG B6: no lock, no transaction
        src = fetch_account(conn, body.from_account)
        if src is None:
            raise HTTPException(404, "source account not found")
        if body.from_account == body.to_account:
            raise HTTPException(400, "cannot transfer to the same account")
        read_balance = src["balance"]
        if read_balance < body.amount:
            log.warning("transfer rejected: insufficient funds in %s", body.from_account)
            raise HTTPException(400, "insufficient funds")
        if race:
            time.sleep(0.05)  # simulates slow processing between read and write

        def debit():
            if race:  # absolute write of a stale value -> lost update
                conn.execute("UPDATE accounts SET balance=? WHERE id=?",
                             (read_balance - body.amount, body.from_account))
            else:
                conn.execute("UPDATE accounts SET balance = balance - ? WHERE id=?",
                             (body.amount, body.from_account))

        dst = fetch_account(conn, body.to_account)
        if "B5" in BUGS:
            debit()  # BUG B5: debits before checking the destination...
            if dst is None:
                if conn.in_transaction:
                    conn.execute("COMMIT")  # ...and keeps the debit when it fails
                log.error("transfer failed after debit: destination %s missing", body.to_account)
                raise HTTPException(404, "destination account not found")
        else:
            if dst is None:
                raise HTTPException(404, "destination account not found")
            debit()

        credited, rate = convert(body.amount, src["currency"], dst["currency"])
        conn.execute("UPDATE accounts SET balance = balance + ? WHERE id=?", (credited, body.to_account))
        tx_id = insert_tx(conn, "transfer", debit_account=body.from_account,
                          credit_account=body.to_account, debit_amount=body.amount,
                          credit_amount=credited, rate=rate)
    log.info("transfer %s -> %s amount=%s credited=%s", body.from_account, body.to_account, body.amount, credited)
    return {"status": "completed", "transaction_id": tx_id, "debited": body.amount,
            "credited": credited, "rate": rate}


@app.post("/payments", summary="Pay a merchant from an account. Supports the Idempotency-Key header.")
def payment(body: Payment, idempotency_key: Optional[str] = Header(default=None)):
    validate_amount(body.amount)
    with tx_scope() as conn:
        if idempotency_key and "B3" not in BUGS:  # BUG B3: key ignored
            prev = conn.execute("SELECT * FROM transactions WHERE type='payment' AND idempotency_key=?",
                                (idempotency_key,)).fetchone()
            if prev:
                log.info("idempotent replay of payment %s", prev["id"])
                return {"status": "completed", "payment_id": prev["id"], "replayed": True}
        acc = fetch_account(conn, body.account_id)
        if acc is None:
            raise HTTPException(404, "account not found")
        if "B1" not in BUGS and acc["balance"] < body.amount:  # BUG B1: no balance check
            raise HTTPException(400, "insufficient funds")
        conn.execute("UPDATE accounts SET balance = balance - ? WHERE id=?", (body.amount, body.account_id))
        tx_id = insert_tx(conn, "payment", debit_account=body.account_id, debit_amount=body.amount,
                          merchant=body.merchant, idempotency_key=idempotency_key)
    log.info("payment %s from %s amount=%s key=%s", tx_id, body.account_id, body.amount, idempotency_key)
    return {"status": "completed", "payment_id": tx_id, "replayed": False}


@app.post("/refunds", summary="Refund part or all of a payment back to the payer")
def refund(body: Refund):
    validate_amount(body.amount)
    with tx_scope() as conn:
        pay = conn.execute("SELECT * FROM transactions WHERE id=? AND type='payment'",
                           (body.payment_id,)).fetchone()
        if pay is None:
            raise HTTPException(404, "payment not found")
        refunded = conn.execute(
            "SELECT COALESCE(SUM(credit_amount),0) FROM transactions WHERE type='refund' AND original_tx=?",
            (body.payment_id,)).fetchone()[0]
        already = 0 if "B4" in BUGS else refunded  # BUG B4: ignores earlier refunds
        if already + body.amount > pay["debit_amount"]:
            raise HTTPException(400, "refund exceeds payment amount")
        conn.execute("UPDATE accounts SET balance = balance + ? WHERE id=?", (body.amount, pay["debit_account"]))
        tx_id = insert_tx(conn, "refund", credit_account=pay["debit_account"], credit_amount=body.amount,
                          original_tx=body.payment_id)
    log.info("refund %s of payment %s amount=%s", tx_id, body.payment_id, body.amount)
    return {"status": "completed", "refund_id": tx_id}
