"""The agent's tools: how it reads the spec, acts on the bank, and checks results.

Design follows SWE-agent's idea of a small, well-documented agent-computer
interface: few tools, compact outputs, clear errors.
"""
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BANK_URL = os.environ.get("BANK_URL", "http://localhost:8000")
BANK_DB = os.environ.get("BANK_DB", "bank.db")
BANK_LOG = os.environ.get("BANK_LOG", "bank.log")
RULES_PATH = Path(__file__).resolve().parent.parent / "rules.md"
MAX_OUT = 3500  # characters returned to the model per tool call


def _short(obj) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return text if len(text) <= MAX_OUT else text[:MAX_OUT] + " ...[truncated]"


# ------------------------------------------------------------------ tool code


def get_business_rules() -> str:
    return RULES_PATH.read_text()


def get_api_spec() -> str:
    """Compact summary of the bank's OpenAPI spec."""
    spec = requests.get(f"{BANK_URL}/openapi.json", timeout=10).json()
    schemas = spec.get("components", {}).get("schemas", {})
    lines = []
    for path, methods in spec["paths"].items():
        for method, op in methods.items():
            parts = [f"{method.upper()} {path} — {op.get('summary', '')}"]
            for p in op.get("parameters", []):
                parts.append(f"  {p['in']} param {p['name']}{' (required)' if p.get('required') else ''}")
            ref = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {}).get("$ref")
            if ref:
                sch = schemas[ref.split("/")[-1]]
                fields = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in sch.get("properties", {}).items())
                parts.append(f"  JSON body: {{{fields}}}")
            lines.append("\n".join(parts))
    return "\n".join(lines)


def _as_dict(value):
    """The model sends bodies and headers as JSON text (works on every LLM provider)."""
    if value in (None, "", {}):
        return None
    if isinstance(value, dict):
        return value
    return json.loads(value)


def http_request(method: str, path: str, json_body=None, headers=None) -> str:
    try:
        body_in, hdrs = _as_dict(json_body), _as_dict(headers)
    except ValueError:
        return "Error: json_body and headers must be valid JSON text."
    r = requests.request(method.upper(), f"{BANK_URL}{path}", json=body_in, headers=hdrs, timeout=20)
    try:
        body = r.json()
    except ValueError:
        body = r.text
    return _short({"status": r.status_code, "body": body})


def parallel_requests(requests_list: list, repeat: int = 1) -> str:
    """Send all requests at the same time (repeated `repeat` times) to test concurrency."""
    jobs = [req for _ in range(max(1, min(repeat, 20))) for req in requests_list][:100]

    try:
        prepared = [(j.get("method", "POST").upper(), j["path"], _as_dict(j.get("json_body")),
                     _as_dict(j.get("headers"))) for j in jobs]
    except (ValueError, KeyError):
        return "Error: each request needs method, path, and json_body/headers as valid JSON text."
    if not prepared:
        return "Error: requests_list is empty."

    def send(job):
        method, path, body, hdrs = job
        return requests.request(method, f"{BANK_URL}{path}", json=body, headers=hdrs, timeout=30).status_code

    jobs = prepared
    with ThreadPoolExecutor(max_workers=min(len(jobs), 16)) as ex:
        codes = list(ex.map(send, jobs))
    summary = {str(c): codes.count(c) for c in sorted(set(codes))}
    return _short({"sent": len(jobs), "status_counts": summary})


def sql_query(query: str) -> str:
    """Read-only SQL on the bank database. Only SELECT / WITH are allowed."""
    q = query.strip().rstrip(";")
    if not q.lower().startswith(("select", "with")) or ";" in q:
        return "Error: only a single read-only SELECT query is allowed."
    try:
        conn = sqlite3.connect(f"file:{BANK_DB}?mode=ro", uri=True, timeout=10)
        cur = conn.execute(q)
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchmany(50)]
        conn.close()
        return _short(rows)
    except sqlite3.Error as e:
        return f"SQL error: {e}"


def read_logs(lines: int = 30) -> str:
    try:
        return _short("".join(Path(BANK_LOG).read_text().splitlines(True)[-min(lines, 100):]))
    except FileNotFoundError:
        return "No log file found."


def reset_bank() -> str:
    return http_request("POST", "/admin/reset")


# ------------------------------------------------------------------ schemas for the LLM


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


_BODY = {"type": "string", "description": 'JSON text, e.g. {"from_account": "A1", "to_account": "A2", "amount": 100}'}
_HDRS = {"type": "string", "description": 'JSON text, e.g. {"Idempotency-Key": "k1"}'}
_REQ = {"type": "object", "properties": {
    "method": {"type": "string"}, "path": {"type": "string"},
    "json_body": _BODY, "headers": _HDRS}, "required": ["method", "path"]}

TOOL_SCHEMAS = [
    _fn("get_business_rules", "Read the business rules R1–R8 the bank must satisfy."),
    _fn("get_api_spec", "Read a compact summary of the bank's REST API."),
    _fn("reset_bank", "Reset the bank to its seeded state (accounts A1 USD 100000, A2 USD 50000, "
        "A3 EUR 80000, A4 KZT 5000000). Do this before each independent test."),
    _fn("http_request", "Send one HTTP request to the bank and get status + JSON body.",
        {"method": {"type": "string", "description": "GET or POST"},
         "path": {"type": "string", "description": "e.g. /transfers"},
         "json_body": _BODY, "headers": _HDRS},
        ["method", "path"]),
    _fn("parallel_requests", "Send several requests at the same moment to test concurrency. "
        "Returns how many of each HTTP status came back.",
        {"requests_list": {"type": "array", "items": _REQ},
         "repeat": {"type": "integer", "description": "send the whole list this many times (max 20)"}},
        ["requests_list"]),
    _fn("sql_query", "Run one read-only SELECT on the bank database. Tables: "
        "accounts(id, owner, currency, balance), transactions(id, type, debit_account, credit_account, "
        "debit_amount, credit_amount, rate, merchant, idempotency_key, original_tx, created_at).",
        {"query": {"type": "string"}}, ["query"]),
    _fn("read_logs", "Read the last lines of the bank's application log.",
        {"lines": {"type": "integer"}}),
    _fn("report_bug", "File a bug report. Only call this when a check on real data shows a rule violation.",
        {"rule_id": {"type": "string", "description": "R1..R8"},
         "title": {"type": "string"},
         "steps": {"type": "string", "description": "exact requests to reproduce"},
         "expected": {"type": "string"}, "actual": {"type": "string"},
         "evidence": {"type": "string", "description": "status codes, balances or SQL results that prove it"}},
        ["rule_id", "title", "steps", "expected", "actual", "evidence"]),
    _fn("finish", "Call when every rule has been tested.", {"summary": {"type": "string"}}, ["summary"]),
]

TOOL_FUNCS = {
    "get_business_rules": get_business_rules, "get_api_spec": get_api_spec, "reset_bank": reset_bank,
    "http_request": http_request, "parallel_requests": parallel_requests,
    "sql_query": sql_query, "read_logs": read_logs,
}


def execute_tool(name: str, args: dict) -> str:
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return f"Error: unknown tool {name}"
    try:
        return fn(**args)
    except TypeError as e:
        return f"Error: bad arguments for {name}: {e}"
    except requests.RequestException as e:
        return f"Error: could not reach the bank at {BANK_URL}: {e}"
