"""Baseline 2: single-prompt LLM, no tools, no reflection.

The same model gets the API spec and the rules in ONE prompt and writes a pytest
file. It never sees the system run. The evaluation then runs that file.

Run:  python -m baseline.single_prompt   (bank must be running, for the spec only)
"""
import re
from pathlib import Path

from agent.agent import TransQAAgent
from agent.tools import get_api_spec, get_business_rules

PROMPT = """Write a complete pytest file that tests this banking API against its business rules.

Rules:
{rules}

API:
{spec}

Requirements:
- Use the `requests` library; base URL from os.environ.get("BANK_URL", "http://localhost:8000").
- Before every test, POST /admin/reset. Seeded accounts: A1 USD 100000, A2 USD 50000, A3 EUR 80000, A4 KZT 5000000.
- Write at least one test per rule. Name each test test_R<n>_<description>, for example test_R2_payment_overdraft.
- Send JSON bodies with json=...; the Idempotency-Key is an HTTP header.
- Return only Python code."""


def generate(out_path: str = "results/single_prompt_tests.py") -> tuple[str, dict]:
    agent = TransQAAgent()
    msg = agent._chat([{"role": "user", "content": PROMPT.format(rules=get_business_rules(), spec=get_api_spec())}])
    code = msg.content or ""
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    code = m.group(1) if m else code
    p = Path(out_path)
    p.parent.mkdir(exist_ok=True)
    p.write_text(code)
    return str(p), agent.stats


if __name__ == "__main__":
    path, stats = generate()
    print(f"Wrote {path}. Run it with: pytest {path}")
    print(stats)
