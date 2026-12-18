"""TransQA Agent: a tool-using LLM agent that tests the bank against its business rules.

Loop: reason -> call a tool -> observe -> ... -> report bugs -> finish.
Reflection (Reflexion-style): before a bug report is filed, a reviewer call
checks the evidence; if it rejects the report, the critique goes back to the
agent, which revises its test instead of filing a false alarm.

Works with any OpenAI-compatible API, including the free tiers of
Google Gemini and Groq. Configure in .env (see .env.example).

Run:  python -m agent.agent                              (full test of all rules)
      python -m agent.agent --task "Test only refunds"   (your own prompt)
      python -m agent.agent --chat                       (type prompts one after another)
      python -m agent.agent --no-reflection              (ablation)
"""
import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI

from agent.tools import TOOL_SCHEMAS, execute_tool


def load_env(path: str = ".env") -> None:
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


SYSTEM_PROMPT = """You are TransQA, an expert QA engineer testing a banking REST API.
Goal: find violations of the business rules R1–R8. Money must never be lost, duplicated or left inconsistent.

How to work:
1. First call get_business_rules and get_api_spec.
2. Test the rules one at a time. Before each independent test, call reset_bank so you know the starting balances.
3. For each rule, design concrete requests that would expose a violation, including edge cases
   (negative or zero amounts, retries with the same Idempotency-Key, repeated refunds, missing accounts,
   simultaneous transfers with parallel_requests, currency conversion, ledger vs balance).
4. Never judge from the API response alone: confirm with sql_query on the real data
   (balances, transactions, totals) or with GET requests.
5. Only call report_bug when you have concrete evidence. One report per rule is enough.
6. When all eight rules are tested, call finish with a short summary of what passed and failed.
Be efficient: you have a limited number of steps.

If the user gives you a specific instruction instead (for example "test only refunds",
"check rounding for USD to KZT", or a question about earlier results), do exactly that, using the
same careful method. Then call finish with a clear answer to the user. For a question you can answer
from what you already know, just reply in text without tools."""

FULL_TEST_TASK = "Start testing the bank now: test all eight rules."

CRITIC_PROMPT = """You review bug reports from an automated QA agent for a banking API.
Decide whether the evidence really proves a violation of the stated business rule, or whether the
test itself could be wrong (wrong expected value, account not reset, misread response, rounding
misunderstanding, wrong rule). Reply with JSON only: {"verdict": "CONFIRM" or "REJECT", "reason": "..."}"""


class TransQAAgent:
    def __init__(self, reflection: bool = True, max_steps: int = 40, on_event=None):
        load_env()
        self.client = OpenAI(
            base_url=os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            api_key=os.environ.get("LLM_API_KEY", ""),
            max_retries=6,  # automatic backoff on free-tier rate limits (HTTP 429)
        )
        self.model = os.environ.get("LLM_MODEL", "gemini-3.8-flash")
        self.min_interval = float(os.environ.get("LLM_MIN_INTERVAL", "0"))
        self.reflection = reflection
        self.max_steps = max_steps
        self.on_event = on_event or (lambda kind, data: print(f"[{kind}] {data}"))
        self.rules = Path(__file__).resolve().parent.parent.joinpath("rules.md").read_text()
        self.stats = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "steps": 0,
                      "rejected_reports": 0}
        self.reports: list[dict] = []
        self.messages: list[dict] = []  # kept between run() calls, so follow-up prompts have context
        self._recent_outputs: list[str] = []
        self._last_call = 0.0

    # -------------------------------------------------------------- LLM call
    def _chat(self, messages, tools=None):
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        kwargs = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            kwargs["tools"] = tools
        resp = self.client.chat.completions.create(**kwargs)
        self._last_call = time.time()
        self.stats["llm_calls"] += 1
        if resp.usage:
            self.stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.stats["completion_tokens"] += resp.usage.completion_tokens or 0
        return resp.choices[0].message

    # -------------------------------------------------------------- reflection
    def _review(self, report: dict, recent: list[str]) -> tuple[bool, str]:
        rule_line = next((l for l in self.rules.splitlines() if f"**{report.get('rule_id', '')} " in l), "")
        user = (f"Rule: {rule_line}\n\nReport:\n{json.dumps(report, indent=1)}\n\n"
                f"Recent tool outputs the agent saw:\n" + "\n---\n".join(recent[-6:]))
        msg = self._chat([{"role": "system", "content": CRITIC_PROMPT}, {"role": "user", "content": user}])
        text = (msg.content or "").strip()
        ok = "REJECT" not in text.upper()
        return ok, text

    # -------------------------------------------------------------- main loop
    def run(self, task: str | None = None) -> dict:
        """Run the agent on one instruction.

        task=None  -> the standard full test of all eight rules (used by the evaluation).
        task="..." -> your own prompt, e.g. "Test only refunds" or "Why did R6 fail?".
        Calling run() again continues the same conversation.
        """
        start = time.time()
        custom = bool(task and task.strip())
        messages = self.messages
        if not messages:
            messages.append({"role": "system", "content": SYSTEM_PROMPT})
        messages.append({"role": "user", "content": task.strip() if custom else FULL_TEST_TASK})
        recent_outputs = self._recent_outputs
        reports_before = len(self.reports)
        nudges = 0
        finished = False
        answer = ""

        for _ in range(self.max_steps):
            self.stats["steps"] += 1
            msg = self._chat(messages, tools=TOOL_SCHEMAS)
            entry = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                # model_dump keeps provider extras (e.g. Gemini thought signatures) the API needs back
                entry["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
            messages.append(entry)
            if msg.content:
                self.on_event("thought", msg.content.strip()[:500])

            if not msg.tool_calls:
                if custom or nudges >= 2:  # a plain text reply is the answer to the user's prompt
                    answer = (msg.content or "").strip()
                    finished = True
                    break
                nudges += 1
                messages.append({"role": "user", "content":
                                 "Continue: test the remaining rules with tools, then call finish."})
                continue

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.on_event("tool", f"{name}({json.dumps(args)[:300]})")

                if name == "finish":
                    result = "Finished."
                    finished = True
                    answer = args.get("summary", "")
                    self.on_event("finish", answer)
                elif name == "report_bug":
                    result = self._handle_report(args, recent_outputs)
                else:
                    result = execute_tool(name, args)
                    recent_outputs.append(f"{name}: {result[:800]}")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            if finished:
                break

        self.stats["seconds"] = round(self.stats.get("seconds", 0) + time.time() - start, 1)
        self.stats["finished"] = finished
        return {"task": task or FULL_TEST_TASK, "answer": answer, "reports": self.reports,
                "new_reports": self.reports[reports_before:], "stats": self.stats,
                "reflection": self.reflection, "model": self.model}

    def _handle_report(self, args: dict, recent: list[str]) -> str:
        rule = str(args.get("rule_id", "")).strip().upper()
        args["rule_id"] = rule
        if any(r["rule_id"] == rule for r in self.reports):
            return f"A report for {rule} is already filed. Move on to another rule."
        if self.reflection:
            ok, critique = self._review(args, recent)
            self.on_event("review", critique[:400])
            if not ok:
                self.stats["rejected_reports"] += 1
                return ("Report NOT filed. A reviewer doubts the evidence: " + critique +
                        " Check your test (reset, expected values, SQL) and report again only if confirmed.")
        self.reports.append(args)
        self.on_event("bug", f"{rule}: {args.get('title', '')}")
        return f"Bug report for {rule} filed."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reflection", action="store_true", help="ablation: file reports without review")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--out", default=None, help="where to save the JSON result")
    ap.add_argument("--task", default=None, help='your own instruction, e.g. "Test only refunds"')
    ap.add_argument("--chat", action="store_true", help="interactive: type instructions one after another")
    a = ap.parse_args()
    agent = TransQAAgent(reflection=not a.no_reflection, max_steps=a.max_steps)

    if a.chat:
        print("TransQA chat. Type an instruction (Enter on an empty line = full test of all rules, 'exit' to quit).")
        result = None
        while True:
            try:
                prompt = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.lower() in {"exit", "quit"}:
                break
            result = agent.run(prompt or None)
            print(f"\nAgent> {result['answer'] or '(no answer)'}")
            for r in result["new_reports"]:
                print(f"  Bug {r['rule_id']}: {r.get('title', '')}")
        if result is None:
            return
    else:
        result = agent.run(a.task)
        if result["answer"]:
            print(f"\nAgent> {result['answer']}")

    out = Path(a.out or f"results/agent_{int(time.time())}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\n{len(result['reports'])} bug report(s). Saved to {out}")
    print(json.dumps(result["stats"], indent=2))


if __name__ == "__main__":
    main()
