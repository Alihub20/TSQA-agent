# TransQA Agent

An LLM-based AI agent for quality assurance of transaction systems.
SIS project, Alikhan Zhanabil.

The agent reads a banking API's specification and business rules, designs tests,
runs them against a mock bank, checks the results in the database, and files bug
reports. A Reflexion-style reviewer checks every report before it is filed.

Everything runs on free services: **GitHub Codespaces** (cloud dev environment)
and a free LLM API (**Google Gemini** or **Groq**).

## Quick start (about 10 minutes)

1. **Create a GitHub repository** and upload this folder's contents (keep the `.devcontainer` folder).
2. In the repository, click **Code → Codespaces → Create codespace on main**.
   It installs everything automatically. Free personal accounts get 120 core-hours a month,
   which is about 60 hours on the default 2-core machine.
3. **Get a free API key**: Gemini at https://aistudio.google.com/apikey
   (or Groq at https://console.groq.com/keys). Open `.env` and paste it into `LLM_API_KEY`.
4. **Terminal 1, start the bank** (with its 8 hidden bugs):
   ```bash
   uvicorn bank.app:app --port 8000
   ```
5. **Terminal 2, run the agent**:
   ```bash
   python -m agent.agent            # command line
   streamlit run ui.py              # or the web demo (Codespaces opens port 8501)
   ```

### Give the agent your own instructions

Instead of the full test, you can type what you want in plain words, like a chat with an LLM.
The agent remembers the conversation, so follow-up questions work.

```bash
python -m agent.agent --task "Test only the refund rules"
python -m agent.agent --chat     # type one instruction after another; 'exit' to quit
```

Example prompts: "Check currency conversion from USD to KZT", "Send 10 transfers from A2 at
the same time and check the total money", "Which rules failed so far, and why?".
In the web page (`streamlit run ui.py`), type them in the chat box, or click **Run full test**.

To test the bug-free version, start the bank with `BANK_MODE=clean uvicorn bank.app:app --port 8000`.

## Project structure

| Path | What it is |
|---|---|
| `bank/app.py` | Mock bank (FastAPI + SQLite): accounts, deposits, transfers, payments, refunds, currency conversion |
| `bank/bugs.py` | The 8 seeded bugs (ground truth, hidden from the agent) and the `BANK_MODE` switch |
| `rules.md` | Business rules R1–R8 the agent tests against |
| `agent/tools.py` | Agent tools: API spec, HTTP requests, parallel requests, read-only SQL, logs, reset |
| `agent/agent.py` | The agent loop (reason → act → observe), reflection reviewer, bug reports |
| `baseline/test_handwritten.py` | Baseline 1: hand-written pytest suite |
| `baseline/single_prompt.py` | Baseline 2: same LLM, one prompt, no tools or reflection |
| `eval/run_eval.py` | Runs every method on the buggy and clean bank and computes the metrics |
| `tests/test_seeded_bugs.py` | Sanity check that every seeded bug is real (all fail on buggy, all pass on clean) |
| `ui.py` | Streamlit demo for the presentation |

## Seeded bugs

| Bug | Rule | What is wrong |
|---|---|---|
| B1 | R2 No overdraft | Payments skip the balance check |
| B2 | R1 Positive amounts | Negative transfer amounts are accepted |
| B3 | R3 Idempotency | Retried payments with the same key charge twice |
| B4 | R4 Refund limit | Several refunds together can exceed the payment |
| B5 | R5 Atomicity | Failed transfer to a missing account keeps the debit |
| B6 | R6 Concurrency | Race condition on parallel transfers creates money |
| B7 | R7 Conversion | Currency conversion truncates instead of rounding |
| B8 | R8 Audit trail | Deposits are not recorded as transactions |

Switch single bugs on with `BANK_MODE=B1,B6`.

## Evaluation (the numbers for the final report)

```bash
python -m eval.run_eval --methods handwritten        # no API key needed
python -m eval.run_eval --runs 3                     # all methods, 3 runs each
```

It reports, per method:
- **Detection rate**: seeded bugs found out of 8 (on the buggy bank)
- **False alarms**: bug reports on the clean bank
- **Cost and time**: LLM calls, tokens and seconds (in `results/summary.json`)

Methods: `handwritten`, `single_prompt`, `agent`, `agent_no_reflection` (ablation without the reviewer).

## Notes

- SQLite is used instead of PostgreSQL so there is nothing to install or host. The race-condition bug still shows up, because the buggy code reads, waits and writes without a lock.
- Free tiers have rate limits. `LLM_MIN_INTERVAL` in `.env` spaces out calls, and the client retries automatically on HTTP 429.
- **"model not found" error:** copy a current model name from AI Studio (Gemini) or the Groq console into `LLM_MODEL`.
- Stop the codespace when you finish (Codespaces menu → Stop) so you don't use up free hours.

## References

- Yang et al., SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering, NeurIPS 2024
- Wang et al., Software Testing with Large Language Models: Survey, Landscape, and Vision, IEEE TSE 2024
- Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning, NeurIPS 2023
