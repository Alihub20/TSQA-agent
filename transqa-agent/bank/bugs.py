"""Ground truth: the bugs seeded into the mock bank.

The agent never sees this file. Only the evaluation script reads it,
to check which bugs the agent found.
"""
import os

# bug id -> (business rule it violates, description)
SEEDED_BUGS = {
    "B1": ("R2", "Payments skip the balance check, so a payment can overdraw an account."),
    "B2": ("R1", "Transfers only reject amount == 0, so a negative amount reverses the money flow."),
    "B3": ("R3", "The Idempotency-Key header is ignored, so a retried payment charges twice."),
    "B4": ("R4", "Refunds check each refund alone, not the running total, so refunds can exceed the payment."),
    "B5": ("R5", "A transfer to a missing account debits the sender and is not rolled back."),
    "B6": ("R6", "Transfers read the balance, wait, then write it back without a lock: a race condition."),
    "B7": ("R7", "Currency conversion truncates instead of rounding half-up to the nearest minor unit."),
    "B8": ("R8", "Deposits change the balance but write no transaction record."),
}


def active_bugs() -> set[str]:
    """Which bugs are switched on.

    BANK_MODE=buggy  -> all seeded bugs (default)
    BANK_MODE=clean  -> no bugs (used to measure false positives)
    BANK_MODE=B1,B6  -> only the listed bugs
    """
    mode = os.environ.get("BANK_MODE", "buggy").strip()
    if mode == "buggy":
        return set(SEEDED_BUGS)
    if mode == "clean":
        return set()
    return {b.strip() for b in mode.split(",") if b.strip() in SEEDED_BUGS}
