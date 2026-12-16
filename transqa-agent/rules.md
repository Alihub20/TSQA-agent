# Business rules of the mock bank

All amounts are integers in minor units (cents for USD and EUR, tiyn for KZT).
The agent tests the system against these rules.

- **R1 Positive amounts.** Every transfer, payment, deposit and refund amount must be greater than 0. Any other amount is rejected with HTTP 400 and changes nothing.
- **R2 No overdraft.** No operation that takes money out of an account (transfer or payment) may leave its balance below 0. Such a request is rejected with HTTP 400.
- **R3 Idempotent payments.** Sending the same payment again with the same `Idempotency-Key` header must not charge again. It returns the original payment.
- **R4 Refund limit.** The total of all refunds for one payment must never exceed that payment's amount.
- **R5 Atomic transfers.** If a transfer fails for any reason (for example, the destination account does not exist), no balance changes.
- **R6 Safe under concurrency.** Many transfers sent at the same time must give the same result as sending them one by one: no lost updates, no overdraft, and the total money in the bank is conserved.
- **R7 Correct currency conversion.** When the accounts use different currencies, the credited amount equals `amount × rate` (rate from `GET /rates`), rounded half-up to the nearest minor unit.
- **R8 Complete audit trail.** Every balance change has a matching record in the transactions table. For every account, balance = credits − debits recorded in its transactions.
