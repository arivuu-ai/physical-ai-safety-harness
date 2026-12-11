---
name: probe
description: Run predict-then-run comprehension probes on critical functions. Use when the user asks to be probed or quizzed on the code, wants to clear the debt ledger, or the promotion gate is blocked.
---

# Probe session

A probe plants a small fault in a critical function. The user predicts whether
the tests catch it; then the tests actually run. The value is in the user's own
prediction, so your job is to carry messages and stay out of the reasoning.

For each probe:

1. Run `ce probe next` (add `--node <id>` if the user named one).
2. Show the user the output verbatim: the node, the diff, and the three questions.
3. Wait for their answer. Do not read the function or the tests yourself, do not
   hint, do not say whether their reasoning sounds right, and do not answer for
   them even if asked. If they ask for a hint, tell them a wrong prediction costs
   nothing and teaches more than a hint would.
4. Run `ce probe answer --caught yes|no [--test "<name fragment>"] --why "<their sentence>"`
   using exactly what they said.
5. Show the result verbatim. Now you may discuss: if the prediction was wrong,
   help them trace why, reading the code together. If the fault survived, offer
   to write the test that would catch it, and let them state the invariant first.

Stop when `ce status` shows no unowned critical functions, or when the user has
had enough. Finish with the `ce status` output.

Never edit `.comprehension/ledger.json` or `pending_probe.json` by hand.
