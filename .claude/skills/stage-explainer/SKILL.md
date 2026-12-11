---
name: stage-explainer
description: Snapshot the project as a named stage and write its explainer. Use when the user asks for a stage, a snapshot, an explainer of what has been built, or is about to tag a milestone or hand the PoC to someone.
---

# Stage explainer

The `ce` tool computes the facts. Your job is only the three prose slots, and
every sentence in them must trace back to those facts or to source you read.

1. Run `ce stage "<name>"` (ask for a name only if none is obvious; `v0.1`-style is fine).
2. Read `delta.json` and `EXPLAINER.md` in the stage folder it prints.
3. Read the source of the nodes listed as added or changed, and of anything flagged
   under "What this quietly relies on". Do not describe code you have not read.
4. Replace the empty body of each slot in `EXPLAINER.md`, keeping the markers:
   - `<!-- synth:exists -->`: what the system does now, for someone who has never
     seen it. Three to five sentences. Name the entry points.
   - `<!-- synth:changed -->`: what changed *conceptually* since the previous stage
     (a new capability, a moved responsibility), not a list of edits. The list is
     already below the slot.
   - `<!-- synth:assumes -->`: the assumptions the code makes that nothing checks.
     Use the flagged nodes as leads: what happens when that I/O fails, what the
     swallowed error hides, what an undefended line would let through. State each
     as "assumes X; if not, Y".
5. Tell the user where the explainer and `map.html` are, and repeat the gate line
   from the tool's output. If the gate is blocked, name the unowned functions and
   offer a probe session.

Rules:
- Never edit anything outside the slots. Never change the ledger or config by hand.
- If a fact you want is not in the delta or the source, say it is unknown rather
  than guessing.
- Plain sentences. No praise for the code.
