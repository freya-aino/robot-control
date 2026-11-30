# 0040. A recommended open-question id reserves nothing, so a record that declines to open a question proposes no id

- Date: 2026-11-30
- Tracks: the identifier collision found by the Appendix C mirror pass of
  2026-11-30. Two decision records had each stated an Appendix C question,
  declined to open it, and proposed the id it should receive; both ids were
  assigned to other subjects within a day, and neither question had ever been
  registered. The rule both records relied on was written down nowhere.
- Touches: `AGENT.md`, "Documentation and records" — the ADR-format bullet,
  which now names the `Tracks` line it previously omitted, and a new bullet
  stating the rule. `SPECS.md`'s document-control table, revision row
  `0.10.10-draft`, which records the same change and cites this record. ADRs
  0037 and 0038 carry dated annotations recording what happened to each of
  their proposed ids; their bodies are unchanged. No section of `SPECS.md` is
  edited by this record, no acceptance row is added, renumbered or closed,
  `robot_eval::matrix::ROWS` is untouched, and no `TODO` marker moves.

Status: accepted.

## Context

Two records, both dated 2026-11-29:

- **ADR 0037** stated a question about authentication of the `robot-wire/1`
  command link, declined to open it — "Appendix C is edited by the project
  owner, and the question is a dependency-policy decision, not an
  implementation choice" — and recommended it as **C-38**.
- **ADR 0038** stated a question about whether simulated mismatch evidence
  licenses a simulator correction, declined to open it on the same ground, and
  recommended it as **C-39**. Its own text records the near-miss as it
  happened: "C-01 to C-38 are taken, C-38 having been recommended by ADR 0037
  the same day" — a count of recommendations, not of register rows.

On 2026-11-30 a drift pass registered C-38, C-39 and C-40 for unrelated
subjects. Neither recommendation had been registered, so there was no row to
collide with and nothing refused the assignment. Both questions were then
tracked nowhere: not in Appendix C, and not anywhere a later editor counting
ids would look.

Three facts made this more than a numbering accident.

1. **A checklist verdict already depended on one of them.** ADR 0037 states
   that the honest status of checklist item 13.10, "Restrict command-network
   access and authenticate remote control", is `[~]` *until its question is
   answered*. A recorded verdict resting on an unregistered question is the
   failure the register exists to prevent, and it is why that question was
   registered first, as **C-41**.
2. **The habit had already produced a wrong citation, before it produced a
   collision.** Checklist item 13.10 attributed ADR 0037's question to
   "C-35" — which is the §5.1 item 8 question about making the
   "nothing is in control" state inexpressible, an unrelated subject. The
   mirror pass corrected it to C-41 and recorded the correction rather than
   making it silently. So the proposed id was not merely unreserved; it was
   already being mis-cited while unreserved.
3. **The convention was unwritten.** A search of the project found no ADR
   template, and `AGENT.md`'s ADR-format bullet was the only statement of a
   record's shape anywhere — a bullet that did not mention the `Tracks` line
   on which both records had hung their proposals, and said nothing about
   Appendix C. Appendix C's own preamble describes how an entry is *closed*,
   not how a question arrives. The rule "Appendix C is the owner's to edit, so
   this record recommends and does not open" appears nowhere but in the two
   records that assert it. Two independent reconstructions of the same
   unwritten rule on one day is a predictable accident, not a coincidence.

## Decision

A record that declines to open an Appendix C question **states the question
and proposes no id for it**, and names it in `Tracks` as recommended and
unregistered. The owner assigns the id at registration. The rule is written
into `AGENT.md`'s records section, beside the obligations of the same kind,
together with the other half of the fork it had never stated: a record that
*does* open a question writes the Appendix C row in the same change, as ADRs
0032 and 0033 did.

**The restraint that caused this is correct and is preserved, not relaxed.**
Appendix C remains the owner's to edit. An implementing record that helps
itself to a register row is the larger error, and nothing here licenses one.
What was missing was never the restraint; it was the handoff.

The alternative considered and rejected: register the recommendation itself as
a placeholder row, with an interim position of "recommended by ADR nnnn, not
yet opened". It would have reserved the id, which is the immediate problem,
but at the cost of the restraint — a record would then be writing an Appendix
C row, including an interim position, which is exactly what the owner's rule
forbids and what produces an invented default that later reads as a
requirement. Proposing no id is cheaper and removes the failure mode rather
than managing it: nothing can go stale, because nothing is reserved.

Venue: **`AGENT.md`'s records section**, chosen by the project owner over
Appendix C's preamble, on the ground that a record author must already read
`AGENT.md` for the format and has no reason to be in Appendix C, and that the
sibling obligations — the revision row, the change-control ADR, the
`robot_eval::matrix::ROWS` entry — already live in the same place.

This record deliberately does **not** decide:

- Either of the two questions. ADR 0037's is registered as C-41 and is
  unanswered; ADR 0038's remains unregistered by owner decision and its
  recommended "C-39" is annotated as taken.
- Whether a record may propose a *name* for a question rather than an id.
  Nothing here forbids it and nothing requires it; the collision was caused by
  the identifier, which is the thing that has to be unique.
- Whether the two ids already assigned should be renumbered. They are not:
  this repository treats a C id as stable once cited, which is why C-28's
  removal left a deliberate gap.

## Consequences

What this makes possible: a reader who finds a record declining to open a
question can tell, from the record alone, that the question is unregistered
and that no id is implied, instead of inferring a reservation from a number.
And the register's count of taken ids is again derivable from the register.

What this forbids: proposing a C id from inside a decision record; reading a
proposed id as reserved; and treating a recommendation as a registration,
which is the inference that lost both questions.

What it costs: a record that declines to open a question now hands the owner a
question with no id, so the owner must assign one at registration and the
record's own `Tracks` line will cite an id it did not choose. That is the
intended direction of the dependency.

First implementable unit: none in code. The rule is enforced by review, and
the two existing instances are already annotated. The next record to state a
question it declines to open is the test of it.
