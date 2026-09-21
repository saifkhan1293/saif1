# The critic: design and measured limits

The critic is the second gate. It reviews an answer or finding that has ALREADY
passed the structural validator; its output is advisory metadata (verdict
`accept` / `revise` / `reject`, with issues and remedies). It never edits the
answer - a revised claim is produced by the answering model.

- **Layer 1** - deterministic, no LLM, free (`src/saif1/critic/layer1.py`):
  primary-statistic reversal, methodology description vs the persisted quality
  policy definitions, stationary vs pit-lane time, "qualifying" vs the race grid,
  missing union / lap-level caveats. Rules are checked against tool data and
  contain nothing taken from the test set (`tests/test_critic_layer1.py`).
- **Layer 2** - Sonnet with read-only tools scoped to the answer's session
  (`layer2.py`). It sees only what survives Layer 1, must quote the answer
  verbatim (a quotation not in the answer is discarded), gets one repair turn,
  and a run that ends without a submission is an error, never an accept.

## Measured limits (evals/critic_set.json: 25 flawed answers, 25 good controls)

| what | result |
|---|---|
| Mechanically decidable flaws (Layer 1) | **8 of 8 caught, 0 of 25 controls flagged by Layer 1** |
| Judgement / checkable flaws (Layer 2), clean | **5 of 12 caught** (42%) |
| Same, including the three entries the prompt was adjusted after seeing (K02, K03, K14) | 7 of 15 |
| Invalid reasoning behind a true conclusion (K14) | **not caught** |
| Good controls flagged by Layer 2 | 1 of 25 (G06, low severity, a wording objection) |
| Cost of the full run | about $2.16 (Sonnet); Layer 1 free |

Notes a reader must not lose:

- The 8 of 8 is on the same 50 entries the checks were written against. The
  no-leakage test shows the rules are general in form; it does not show they
  work on new answers.
- Layer 2's 5 of 12 excludes K10 and K16: Layer 1 flagged both first (correctly -
  each also carries a mechanical flaw, recorded as `additional_flaws` in the
  set), so Layer 2's ability on their judgement flaws is unmeasured.
- The prompt was revised once, after the first pilot, to add three general
  review questions. K02, K03 and K14 were the pilot entries, so their result is
  contaminated; K14 was still missed. K04 and K05 share K03's flaw class.
- Judgement-dependent flaws are missed more often than caught. The critic is a
  safety net for the mechanical class and a partial reviewer for the rest; it
  does not replace the structural guarantees of the validator.
- Not measured: Opus as the Layer 2 model; any held-out set.

## Recorded limits (not built)

- **Future Layer 1 candidate (mechanically decidable):** a position-loss claim
  about a driver whose status is not Finished must say so in the same sentence.
  First instance (2026 Italian GP finding): "Charles Leclerc started from grid
  position 3 but was classified 22 with status Retired after 1 completed lap, the
  race's largest position loss at -19 places." True by the data; the retirement
  is stated, but the framing suggests a driver falling through the field, not a
  car that stopped on lap 1 (the same class as K11).
- **Unsupported qualitative addition, a documented Layer 2 miss (the class the
  critic measures at 5 of 12):** the same run's finding 1 caveat, "the running
  order was reshuffled by neutralisations as well as by on-track passing". The
  data show a red flag on laps 2 to 3, not how it changed the order. Accepted by
  the critic.
- **Fixed in the renderer, not the prompt:** a negative bound value directly
  after a loss word ("losing", "lost", "loss of", "dropped", "fell", "down")
  renders as its magnitude ("losing 6 places"); the audit trail keeps the signed
  value. Found by the critic on the same run ("losing -6 places").
