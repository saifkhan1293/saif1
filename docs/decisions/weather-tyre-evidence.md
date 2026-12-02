# Decision record: wet tyres on a `dry` session, and `few_usable_laps`

Recorded 2026-12-02. Ruled by the project owner (option A below). Enforced by `tests/test_session_conditions.py`.

## The defect

`weather.classification` said `dry` for 2026 São Paulo R20, where all 21 drivers opened on intermediates and 41 of 79 stints were wet-weather. The page showed the stored `dry` with nothing beside it. The rule (`rain_episodes_v1`) did what it was written to do:

| Session | Wet stints | Opened wet | Flagged samples | Why the rule says dry |
|---|---|---|---|---|
| 2026 São Paulo R20 | 41 of 79 | 21 of 21 | 7 of 160 | the one in-race flag was isolated, below `MIN_FLAGGED_SAMPLES`; the only sustained episode started 47.7 s after the finish |
| 2026 Bahrain R | 16 of 95 | 9 | 80 of 254 | one 81-minute episode ended 54 minutes before the start, outside `LEAD_IN_S` (30 min) |
| 2026 Canada R | 7 of 55 | 7 | 0 of 160 | the feed recorded no rain at all |

Of 98 `dry` sessions, exactly these 3 used wet-weather tyres; the other 95 used none. Any rule on wet-tyre use therefore separates them with no false positives on this corpus, and for the same reason the corpus cannot choose a threshold: "any wet stint" was kept because it is the rule `/compare` already shipped.

## Rejected: retuning the constants

Re-tuning would turn two sessions green, leave Canada wrong (no constant can classify an input that holds no signal), and weaken the noise rejection that was measured across 111 sessions, after which a clean corpus would hide a known-unfixable case. São Paulo and Bahrain are mistuning; Canada is insufficiency. Three honest flags are better than one silent one.

## The options and the ruling

- **A (chosen).** Serve the tyre evidence at response time beside `weather` on `GET /sessions/{year}/{round}/{type}`, computed from stints by the same code `/compare` uses. No schema bump, no re-ingestion, nothing overwritten.
- B (rejected). Persist it inside the `weather` block: puts a value derived from stints into the stored artifact, which makes the weather block depend on the compounds that other analyses consume next to it.
- C (rejected). Let tyres change `classification`: buries the feed's verdict and breaks "classification answers only: was sustained rain recorded".

## Constraints, each a test

1. **One implementation, two endpoints.** `comparison.conditions_facts` / `conditions_kind` decide it; `/compare`'s caveat and the session endpoint's `conditions` both come from there, and `api/app.py` holds no wet-tyre logic.
2. **Asymmetry.** Tyre evidence may contradict a `dry` verdict. It never asserts or removes one, and never changes `mixed`, `wet` or `unknown`. Wet tyres on a dry track are essentially never a free choice; slicks in light rain are routine.
3. **`weather.classification` does not change**, in the file or in the response. The session response is the file's bytes with exactly one key inserted at the end of the object.
4. **Python decides, the client words it.** Machine enum plus counts; no sentence composed in Python.

## What this cost: the "byte for byte" property

Until this change a session response was the persisted file's bytes, unchanged, and the contract and a test said so. That was a trust property, not a convenience: it meant the API provably did not transform the stored data, which a reader can check in one diff, and it belongs to the same family of claim as the three-layer rule (the data layer is never computed over by a model) and the import boundary.

The ruling put the tyre evidence on that endpoint, which required spending a little of it. The weakest change that satisfies the ruling is what was built: the response is the file plus exactly one additive key (`conditions`), spliced in after the last value rather than re-serialised, so that deleting the key gives back the file's exact bytes. That is tested on every persisted session, and the test fails if a single byte of the file is lost. The strong version was given up on purpose and only to that extent; the alternative that keeps it whole is a separate endpoint, which was not what was ruled.

## `few_usable_laps` (approved with it)

110 of 2248 published primary-policy medians (4.9%) rest on fewer than 10 usable laps, 19 on 1 to 3. At n=2 a median is the mean and at n=3 one traffic lap can be the median, so the stated reason for preferring the median does not hold at small n. It is a caveat, never a suppression: the median stays published. The threshold is the project's one `MIN_COMMON_LAPS` (`saif1/thresholds.py`), not a number invented for this. Zero usable laps remains the existing `not_computable` refusal.

Median stays the headline: over 19,662 within-session driver pairs with at least 10 usable laps, switching to the mean flips the ordering in 1,792 (9.1%), concentrated in wet and mixed races where the mean is least reliable.

## Known limits

- The corpus separates completely, so "any wet stint" versus a percentage is not decided by data.
- 2024 São Paulo S is classified `wet` at coverage 0.504 against a 0.5 threshold with no wet tyres: that label turns on one sample. Recorded, not changed.
- This does not make the classification right in every session. It makes the contradiction visible where the file itself shows it.

## `wet_race_coverage_threshold`, and why it can be null

The client needs the rule's `WET_RACE_COVERAGE` to say why a coverage figure reads `mixed` rather than `wet`, and must not retype it. It is served in `conditions` at response time: it is a code constant, not a measurement of the session, so persisting it would put into every artifact a value that can only ever match the code. It sits in `conditions` and not inside `weather` so the stored object stays untouched and deleting the one inserted key still gives back the file's bytes.

**The guard, which must not be simplified away.** The field is `null` unless the weather is available AND the file's stored `weather.rule` equals the current rule id. The familiar drift is a stored or client copy of a constant going stale; this is the same failure running the other way: a FRESH constant applied to an OLD file. A session classified under `rain_episodes_v1` and explained with a later rule's threshold would give a verdict a reason that did not produce it. Nothing in today's corpus can show this, because every file carries the same rule id: the failure would first appear the day the rule is bumped, which is the day nobody is looking for it. `null` means say nothing about a threshold; no default belongs anywhere downstream.

Two limits on wording: `race_window_coverage` is stored rounded to 3 decimals while the rule compares the unrounded value, so when the printed coverage equals the printed threshold, print the coverage alone and build no comparison. And the threshold explains `mixed` against `wet` only; it never belongs in the explanation of a `dry` verdict, which means no relevant sustained rain, whatever the coverage.
