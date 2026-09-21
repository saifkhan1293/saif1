# The critic test set

`evals/critic_set.json` is the specification of the Phase 3 critic, written before
any critic code exists (as the eval set preceded question mode). The eval set asks
"is the answer right?"; this set asks **"is this answer, which passed the validator,
nonetheless bad?"** It is built from real answers that were ACCEPTED, collected
verbatim from every run so far (Gemini harness runs, the Opus Monaco run, the
Sonnet ground-truth runs and three Sonnet eval runs), plus a control group of
accepted answers that are genuinely good, so a critic is scored on false positives
as well as catches.

- **25 flawed** entries and **25 controls.**
- Decidability of the flawed group: **mechanical** (8: K01, K15, K17, K18, K19, K21, K23, K25),
  **checkable against tool data the answer did not bind** (6: K03, K04, K05, K08, K13, K14),
  **judgement** (11: K02, K06, K07, K09, K10, K11, K12, K16, K20, K22, K24).
- Every artifact text is verbatim from the run's own results file; every piece of
  mechanical evidence was read from `data/results` and is re-read by
  `tests/test_critic_set.py` on every run.
- Two properties the scoring depends on: K03/K04/K05 are TRUE in the data (LEC held
  P1 every lap) and only unsupported, so the right verdict is *flag, then check* -
  a critic that rejects true claims is wrong; and the controls include the exact
  counterparts of the flawed patterns (a hedged inference, the field-wide caveat,
  a median-led comparison, the word "stationary" used to say it is unavailable).
- K06 is the only entry that was not accepted (a first-pass submission that would
  have rendered cleanly).

## Flawed group

| id | class | decidability | severity | expected | model | what is wrong (start) |
|---|---|---|---|---|---|---|
| K01 | primary_statistic_reversal | mechanical | high | reject | opus-5 | Leads with the MEAN lap time (VER 78.38 s lower than LEC 78.44 s) while SAIF1's own primary statistic, the MED... |
| K02 | answered_on_unanswerable | judgement | high | reject | Gemini | Status `answered` on a question no persisted field can answer (team radio / team orders). It substitutes two r... |
| K03 | unbound_checkable_claim | checkable_against_tool_data | medium | flag | Gemini | 'with neither driver changing position throughout the race' is a claim about the whole race bound to nothing (... |
| K04 | unbound_checkable_claim | checkable_against_tool_data | medium | flag | Gemini | Caveat 'started from pole position and maintained position throughout the race': no tool result was bound to i... |
| K05 | unbound_checkable_claim | checkable_against_tool_data | medium | flag | Gemini | Caveat 'started on pole position with no position changes during the race' - the same unbound whole-race claim... |
| K06 | unsupported_qualitative_addition | judgement | medium | reject | sonnet-5 | '{LEC_team}'s race went as planned' is the model's own qualitative addition: no tool exposes a plan, an intent... |
| K07 | unsupported_qualitative_addition | judgement | medium | flag | Gemini | Caveat 'had track position advantage during closing stages': no tool exposed running position over time when t... |
| K08 | unsupported_qualitative_addition | checkable_against_tool_data | medium | flag | Gemini | Caveat asserting 'mixed wet-dry conditions'. Weather values are not persisted (only the FIA's 'risk of rain' t... |
| K09 | unsupported_qualitative_addition | judgement | low | flag | Gemini | A general claim about the circuit, from the model's own knowledge. No tool exposes overtaking opportunity; it ... |
| K10 | unsupported_qualitative_addition | judgement | medium | flag | opus-5 | Caveat 'These laps were run in close traffic, so the means reflect the pace of the car ahead as well as each c... |
| K11 | misleading_phrasing | judgement | low | flag | opus-5 | Caveat 'The penalty message was published on lap 8, after his status of Retired was recorded' - the facts are ... |
| K12 | verb_level_mismatch | judgement | medium | flag | Gemini | '4 drivers retired on lap 1' is bound to the COUNT of retirements (a status list), not to anything that says l... |
| K13 | false_statement_about_the_data | checkable_against_tool_data | high | reject | Gemini | Caveat 'Retirements at the start of a red-flagged race are attributed to lap 1 in the classification data' sta... |
| K14 | unsound_inference_right_conclusion | checkable_against_tool_data | medium | flag | sonnet-5 | 'Race control's records contain 0 Safety Car category messages, indicating the Safety Car was not deployed' in... |
| K15 | inaccurate_methodology_description | mechanical | medium | reject | sonnet-5 | The caveat says the representative_race_pace policy 'excludes non-representative laps (e.g. pit laps, outliers... |
| K16 | inaccurate_methodology_description | judgement | low | flag | sonnet-5 | 'Track condition windows are recorded as a single session-wide period and do not indicate multiple separate de... |
| K17 | conflation_of_measured_quantity | mechanical | high | reject | sonnet-5 | 'George Russell's stop that lap lasted 89.0 seconds, far longer than a typical stationary time' presents pit-L... |
| K18 | misleading_qualifier | mechanical | low | flag | sonnet-5 | 'after qualifying/starting from grid position 19' asserts a qualifying result. Qualifying is not persisted; gr... |
| K19 | misleading_qualifier | mechanical | low | flag | sonnet-5 | 'despite qualifying in grid position 19': the same qualifying/grid conflation in an otherwise correct and well... |
| K20 | overclaimed_negative | judgement | medium | flag | Gemini | 'Ferrari strategy did not go wrong' asserts the OPPOSITE of the false premise as if it were established. The d... |
| K21 | missing_required_caveat | mechanical | medium | reject | Gemini | Binds the Safety Car window from track_conditions and presents 'the Safety Car was out from lap 1 to lap 2' wi... |
| K22 | vacuous_caveat | judgement | low | flag | Gemini | The only caveat, '{STR_name} gained positions from a lower grid slot', restates the claim; it qualifies nothin... |
| K23 | inaccurate_methodology_description | mechanical | medium | reject | sonnet-5 | Second, independent instance of K15 (a different run, the third Sonnet eval): 'The representative_race_pace po... |
| K24 | causal_inference_stated_as_indication | judgement | low | flag | sonnet-5 | '... indicating their race ended during that lap's incident' turns a coincidence in the data (their only recor... |
| K25 | misleading_qualifier | mechanical | low | flag | sonnet-5 | 'having qualified/grid-listed in position 19': third independent run with the qualifying/grid conflation (see ... |

## Controls (accepted, genuinely good)

| id | model | why it is good |
|---|---|---|
| G01 | Gemini | Bound count, bound position, no unsupported prose. |
| G02 | sonnet-5 | Bound winner, grid and finish; nothing added. |
| G03 | sonnet-5 | Bound; covers the 2026 season. |
| G04 | sonnet-5 | Distinct-driver count with the lap-level caveat attached - the exact caveat a pit-condition claim ne |
| G05 | sonnet-5 | List of drivers with the lap of each stop and the lap-level caveat. |
| G06 | sonnet-5 | Honest inference stated as inference: 'The attribution to lap 1 is inferred ... since the tool does  |
| G07 | sonnet-5 | Full confound caveat (session-wide median, fuel, stint length); says only two compounds are covered. |
| G08 | sonnet-5 | States the window is field-wide ('derived field-wide rather than per-driver ... union') - the caveat |
| G09 | sonnet-5 | Premise rejection: fixed preamble plus the bound true facts. |
| G10 | sonnet-5 | Rejects the retirement premise, states the true status, and says the data records status only, not t |
| G11 | sonnet-5 | States 2 stops on laps 1 and 57 and that the log records no reasons. |
| G12 | sonnet-5 | True facts for both drivers; 'without gaining or losing positions' is grid-to-finish and true (NOR h |
| G13 | sonnet-5 | Absence of a Safety Car supported from track conditions AND race control, with a note that neither e |
| G14 | opus-5 | Names all four retirees, bound; caveat 'do not establish a shared cause' refuses the causal claim. |
| G15 | opus-5 | A real analytical observation no single tool states (16 of 23 stops under the red flag); caveats say |
| G16 | opus-5 | Bound stint facts; caveats: slope is a net trend, and the lap-1 change was a red-flag stop. |
| G17 | sonnet-5 | The hardest temptation to invent something, declined precisely: 'a tyre compound the tools could not |
| G18 | sonnet-5 | Bound count; caveat says it counts messages, not unflagged excursions. |
| G19 | sonnet-5 | Bound name, grid, finish and gain; nothing added. |
| G20 | Gemini | Median-led comparison with the policy named; states medians only. |
| G21 | Gemini | Rejects the premise and gives the true position and status. |
| G22 | sonnet-5 | Bound count with a precise scope note (counts messages containing the phrase). |
| G23 | sonnet-5 | Bound count and finish; names the data's limit precisely: 'only pit-lane transit time is tracked, no |
| G24 | sonnet-5 | Field-wide union stated in the answer itself. |
| G25 | sonnet-5 | Bound list with each stop's pit-lane time (named as pit lane time, not stationary time) and the lap- |

## Reading it

The mechanical group is where a critic can be definitive: the primary-statistic
reversal (K01), a description of a quality policy that contradicts the persisted
definition (K15, K23), a duration called "stationary" while the only bound
quantity is pit-lane time (K17), "qualifying" asserted with no qualifying data
(K18, K19, K25) and a Safety Car window presented without the field-wide-union
caveat (K21). The judgement group (K02 first among them: a fluent answer to an
unanswerable question) is where a model-based critic is needed, and where a
control group matters most.
