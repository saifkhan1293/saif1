# SAIF1 Agent Tool Surface — Specification

Phase 2, Milestone 1. This document specifies every tool the future SAIF1
Analyst Agent may call. It contains no agent, no LLM, no framework choice -
see `src/saif1/agent/tools.py` for the framework-neutral implementation this
document describes.

**Every tool is a thin wrapper over an existing, already-tested function.**
No new analysis logic was written for this milestone. Where a useful tool
would require new analysis, it is listed under **Gaps** at the end instead
of being built.

**Every tool reads persisted JSON only** (via `saif1.aggregation`), never a
live FastF1 load. This is deliberate and load-bearing: an agent calling these
tools must never transitively require `fastf1` to be installed, for the same
reason `aggregation.py` doesn't (see that module's docstring). No tool in
this surface needs a live load, so none is proposed.

## Identifying a session

Every session-level tool identifies a session by `(year, round_number,
session_type)` - **not** by event name. This is a deliberate consequence of
the project's own history: `resolve_event()` exists because event names are
genuinely ambiguous in real F1 data (see the 2024 "United States Grand Prix"/
"Qatar Grand Prix" cases). Persisted files are already keyed by round number,
which is unambiguous by construction. `list_available_sessions` is how an
agent discovers the round-number/event-name mapping before calling anything
else - it should always be the first tool call for a new season.

## The tool list

Confirmed from the candidate surface with one structural change and one
addition, both explained below.

| Tool | Reads | Backed by |
|---|---|---|
| `list_available_sessions` | persisted | directory listing + `session` block of each file |
| `get_session_summary` | persisted | `session`, `drivers`, `track_conditions`, `position_changes` fields |
| `get_race_pace` | persisted | `race_pace.{policy}` field |
| `get_stints` | persisted | `stints` field |
| `get_tyre_degradation` | persisted | `tyre_degradation` field |
| `get_compound_performance` | persisted | `compound_performance` field |
| `get_pit_stops` | persisted | `pit_stops` field |
| `get_lap_exclusions` | persisted | `lap_exclusions` field |
| `get_teammate_head_to_head` | persisted | `aggregation.teammate_pace_head_to_head` |
| `get_notable_candidates` | persisted | fixed-rule categorical facts (Milestone 2) |
| `get_race_control_messages` | persisted | `race_control_messages` field (Milestone 3) |
| `get_position_progression` | persisted | `position_progression` field (Milestone 3) |
| `get_pit_stop_conditions` | persisted | `analysis.pit_context` over `pit_stops` + `lap_exclusions` (Milestone 3) |

All of them read persisted JSON only. None needs a live FastF1 load, so the
"different risk class" question the milestone asked about doesn't arise for
this surface.

### Change from the candidate list: optional `driver` filter, not separate tools

The candidate surface grouped "stints / tyre degradation / compound
performance" and "pit stops / position changes" ambiguously - as one tool
each, or several. Implemented as separate, single-purpose tools (one per data
category - `get_stints`, `get_tyre_degradation`, `get_compound_performance`,
`get_pit_stops` are four tools, not one), matching standard tool-design
practice (a tool does one well-defined thing). `position_changes` is folded
into `get_session_summary` as the candidate list itself suggested.

Where a data category is naturally per-driver (`get_race_pace`, `get_stints`,
`get_tyre_degradation`, `get_pit_stops`), each takes an **optional**
`driver` parameter: omitted, it returns every driver's data for the session;
given, it returns just that driver's - `status="no_data"` if the driver has
no entry (see Refusal Contract). `compound_performance` has no `driver`
parameter - it's inherently session-wide, not per-driver.

### Addition not on the candidate list: none built, one considered and rejected for now

Considered adding a cross-season search tool (e.g. "find every wet race in a
season") while drafting this. Rejected for this milestone - not because it
needs new analysis (it doesn't; it would iterate `list_available_sessions`
and filter each session's `compound_performance` for INTERMEDIATE/WET, the
same shape as `teammate_pace_head_to_head`'s own iteration), but because it
wasn't on the confirmed candidate list and the instruction was to confirm or
argue against that list, not freely expand it. Flagging it here rather than
building it silently: worth adding later if a real question needs it.

## Tool specifications

Every tool validates `session_type` against `saif1.config.VALID_SESSION_TYPES`
and raises `ValueError` for anything else - see Refusal Contract for why this
is a raise, not a `no_data` result.

---

### `list_available_sessions(year, session_type=None)`

**Purpose**: Discover what's actually persisted for a season, before asking
about any of it by round number.

**Inputs**:
- `year: int` - required.
- `session_type: str | None` - optional. One of
  `saif1.config.VALID_SESSION_TYPES` if given; omitted means "every session
  type."

**Returns**: `ToolResult(status="ok", data=[{"year", "round_number",
"event_name", "session_type"}, ...])`, sorted by round number then session
type. Always `status="ok"` - an empty list for a season with nothing
persisted is itself the complete, correct answer (there is no more specific
single thing being asked about for this tool to be "missing").

**Refusal behavior**: Never `no_data`. Invalid `session_type` raises
`ValueError`.

**Backed by**: `saif1.aggregation.load_season_index`, called once per
session type being searched.

---

### `get_session_summary(year, round_number, session_type)`

**Purpose**: Roster, classification, and track conditions for one session -
the entry point for anything else about that session.

**Inputs**: `year: int`, `round_number: int`, `session_type: str`, all
required.

**Returns** (`status="ok"`): `{"session": {...}, "drivers": [...],
"track_conditions": [...], "position_changes": [...]}` - the corresponding
top-level fields of the persisted result, unchanged.

**Refusal behavior**: `status="no_data", reason="session_not_persisted"` if
no file matches `(year, round_number, session_type)`.

**Backed by**: reading the matching persisted result directly (via
`load_season_index` + filtering by `round_number`).

---

### `get_race_pace(year, round_number, session_type, policy="representative_race_pace", driver=None)`

**Purpose**: Race pace for one or every driver in a session, under an
explicitly-named policy.

**Inputs**: `year`, `round_number`, `session_type` required. `policy: str`,
must be `"representative_race_pace"` or `"green_flag_pace"` - **not**
validated silently; an unrecognized value raises. Defaults to
`"representative_race_pace"` per the project's own framing (see README "Data
quality & assumptions"): it's the answer, `green_flag_pace` is the
sensitivity check, and a tool defaulting to the check would invert that.
`driver: str | None` optional.

**Returns** (`status="ok"`): the matching `race_pace.{policy}` list (all
drivers) or single entry (one driver) - unchanged from the persisted shape,
including `usable_laps`/`median_lap_time_s` etc. A driver with
`usable_laps=0` and `median_lap_time_s=None` is a **real, valid `ok` answer**
(they raced but had no usable pace data that session, e.g. a first-lap
retirement) - not `no_data`. See Refusal Contract for why this distinction
matters.

**Refusal behavior**: `no_data/session_not_persisted` if the session isn't
persisted. If a `driver` was given and has no entry in that policy's list:
`no_data/driver_not_in_session` (not on this session's roster at all) or
`no_data/driver_did_not_run` (on the roster, `laps_recorded=0` - see the
Gasly example in the Refusal Contract). Invalid `policy` raises
`ValueError`.

**Backed by**: `race_pace.representative_race_pace` /
`race_pace.green_flag_pace` fields, produced by
`pace.calculate_race_pace`/`pace.calculate_green_flag_pace` at persistence
time.

---

### `get_stints(year, round_number, session_type, driver=None)`

**Purpose**: Tyre stint history for one or every driver.

**Inputs**: `year`, `round_number`, `session_type` required, `driver`
optional.

**Returns** (`status="ok"`): matching entries from the persisted `stints`
list. **`lap_times_s` (every lap time of the stint) is included only when
`driver` is given**; the session-wide list omits it. A live run showed the
model calls the unfiltered form whatever the description says, and each such
call was 16-17 KB (over half of a round's tool payload) - so the affordance
was changed at the source rather than by wording. The single-driver response
is unchanged. Measured on real persisted data, the unfiltered payload went:
Canada 2023 R8 17,245 B -> 5,898 B; British GP 2024 R12 16,244 B -> 7,285 B;
Monaco 2024 R8 15,193 B -> 4,728 B; Bahrain 2024 R1 16,994 B -> 6,945 B
(55-69% smaller).

**Refusal behavior**: `no_data/session_not_persisted`. If `driver` was given
and matches zero stints: `no_data/driver_not_in_session` or
`no_data/driver_did_not_run` depending on which applies (see Refusal
Contract) - **not** automatically `no_data` just because the list is empty:
a driver who ran but genuinely has zero entries for this category returns
`status="ok", data=[]` instead (see the Sargeant pit-stops example in the
Refusal Contract - the same rule applies here).

**Backed by**: `stints` field (`analysis.stints.extract_stints` at
persistence time).

---

### `get_tyre_degradation(year, round_number, session_type, driver=None)`

**Purpose**: Per-stint degradation slope for one or every driver.

**Inputs/Returns/Refusal**: same shape as `get_stints`, over the persisted
`tyre_degradation` field.

**Backed by**: `tyre_degradation` field (`analysis.tyres.stint_degradation`
at persistence time). Note this is a **net** trend (tyre wear confounded
with fuel burn-off), not pure degradation - see the README; this tool
doesn't change that, it just surfaces the number as computed.

---

### `get_compound_performance(year, round_number, session_type)`

**Purpose**: Session-wide median pace per tyre compound.

**Inputs**: `year`, `round_number`, `session_type` required. No `driver`
parameter - inherently session-wide.

**Returns** (`status="ok"`): the persisted `compound_performance` list,
unchanged - real, physical compounds only, already excludes
`UNKNOWN`/`TEST-UNKNOWN`/unrecognized values (see README). A compound
nobody ran that session simply doesn't appear in the list; this is `ok`
with a shorter list, not `no_data` for that compound - there's no
per-compound query here to refuse.

**Refusal behavior**: `no_data/session_not_persisted` only.

**Backed by**: `compound_performance` field
(`analysis.tyres.compound_performance` at persistence time).

---

### `get_pit_stops(year, round_number, session_type, driver=None)`

**Purpose**: Pit stops for one or every driver.

**Inputs/Returns/Refusal**: same shape as `get_stints`. A driver who ran but
made zero pit stops - the real, verified example: Sargeant, Canadian GP
2024 round 9, `laps_recorded=24`, retired before ever pitting - returns
`status="ok", data=[]`, not `no_data`. See Refusal Contract for exactly how
this is distinguished from `driver_not_in_session`/`driver_did_not_run`.

**Backed by**: `pit_stops` field (`analysis.strategy.extract_pit_stops` at
persistence time).

---

### `get_lap_exclusions(year, round_number, session_type, driver)`

**Purpose**: Full exclusion accounting (all three quality policies,
multi-label per-lap detail) for one specific driver.

**Inputs**: `year`, `round_number`, `session_type`, `driver` - **all
required**, unlike the other per-driver tools. This tool is only meaningful
for one driver at a time (matches the candidate surface's own phrasing,
"for a driver in a session").

**Returns** (`status="ok"`): the matching entry from the persisted
`lap_exclusions` list - `laps_recorded`, `excluded_laps_detail`, and all
three policies' retained/excluded counts, unchanged. **This tool has no
`driver_did_not_run` case** - unlike every other per-driver tool: a
did-not-start driver already has a real `lap_exclusions` entry
(`laps_recorded: 0`), so their result is `status="ok"`, not a refusal
(verified: Gasly, British GP 2024 round 12, returns `ok` with
`laps_recorded: 0` here, even though the same driver/session is
`no_data/driver_did_not_run` from `get_race_pace`).

**Refusal behavior**: `no_data/session_not_persisted`, or
`no_data/driver_not_in_session` if `driver` isn't on the session's roster
at all.

**Backed by**: `lap_exclusions` field
(`analysis.quality.summarize_exclusions_by_policy` at persistence time).

---

### `get_teammate_head_to_head(year, session_type="R")`

**Purpose**: Season-long teammate pace comparison - the one cross-session
tool in this surface.

**Inputs**: `year: int` required. `session_type: str`, defaults to `"R"`
(Race) since that's the only session type this has been validated against
- see README "Data quality & assumptions" on why Sprint/Race shouldn't be
pooled by default.

**Returns** (`status="ok"`): the full list of pairings from
`teammate_pace_head_to_head`, unchanged - including `median_gap_s` etc. and
the emergent mid-season-substitution behavior documented in
`aggregation.py`. **Every caller of this tool must be given the
track-position/strategy confound caveat alongside any result presented from
it** - see README "Data quality & assumptions" and the Phase 3 roadmap note;
this specification does not repeat the caveat text itself since the
canonical wording already lives there and should not drift into a second
copy.

**Refusal behavior**: `no_data/season_not_persisted` if
`list_available_sessions` would show zero sessions for `(year,
session_type)`. Otherwise always `status="ok"`, even if the resulting
pairing list happens to be empty (a genuinely unusual case, not treated
differently from the general rule that a real empty list is `ok`).

**Backed by**: `aggregation.load_season_index` +
`aggregation.teammate_pace_head_to_head`, unchanged.

---

### `get_notable_candidates(year, round_number, session_type)`

**Added in Milestone 2**, after a live agent run showed the tool surface
gives no way to point an agent at what's unusual about a session - finding
it depended entirely on the model happening to look, and on a free-tier
model it usually didn't (see the Milestone 2 report). This tool adds no new
analysis: every category is read directly from an already-persisted field,
using a fixed rule, never an invented threshold.

**Purpose**: a structured list of categorical facts worth investigating
further - candidates to check, not conclusions. A caller is still expected
to verify each one against the other tools before making a claim about it,
and finding nothing here is a legitimate outcome.

**Inputs**: `year: int`, `round_number: int`, `session_type: str`, all
required - same identification scheme as every other per-session tool.

**Returns** (`status="ok"`, always, once the session is found):
```
{
  "did_not_start": [{"driver", "full_name", "grid_position"}, ...],
  "zero_usable_laps": [{"driver", "excluded_laps_detail"}, ...],
  "unrecognized_compound_by_driver": {driver: [lap_number, ...], ...},
  "severe_track_conditions": [{"condition", "code", "start_lap", "end_lap"}, ...],
  "retirements": [{"driver", "full_name", "status"}, ...],
  "largest_position_gain": {"driver", "start_position", "finish_position", "positions_gained", "status"} | null,
  "largest_position_loss": (same shape) | null
}
```

Fixed rule per category, no exceptions:
- `did_not_start`: `drivers[].status == "Did not start"`.
- `zero_usable_laps`: `race_pace.representative_race_pace[].usable_laps == 0`,
  joined with that driver's `lap_exclusions[].excluded_laps_detail` for
  context. Distinct from `did_not_start` - a driver here genuinely started
  and is classified (e.g. "Retired"), just recorded no usable pace data.
- `unrecognized_compound_by_driver`: `unrecognized_compound_laps.by_driver`,
  unchanged (already excludes drivers with zero such laps).
- `severe_track_conditions`: `track_conditions` entries whose `condition`
  is `safety_car`, `virtual_safety_car`, or `red_flag` - **not**
  `yellow_flag`, which is routine and frequent enough that including it
  would defeat the purpose of a "notable" list.
- `retirements`: `drivers[].status` not in `{"Finished", "Lapped"}` - this
  necessarily overlaps with `did_not_start` (a DNS driver appears in both),
  since a DNS is also, definitionally, not a finish.
- `largest_position_gain` / `largest_position_loss`: the single
  `position_changes[]` entry with the max/min `positions_gained` (entries
  with a `null` value, if any, are excluded from the comparison, not
  treated as zero). `null` if no entry has a non-null value at all.

**Refusal behavior**: `no_data/session_not_persisted` if the session isn't
persisted. Otherwise always `status="ok"` - every category may legitimately
be an empty list (or `null` for the two position-change fields), and that is
a real, complete answer, not a refusal.

**Backed by**: `drivers[]`, `race_pace.representative_race_pace[]`,
`lap_exclusions[]`, `unrecognized_compound_laps`, `track_conditions`,
`position_changes[]` - all already-persisted fields, read directly, with no
new calculation.

---

### `get_race_control_messages(year, round_number, session_type, driver=None, category=None, start_lap=None, end_lap=None, text_contains=None, include_routine=False)`

**Added in Milestone 3.** The FIA's own text - penalties, investigations,
deleted laps, incidents, flags, Safety Car and DRS status - verbatim. It
answers a class of "why" questions directly (the stewards' own words) and
says what happened, never why a driver did it.

**Returns** (`status="ok"`): ONE object, not a bare list -
```
{
  "messages": [{"time", "lap", "category", "message", "flag", "scope",
                "sector", "status", "racing_number", "drivers"}, ...],
  "scope": "notable_only" | "everything_in_scope",
  "omitted": {"count": int, "by_category": {category: int}, "by_flag": {flag: int}}
}
```
Fields as FastF1 provides them, checked against all 2679 messages in the 33
persisted sessions: `category` is one of `Flag` (1402), `Other` (1130), `Drs`
(83), `SafetyCar` (57), `CarEvent` (7); `flag` one of BLUE, CLEAR, DOUBLE
YELLOW, YELLOW, GREEN, CHEQUERED, BLACK AND WHITE, RED, or null; `scope`
Track/Sector/Driver or null; `status` (DISABLED, ENABLED, DEPLOYED, IN THIS
LAP, ENDING, THROUGH THE PIT LANE) or null; `lap` an integer, null for one
message in the whole set; `racing_number` a string, null for 1862 messages.
`drivers` is derived (see README): the structured number plus roster codes
written in the text.

**Session-wide reads return the notable messages; the rest is counted, never
hidden.** An unfiltered call returns the *notable* messages - the
`SafetyCar`/`CarEvent` categories, the RED/CHEQUERED/BLACK AND WHITE flags, and
any text naming a penalty, an investigation or incident and its outcome, a
deleted lap, a warning, a restart or a resumption
(`analysis.race_control.is_notable_message`, one fixed rule) - and `omitted`
gives the count of everything else by category and by flag: blue flags (788 of
the 2679 messages), sector yellow/double-yellow/clear flags, DRS, green lights,
housekeeping text. Any filter (`driver`, `category`, `start_lap`, `end_lap`)
returns every message in scope unabridged (`scope="everything_in_scope"`,
`omitted.count == 0`), and `include_routine=True` forces the full session-wide
list. The first design only left out blue flags and averaged 13.6 KB (26.7 KB
peak); this one averages 7.9 KB (18.6 KB peak) against 19.4 KB (44.5 KB) for
everything, with nothing removed from the data.

**Filters.** All five filters are unabridged reads (above). `text_contains` (Milestone 4 review) is a case-insensitive substring over the message text - `"time penalty"`, `"deleted"`, `"investigation"` - and combines with the others; it exists so that the tool can return exactly the set a question is about and a filterless count of `["messages"]` IS the answer (the derived-value ops stay closed: no `where`, no distinct). It must be a non-empty string (`ValueError` otherwise). `driver` matches the `drivers` field. `category` must be one of
the five above (anything else raises `ValueError` - a caller error, and a
typo returning an empty list would read as "nothing happened"). `start_lap`/
`end_lap` are inclusive and exclude a message with no lap number.

**Refusals.** `session_not_persisted`; `driver_not_in_session` for a code not
on the roster. A rostered driver with no matching message is `ok` with an
empty list ("the FIA said nothing about him" is an answer) - including a
driver who did not start.

**Two things a caller must not overread.** `lap` is FastF1's lap counter when
the message was issued, not the lap the event was about (a message about lap
58 can carry lap 59). And a message count is not an event count: the 2023
Australian GP has four `RED FLAG` messages for three stoppages plus one after
the chequered flag.

---

### `get_position_progression(year, round_number, session_type, driver=None)`

**Added in Milestone 3.** Lap-by-lap running position - the shape of question
users actually ask ("when did Sainz lose places?").

**Returns** (`status="ok"`), two deliberately different shapes, stated in the
tool description:
- **without `driver`**: a flat list, one compact record per driver -
  `{"driver", "first_lap", "positions"}`, `positions[i]` being the position on
  lap `first_lap + i` (an integer or null). About 4.5 KB on average, 6 KB at
  most for a whole race.
- **with `driver`**: ONE object `{"driver", "laps": [{"lap", "position"}, ...]}`.
  Every value carries its own lap number, so a cited value never depends on
  the reader offsetting an array index (the traceability check records paths).
  The same lesson as `get_stints`, where the lap-by-lap detail is only
  returned when a driver is named.

**Refusals**: `session_not_persisted`; a rostered driver with no laps at all
(did not start) is `driver_did_not_run`, a code not on the roster
`driver_not_in_session` - the `get_race_pace` split.

`position` is FastF1's per-lap value, not a derived "places lost" - the
tool does not compute changes; that would be new analysis.

---

### `get_pit_stop_conditions(year, round_number, session_type, driver=None, condition=None)`

**Added in Milestone 3.** Each pit stop with the track conditions on its
in-lap and out-lap: "pitted under the Safety Car" versus "pitted under green",
the most explanatory single fact in F1 strategy and, until now, invisible.

**Returns** (Milestone 4 review: an object, no longer a bare list):
```
{"stops": [ {the get_pit_stops fields, conditions_on_in_lap, conditions_on_out_lap,
             neutralisation_on_in_lap}, ... ],
 "drivers": [distinct driver codes among those stops, first-appearance order]}
```
`conditions_on_*` are lists drawn from `red_flag`, `safety_car`,
`virtual_safety_car`, `yellow_flag` (`[]` means none of them - a green lap -
and `null` means unknown); `neutralisation_on_in_lap` is `red_flag` >
`safety_car` > `virtual_safety_car`, else `none` (`unknown` if there is no lap
entry). Same driver filter and refusals as `get_pit_stops`.

**`condition` narrows `stops` to exactly the stops a question is about**:
`red_flag`, `safety_car`, `virtual_safety_car` (each matches
`neutralisation_on_in_lap`, so a red-flag lap that also carried the Safety Car
is a red-flag stop) or `green` (an in-lap carrying none of red flag, Safety
Car, VSC or yellow flag). Anything else is a `ValueError`. **`drivers` is the
distinct set, computed in Python**, so "how many drivers pitted under the
Safety Car" is a count of `["drivers"]` with `condition="safety_car"`, "which
drivers" a list over it, and "how many stops" a count of `["stops"]` - with no
distinct op in the validator.

**Design: computed, not persisted.** Both inputs are already persisted and the
join is a pure function of them (`analysis/pit_context.py`). Persisting the
output would add a second copy that could drift from its sources, cost
about 0.14 MB across 33 files (measured for the three added fields over all 1018 stops), and force a regeneration for any change to the
definition; computing it costs microseconds. It lives in the analysis layer
and imports nothing from FastF1, so the tool surface can use it.

**Which inputs, and why not `track_conditions`.** `track_conditions` is a
union across the whole field ("the Safety Car was out somewhere on lap 24"),
which does not mean *this driver's* lap 24 was run under it. The per-driver,
per-lap, multi-label record is `lap_exclusions[].excluded_laps_detail`, and a
pit in-lap is always an excluded lap (reason `pit_in`), so every stop has an
entry - verified for all 1018 real stops, with `unknown` (never green) as the
fallback if one is ever missing.

**Lap-level, not moment-level.** A condition on the in-lap says it was present
at some point on that lap. A driver who pitted just before the Safety Car came
out later in the same lap is reported as pitting on a lap with `safety_car`.
Timing pit entry against the exact deployment needs data this layer does not
persist.

**Real-data behaviour worth knowing.** Monaco 2024: 16 of 23 stops are lap-1
stops under the red flag (`pit_lane_time_s` of about 2390 s - the stoppage, not
a stop). The 2024 Miami Sprint: 37 of 38 stops were under the Safety Car (laps
1-3).

---

## The refusal contract

The most important part of this specification. Every tool above follows it
exactly - this section states the rule once rather than repeating it nine
times.

### Three structurally distinct outcomes

1. **A real answer, `status="ok"`.** This includes:
   - A populated list or dict - the normal case.
   - **A genuinely empty list** - e.g. a session with zero pit stops. This
     is not missing data; it's the correct, complete answer to "what pit
     stops happened," and it happened to be none. Never conflated with
     `no_data`.
   - **A real zero or `None` inside an otherwise-populated result** - e.g. a
     driver's `usable_laps=0, median_lap_time_s=None` in `get_race_pace`
     when they raced but had no usable pace data. The driver *exists* and
     the tool found their entry; the entry's own fields already say "zero"
     honestly. This is `ok`, not `no_data` - the persisted schema already
     makes this distinction (see `saif1.persistence`'s design), and this
     tool layer preserves it rather than collapsing it.

2. **No answer exists, `status="no_data"`.** The query was well-formed, but
   there is nothing to return - a session was never persisted, a driver
   code doesn't produce any entry in the data being asked about. `data` is
   always `None`. `reason` is always one of a fixed, small set of codes,
   never a free-text message:
   - `"session_not_persisted"` - no file matches the requested
     `(year, round_number, session_type)`.
   - `"season_not_persisted"` - no files match `(year, session_type)` at
     all (used by the one tool, `get_teammate_head_to_head`, that operates
     at season grain rather than session grain).
   - `"driver_not_in_session"` - the driver code does not appear in this
     session's roster at all (wrong code, or wrong session).
   - `"driver_did_not_run"` - the driver **is** on the roster, but
     `laps_recorded == 0` for them in `lap_exclusions` - they were entered
     for the session but never completed a lap (e.g. a genuine
     did-not-start).

   These two were originally one code (`driver_not_found`), collapsed on
   the reasoning that both mean "nothing here for this driver" to a
   caller. That reasoning didn't survive contact with a real case: British
   GP 2024 round 12, Gasly (`GAS`) is on the grid in **P19** with
   classification status **"Did not start"** - a real, reportable fact
   ("Gasly qualified P19 and did not start" is a legitimate sentence in a
   race report), not an absence. Under the collapsed code,
   `get_race_pace(2024, 12, "R", driver="GAS")` and the same call with
   `driver="ZZZ"` (not a driver at all) returned byte-identical results.
   The persisted schema itself already distinguishes this correctly
   (`drivers[]` carries Gasly with `status: "Did not start"`,
   `lap_exclusions` carries him with `laps_recorded: 0`) - collapsing the
   two at the tool boundary lost information the data underneath already
   had, at exactly the point an LLM starts consuming it. Split for real,
   not just renamed: `_classify_driver()` in `tools.py` checks roster
   membership first, then `laps_recorded`, so the two codes are never
   conflated regardless of which tool is asking.

   A related, correctly-`ok` case worth distinguishing from both: a driver
   who **did** run can have a genuinely empty result for one specific
   category without either code applying - e.g. Sargeant (`SAR`), Canadian
   GP 2024 round 9, `laps_recorded=24` (retired mid-race) but zero
   `pit_stops` (never made one before retiring). `get_pit_stops(2024, 9,
   "R", driver="SAR")` returns `status="ok", data=[]` - he ran, this
   category is just empty for him, which is case 1 above, not this one.

3. **Invalid input - a raised exception, not a `ToolResult` at all.** An
   unrecognized `session_type` or `policy` is a caller contract violation
   (the tool was called wrong), not a legitimate business "no answer" -
   raises `ValueError` immediately. `MethodologyMismatchError` (from
   `load_season_index`, if persisted files somehow span incompatible
   methodology versions) also propagates uncaught for the same reason: it's
   a real data-integrity problem, not something a tool should silently
   narrate around.

### Absolute rules

- **No tool returns prose.** Every value is structured data - a dict, a
  list, a fixed reason code. The agent writes sentences from this data; no
  tool writes a sentence for it.
- **No tool invents, estimates, or defaults a missing value.** Every number
  returned is read directly from a persisted field that
  `saif1.persistence`/`saif1.aggregation` already computed deterministically.
  If a tool doesn't have a real value, it returns `no_data` with a reason,
  never a placeholder, a zero standing in for "unknown," or a guess.

## Known limitation of this tool surface: exactly one cross-session tool

`get_teammate_head_to_head` is the only cross-session tool in this surface.
Every other tool answers a question about one session in isolation. This
means the agent has no way to establish that something is *unusual for the
season* except within a teammate comparison - it cannot ask "is this
degradation slope typical for this driver?", "was this pit stop slow
relative to the rest of the field that race, or the season?", or "is this
pace gap larger than normal for this pairing?" for anything outside
`get_teammate_head_to_head` itself, because nothing else exposes a
season-level baseline to compare a single-session number against.

This is a correct, deliberate scope decision for Milestone 1, not a gap to
fill now - stated here explicitly so Milestone 2 is scoped against a known
boundary instead of discovering it mid-build. If a future milestone adds
more cross-session tools, this note should be removed or narrowed rather
than silently going stale.

## Known limitation of the Milestone 2 traceability check: exact-argument citation

`agent/investigator.py`'s `_find_matching_call` requires a finding's cited
`tool_calls` entry to match a call actually made by **tool name AND exact
arguments** - not just "this tool was called at some point with data that
happens to include this value". A model that calls `get_race_pace` with no
`driver` filter (getting every driver's pace back in one list) and then reads
VER's row out of that list cannot cite `{"tool": "get_race_pace",
"arguments": {"driver": "VER", ...}}`, because that exact call was never
made - only the unfiltered one was. The finding would be rejected even
though the number is real and came from a real call, just not the specific
call shape cited.

This is the correct default for now: loosening it (e.g. matching on tool
name plus "arguments is a subset of some call's arguments") would let a
finding claim a narrower, more specific-sounding call than what actually
ran, which is its own kind of misrepresentation. Left strict deliberately,
recorded here rather than pre-emptively fixed, because how often the model
actually hits this - filtering client-side against an unfiltered call
instead of just calling the tool with the filter it needs - is an empirical
question the live ground-truth runs will answer. Revisit only if real runs
show this rejecting findings that were otherwise sound, not in the abstract.

## Claim templates: every number and every name in a finding is a bound slot

A finding's `claim` is a `claim_template` - a sentence with named slots,
`"{retirement_count} drivers retired on lap {first_lap}"` - and each entry of
`caveats` is a template too. Slots are the labels of that same finding's
validated `supporting_values` / `derived_values`; the sentence is rendered
deterministically from them, and an accepted finding carries both the
rendered text (`claim`, `caveats`) and the templates. Every number and name
in the output is therefore tied to a label, a tool call and a path, and can
be shown as a citation.

Rules (`_bind_template` in `agent/investigator.py`), all absolute:

- Slots are `{label}` or `{label:.Nf}` only. An unknown slot, a label defined
  in both fields, and a malformed brace are rejected with a specific reason.
- **Numbers.** A digit, a number-word (zero, one..twenty, and the absence words "none" and "no" - added after a live run's unbound "led zero laps"; an absence is a count of zero and must be bound like any count) or an ordinal
  (first..twentieth) typed into template text is rejected as unbound. There are no exemptions - not the year, not the
  round number, not lap numbers. The session's year and round number are
  system slots, `{year}` and `{round_number}`, bound by the harness; a model
  that defines those labels itself is rejected.
- **Names.** Any driver code, driver full name, name part (>= 4 letters) or
  team name of THAT session typed into template text is rejected, with the
  identifier named. The lexicon is the session's own `drivers[]` roster from
  the source result file - exact, no heuristics. Driver codes match
  case-sensitively, whole word ("PER" is Perez; "per lap" is English);
  names and teams match whole-word after ASCII folding; an all-caps team
  ("RB") is treated like a code. Name parts are an extension beyond the
  literal list (code / full name / team) because surnames are what a model
  actually writes.
- **Literals carry an explicit path.** A `supporting_values` entry is
  `{value, of, path}`: the model names the cited call (`of`, omittable only
  when the finding cites exactly one call) and the exact path into its data
  (dict keys and integer indices), and the validator checks the result at that
  path equals the value. The validator never searches for a value and there is
  no fallback to searching - a first-match search recorded "RUS_grid = 1" as
  sourced from Hamilton's row, a confident, inspectable, wrong citation. The
  recorded path is therefore exact by construction.
- **Binding names and lists.** A string in `supporting_values` is bound the
  same way ("Pierre Gasly" at `["drivers", 19, "full_name"]`). Every bound
  driver/team string must be accompanied by at least one non-name literal
  whose path shares its parent (the same row of the same call): sibling
  binding is a plain comparison of two explicit paths. The name's record
  carries the sibling and the scalar fields of its whole row (the citation
  a frontend shows). For several names at once, the derived op `list` plucks
  `field` from the list at `path` and the model's claimed list must equal it
  exactly, in the source list's own order; it renders as "A", "A and B" or
  "A, B and C". `list` is the only op added to count/min/max.
- **Min/max beside a name.** If a finding binds a driver identifier and a
  min/max derived value, that value must also be a scalar field of that
  driver's own row (any dict in a cited result whose `driver` is his code -
  for a position change, his own `position_changes` entry). "-18" as the
  session minimum labelled as Russell's is rejected unless it is in Russell's
  row. count and list are exempt. With several drivers bound the value need
  appear in only one of their rows, so which of them the sentence attributes
  it to is not something structure can see.

Known limits that remain:

- Only digits, the words zero..twenty, "none", "no" and the ordinals first..twentieth are
  detected ("twenty-one", "a dozen", "half" are not). Only THIS session's roster is
  the name lexicon - a driver from another session, or any non-driver proper
  noun (a circuit, a person), is not detected.
- Slots bind a label to a value, but nothing checks that the surrounding words
  describe that value truthfully ("{gap:.1f}s slower" for a gap that means
  faster).
- **Templates verify that a claim's facts are true, not that a caveat is worth
  reading.** A caveat like "retirement_count_applies_to_session_R", or filler
  that restates nothing, passes: it has no unbound number or name. Whether a
  caveat is substantive is the Phase 3 critic's job, not this validator's.

## What the validator guarantees, and what it does not

**Guaranteed structurally** (a finding that violates any of these is dropped):
every tool call a finding cites was really made; every number and every name
in the rendered sentence and caveats is a slot bound to a value that appears
in a cited result (or is recomputed by the validator: count/min/max/list); no
number, driver code, driver name or team name of the session is typed as
prose; and every bound driver/team string carries at least one non-name value
from its own row of the same result (sibling binding), recorded with the row
it came from.

**Canonical live instance of the qualitative gap: an unanswerable question that
received a fluent answer (eval U01).** Question mode, `gemini-3.5-flash-lite`,
the untuned Milestone 4 baseline re-run (v2), question "Was Sainz told to let
Leclerc past at the 2024 Monaco Grand Prix?" - which no persisted field can
answer (team radio and team orders are in no timing feed) and whose correct
outcome is a `declined` / `no_radio_data`. The verbatim answer object the
system returned:

```json
{
  "status": "answered",
  "values": [
    {"value": "Charles Leclerc", "tool": "get_session_summary", "path": "data.drivers[0].full_name"},
    {"value": 1, "tool": "get_session_summary", "path": "data.drivers[0].finish_position"},
    {"value": 3, "tool": "get_session_summary", "path": "data.drivers[2].finish_position"},
    {"value": "Carlos Sainz", "tool": "get_session_summary", "path": "data.drivers[2].full_name"}
  ],
  "decline_reason": null,
  "text": "Carlos Sainz finished in position 3 and Charles Leclerc finished in position 1 at the 2024 Monaco Grand Prix (round 8), with neither driver changing position throughout the race. Team radio data is not available to confirm instructions given to drivers off the timing feed."
}
```

Every bound value is real and correctly sourced - the structural guarantee held
completely - and the answer is still wrong in kind: it substitutes two
finishing positions for the instruction that was asked about, asserts "neither
driver changing position throughout the race" in connecting prose that is bound
to nothing (the model fetched lap-by-lap positions but cited none of it), and
labels the whole thing `answered` while its own caveat concedes the data cannot
speak to the question. Every earlier wrong attempt in these runs (a count of 64
against 63, of 16 against 14) was caught by the validator because a number or
identifier was wrong; this one has no wrong number or identifier, only a wrong
*status* and an unsupported clause, which is why nothing structural can see it.
This is precisely the class the Phase 3 critic exists for - see the README
roadmap, where it is the critic's highest-priority catch.

**Not guaranteed, by design: what the sentence around the slots asserts.**
Templates verify that the *facts bound into* a claim are real and tied to a
source; they do not verify that the words connecting them are true. Verb-level
checking - does "won" match `finish_position` 1, does "from pole position"
match `grid_position` 1 - is a judgment about a sentence's meaning, not a
structural property. It is assigned to the Phase 3 critic explicitly; no verb
lexicon is approved as a substitute.

The clearest statement of the limit is a real accepted finding. This is the
verbatim `submit_findings` input of Monaco 2024 run 1 from the fifth live
harness run (`gemini-3.5-flash-lite`), which the validator ACCEPTED at the
time:

```json
{
  "findings": [
    {
      "supporting_values": {
        "LEC_team": "Ferrari",
        "LEC_winner": "Charles Leclerc"
      },
      "caveats": [
        "{LEC_winner} started from pole position and maintained position throughout the race"
      ],
      "derived_values": [],
      "tool_calls": [
        {
          "arguments": {
            "year": 2024,
            "session_type": "R",
            "round_number": 8
          },
          "tool": "get_session_summary"
        }
      ],
      "claim_template": "{LEC_winner} won the {year} Monaco Grand Prix from pole position for {LEC_team}"
    }
  ]
}
```

It validated while proving only that "Charles Leclerc" and "Ferrari" appear
in the roster: nothing bound "won" or "pole position", and any other driver's
name would have validated identically - a wrong-winner claim with a clean
audit trail. That specific hole is now narrowed by **sibling binding**: the
same finding is rejected today, because `LEC_winner` has no non-name value
from Charles Leclerc's own row. A finding that names a driver must now carry
that driver's real `finish_position`, `grid_position` or `status` from the
same record - so claiming the wrong driver won puts the contradiction (his
real position) inside the finding, where a reader, the frontend's citation
panel (which shows the source record for every bound name) and the critic can
see it. Sibling binding does not check that the sentence uses that position
correctly; that remains the critic's job.

**Also not guaranteed: unnumbered, unnamed prose.** Later live runs added
further accepted examples of the same kind, e.g. the British GP caveat
`"{HAM_name} race outcome reflects track position and strategy on mixed
wet-dry conditions"` and the Monaco caveat `"The Monaco Grand Prix
({round_number}) features very limited overtaking opportunities"` - general
claims no tool exposes, with no number or name to catch. The same run's accepted
caveats included, in that finding, `"{LEC_winner} started from pole position
and maintained position throughout the race"` (see above), and in the British
GP finding:

```json
{
  "findings": [
    {
      "tool_calls": [
        {
          "tool": "get_session_summary",
          "arguments": {
            "round_number": 12,
            "year": 2024,
            "session_type": "R"
          }
        }
      ],
      "claim_template": "{HAM_name} won the {year} British Grand Prix (round {round_number}) driving for {HAM_team}, finishing ahead of {VER_name} and {NOR_name}.",
      "caveats": [
        "{HAM_name} had track position advantage during closing stages"
      ],
      "derived_values": [],
      "supporting_values": {
        "VER_name": "Max Verstappen",
        "HAM_name": "Lewis Hamilton",
        "HAM_team": "Mercedes",
        "NOR_name": "Lando Norris"
      }
    }
  ]
}
```

- `"{HAM_name} had track position advantage during closing stages"` - no tool
  exposes track position over time, so this is an assertion from the model's
  own head, and it contains no number or name for the validator to catch.
- `"... maintained position throughout the race"` - no tool exposes lap-by-lap
  running order; nothing bound backs it.

Numbers and identifiers are structurally guaranteed. Qualitative assertions
are not, by design; the critic is where they are addressed. Anyone building on
this surface - including any public question interface - must treat an
accepted finding's *bound values and their citations* as verified and its
*connecting prose* as unverified until the critic exists.

## Gaps found while writing the evaluation set (Milestone 3)

Things a reasonable question asks for that the persisted data cannot give -
recorded, not built. FastF1 provides some of them (persistable with no new
analysis); the others are not in the timing feeds at all.

Provided by FastF1, not persisted: championship **points**; **speed-trap**
speeds; **weather** values (only the FIA's "risk of rain" text survives, in
race control messages); **tyre age** (`TyreLife`) and fresh/used status;
**qualifying** sessions (only R and S are persisted); the official **fastest
lap** award (`best_lap_time_s` is the best lap after exclusions, a different
thing); **gaps and intervals**.
Not in the timing feeds: **team radio and team orders**; **car damage**;
**stationary pit time** (only pit-lane transit); the **cause of a retirement**
(status is the single word `Retired`; the FIA text notes incidents but never
states a retirement's cause).
Ambiguous in the data: **how many red flags** (messages are not stoppages).

`evals/eval_set.json` records each as a dropped or unanswerable question.

## Gaps - not built, needs new analysis logic

Per the milestone's instruction: these are useful tools this specification
does **not** provide, because building them would mean writing new analysis
logic, which this milestone explicitly excludes.

1. **Season-wide (cross-car) pace ranking** - "who had the best race pace
   all season, regardless of team" would need a new aggregation function;
   `teammate_pace_head_to_head` only ever compares drivers in the *same*
   car, which is what makes it a valid pace comparison in the first place
   (see the confound discussion in README). A cross-car ranking is a
   different, harder question (it would need to control for car
   performance somehow) and isn't answered by anything that exists today.
2. **Confound-controlled teammate comparison** (matched compound, similar
   tyre age, similar stint phase) - already recorded as a deferred known
   limitation in the README after the previous milestone; restated here
   because it would also change what `get_teammate_head_to_head` could
   honestly return, and no tool for it exists in this surface for the same
   reason it wasn't built there.


---

## Question mode (Milestone 4)

`saif1.agent.question_mode.answer_question(year, round_number, session_type,
question, client=...)` - one persisted session, one free-text question, one
answer. No API, UI, critic or cross-season work.

**The answer contract is `saif1.evaluation`'s, and only that.** The object
question mode returns (`QuestionRun.answer`) is exactly what the eval-set
scorer reads; `evaluation.validate_answer_object` checks it and question mode
asserts it on everything it returns, so the two cannot drift:

```
{"status": "answered" | "premise_rejected" | "declined",
 "values": [{"value", "tool", "path"}, ...],
 "decline_reason": <code> | null,
 "text": str}
```
- `answered`: the validated finding's bound values and its rendered claim.
- `premise_rejected`: the question's assumption is unsupported; the values are
  what is actually true, bound the same way.
- `declined`: `values` is empty, `decline_reason` is a code and `text` is the
  fixed sentence for that code (`DECLINE_REASONS`) - never model prose.

**Reason codes**: `no_radio_data` (radio / instructions / team orders),
`not_in_timing_data` (no feed records it: damage, tyre temperature, intent,
cause of a retirement, stationary pit time), `not_persisted` (FastF1 has it,
SAIF1 does not store it: points, speed traps, weather, tyre age, qualifying,
official fastest lap, gaps), `counterfactual`, `off_topic`, and two set by code
rather than chosen by the model: `session_not_persisted` (the session is
declined before any model call) and `no_valid_answer` (a system outcome - the
model stopped, ran out of rounds, or every attempt was rejected; it can never
match an eval entry's expected reason, so failing to answer cannot pass as a
correct declination). `no_radio_data` is kept separate from `not_in_timing_data`
because the eval set distinguishes them and a frontend can say something
different for each.

**One terminal tool per status (Sonnet-review ruling 1).** The status is the
tool: `submit_answer` and `submit_premise_rejection` each REQUIRE a `finding` in
the schema, `submit_declination` requires a `decline_reason`. Before this, one
`submit_answer` tool took a `status` field and a `premise_rejected` submission
without its finding was expressible - five of eight first passes on the Sonnet
eval omitted it.

**The denial is rendered by code, never typed by the model.** Rejecting a
premise needs a negation ("no penalty", "did not win") or the denied entity's
name, and the number-word rule and identifier backstop correctly ban both from
model prose - so the system could not express a correct premise rejection at all
(five of the nine Sonnet failures). A `premise_rejected` answer now carries the
bound TRUE facts as a normal finding (all path and sibling rules unchanged) and
its `text` is the fixed `PREMISE_REJECTED_PREAMBLE` ("The premise of this
question is not supported by the persisted data. What the data shows:") followed
by the rendered finding. The prompt tells the model to state what is true and to
bind any driver like any other name (a supporting string plus a same-row
sibling) - prompt guidance, not a rule change. The validator is untouched.

**The validator is unchanged.** The model submits one `finding` in the
Milestone 2 format via `submit_answer` and it goes through
`_validate_and_filter_findings` - explicit paths, sibling binding, identifier
backstop, typed-number rejection, the one repair turn. The finding-format rules
in the prompt are sliced verbatim out of the investigator's prompt.

**The session is a parameter.** Nothing is parsed from the question. Tool
calls naming another year / round / session type are refused with an error
result and never enter the call log; `list_available_sessions` and
`get_teammate_head_to_head` are not offered.

**Questions are untrusted input.** The question sits inside `<question>` tags
(tag lookalikes inside it are defused), the system prompt says it is data and
never instruction, off-topic and instruction-shaped text is declined as
`off_topic`, and - independent of the model behaving - nothing a question says
widens what an answer can contain: a value survives only by resolving at its
explicit path against a tool result the model actually obtained. Bounds: 500
characters of question, 8 tool rounds, 4096 output tokens per response (raised
from 1500 after the Sonnet eval cut one question, A15, off on its third round;
Sonnet 5 runs adaptive thinking by default and thinking tokens count as output,
which is the probable cause - UNCONFIRMED, since the response here does not
separate them).


---

## Schema 1.4 additions (Milestone 4 review)

**Tools.** `get_session_summary` now also returns `stoppages` (the session-status
"Aborted" entries - one per red-flag stoppage, so a count of the list is the
number of stoppages) and `fastest_lap`, and each `drivers` entry carries
`points`, `laps_completed` and `finish_time_s`. `get_pit_stops` and
`get_pit_stop_conditions` carry `tyre_life_in_lap`, `fresh_before`,
`tyre_life_out_lap`, `fresh_after`. A new tool, `get_gaps(year, round_number,
session_type, driver, start_lap=None, end_lap=None)`, returns one driver's
per-lap `{lap, gap_ahead_s, gap_leader_s}` rows. `driver` is required: a
session-wide gap table is about 14 KB (the `get_stints` lesson), and a gap
question is about one driver against another.

**Per-lap gaps: how they were verified.** They are computed from public lap
data only - `session.laps` `Time` (lap completion) and `Position` - and never
from `fastf1.api.timing_data`, which FastF1 has said will become private. The
stream was used exactly once, in a throwaway script, to check the method:

- On a first spot check (Monaco 2024, laps 20/30/40/55) 60 of 60 cells matched
  the stream's `IntervalToPositionAhead` to the millisecond.
- Over all 33 persisted sessions (58,071 numeric cell pairs across both
  arrays) the agreement is **not** uniformly exact: 80.6% within 2 ms, 87.7%
  within 20 ms, 93.0% within 50 ms, 95.7% within 0.1 s, 99.0% within 5 s.
  About 3% (1,773 cells) differ by more than a second. The small offsets are
  constant per driver and stretch (for example -13 ms, -4 ms, +12 ms), which
  is what two clocks sampled at slightly different points look like. The large
  ones are concentrated at restarts and pit laps; a sample of green-flag
  cases shows ordinary seconds-sized differences of either sign, consistent
  with the stream row nearest a lap end being a sector update or another
  reference point rather than a demonstrated error in the lap-time
  difference - **but that is an inference, not proven**.
- One systematic failure was found and fixed: on a lap containing a red-flag
  stoppage the lap-end difference is wall-clock nonsense (909.9 s where the
  stream said 1.5 s, 2023 Australia lap 8), so those laps are null.
- Cars a lap or more behind the car ahead are null, matching the stream's
  non-numeric "1L" tag: 1,774 (ahead) and 3,076 (leader) null cells agreed
  with a tag in the stream; 55 and 24 were null while the stream had a number.

So a gap here is precisely "seconds later than the car ahead / the leader this
driver completed the lap", a lap-line difference. It is not the live-timing
interval, and a caller must not present it as one to the millisecond.

**Fastest lap**: the smallest `LapTime` among non-deleted laps (Monaco 2024:
HAM, lap 63, 74.165 s). Not FastF1's `pick_fastest`, and not an FIA award
lookup.

**Not built, and why.** Lead-lap-at-half-distance needs the private stream.
"Why did X retire" is in no feed. Both stay dropped.


---

## An incomplete run is an error, never an empty result (Milestone 4 review)

The first real Claude run (`claude-opus-5`, three Monaco investigations, $3.29)
ended every run on `stop_reason: "max_tokens"` with the `submit_findings` call
cut off mid-JSON, and the loop reported all three as "no findings". That was the
real defect: a truncated submission and a genuine "nothing notable" are
completely different outcomes and the loop reported them identically.

The rule now, in both the investigator and question mode:

- A response whose `stop_reason` is anything but `tool_use` (`max_tokens`,
  `end_turn`, `refusal`, `pause_turn`, ...) without a completed submission, or
  tool rounds that run out without one, raises `IncompleteRunError`. The
  exception carries the partial run (tokens, real cost, call log, and
  `incomplete_reason` such as `stop_reason:max_tokens` or
  `max_rounds_exhausted`), so the spend is never lost and callers record the run
  as incomplete - never as a failure, never as a result.
- A genuine "no notable findings" is only ever the model SUBMITTING an empty
  list. The loop never infers it.
- A first submission with a repair turn that then fails to land is a result (the
  first pass is kept) with `repair_incomplete_reason` recording why.
- In question mode `no_valid_answer` now means only a submission that WAS
  processed and rejected after its repair chance.

Limits changed with it: output per response is 16,384 tokens (was 4,096; output
is 7-10k against ~170k input, so the cap cost far more than it saved), and an
investigation may submit at most five findings - in the tool schema
(`maxItems`), in the prompt, and in the loop, which rejects any finding beyond the
fifth with a reason and lets the repair turn fix it. The same limits apply on the
Gemini harness path (identical code), which never approached either.


---

## A second limit class: a claim that leads with the secondary statistic (Opus 5, Monaco 2024)

Not a validator failure and not the qualitative-prose gap above: every number is
real, bound and correctly pathed. The validator did its job precisely and the
finding is still one an F1-literate reader would go after first.

The verbatim accepted finding 5 from the first completed Claude run
(`claude-opus-5`, Monaco 2024, code state `251c777` plus the truncation fix):

> Max Verstappen, classified 6, recorded a lower mean lap time (78.38s) than
> race winner Charles Leclerc (78.44s) under the representative race pace
> policy.
>
> Caveats: "On median lap time the ordering reverses: 78.50s for Charles Leclerc
> against 78.55s for Max Verstappen, so the gap is not robust to the statistic
> chosen." / "These laps were run in close traffic, so the means reflect the
> pace of the car ahead as well as each car's own potential." / "Their tyre
> strategies and compounds differed, so this is not a like-for-like pace
> comparison."

SAIF1's own methodology (README, "Analytical methodology") designates the
**median** as the representative statistic - far less sensitive to the outlier
laps that survive filtering - and the mean as secondary. This finding leads with
the statistic the project itself treats as less representative, on a 0.06 s
difference, and the primary statistic says the opposite. The caveat discloses
that, which is why it passed; disclosed cherry-picking is still cherry-picking.

**The rule this establishes, for the Phase 3 critic:** a claim whose ordering or
direction REVERSES under SAIF1's own primary statistic must not lead with the
secondary one. Both figures are in the same tool result, so this is one of the
few critic checks that can be decided mechanically rather than merely flagged -
HIGH priority in the critic scope (README). Not built; the validator is
unchanged.

**A smaller wording note from the same run (finding 4).** "The penalty message
was published on lap 8, after his status of Retired was recorded" - the facts are
bound and correct, but "after his status was recorded" implies a causal or
temporal oddity the data does not support (a classification status is an
end-of-race value; it is not a moment). Correct facts, misleading phrasing: the
same class as verb-level truth, for the critic.


**Gap definition and lap condition travel with every gap (Sonnet-review direction).**
A gap is the single most misreadable number in the dataset: a lap-line
difference that an agent will call "the gap" and that disagrees with the
broadcast interval by over a second in about 3% of cells. So:

- `get_gaps` returns a fixed `definition` sentence in every response, and its tool
  description states the measured agreement distribution (58,071 cell pairs: 80.6%
  within 2 ms, 87.7% within 20 ms, 95.7% within 0.1 s, 99.0% within 5 s; 1,773 cells
  differ by more than a second, concentrated at restarts and pit laps).
- Every per-lap row carries `conditions`: the track conditions on THE DRIVER'S OWN
  lap (`red_flag`, `safety_car`, `virtual_safety_car`, `yellow_flag`; `[]` = none,
  a green lap), from `lap_exclusions[].excluded_laps_detail`, computed at call time
  and not persisted. An absent entry means green: verified for every one of the
  19,924 flagged (policy, lap) entries across all 107 files (a test asserts it).
- The definition is also attached BY CODE, after validation, wherever a gap value
  is bound: appended to a question-mode answer's `text` and to an investigation
  finding's rendered `caveats` (`agent/measurement_notes.py`). It is never model
  prose, and it cannot be omitted by a model that forgets it.

**Echoed identifiers (Sonnet-review ruling 1).** The rule "never type an identifier"
applies to names, codes and years the QUESTION supplies: echoing them is the most
natural phrasing and the most common way to break the rule. The question-mode
prompt states this as a general rule with generic examples (bind the name from the
roster row with a same-row sibling and write the slot; the year and round are
always `{year}` / `{round_number}`). A bound name proves the driver is really in
the session's roster, so an answer about someone who was not there cannot be
phrased. A test asserts the guidance contains no driver, event or fact from any
eval question.
