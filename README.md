# SAIF1

[![Tests](https://github.com/saifkhan1293/saif1/actions/workflows/tests.yml/badge.svg)](https://github.com/saifkhan1293/saif1/actions/workflows/tests.yml)

**What the badge covers.** `.github/workflows/tests.yml` runs the whole offline test suite on every push to `main` and every pull request, including the test that fails if a module that computes a number imports an LLM SDK (`tests/test_import_boundary.py`). It needs no secrets and no network. **It does not cover the tests that need things that are not in the repository.** On the CI runner (Linux) 7 tests skip, and the reasons are printed at the end of each run: three corner tests that read the local FastF1 cache (`data/cache` is untracked), the check of a backfill against `main` (it runs on a pull request that carries a backfill and skips otherwise, because there is nothing pending to verify), a test that needs the project's own interpreter, one retired diagnostic, and one syntax check of the ingestion wrapper. A green badge means the rest of the suite passes, not those.

**The ingestion wrapper, specifically.** `scripts/run_ingest_local.ps1` is the Windows script the scheduled ingestion runs, under Windows PowerShell. Its behaviour tests (`tests/test_ingest_attempt_marker.py`) also run in CI, under the runner's PowerShell 7 (`pwsh`). What CI cannot check is that the script parses under Windows PowerShell 5.1, the interpreter that actually runs it: that test skips on Linux, and PowerShell 7 accepts some syntax that 5.1 rejects. So a green badge does not show the wrapper works on the machine that uses it; the same tests run on Windows do.

SAIF1 is an independent Formula 1 data, strategy, and performance analytics
platform. It is a personal/portfolio project and is **not affiliated with,
endorsed by, or connected to Formula 1, the FIA, Liberty Media, or any F1
team**.

**Two repositories.** This one holds the data, the analysis and the API - every
number the project publishes is computed here. The web frontend that displays
them is separate: [saif1-data-vault](https://github.com/saifkhan1293/saif1-data-vault).
It performs no analysis of its own; the boundary between the two is deliberate
and is described in `docs/api_contract.md`.

## Vision

The long-term goal is an agentic F1 analyst that can investigate race data,
identify interesting performance and strategy events, test hypotheses
against real data, validate its own conclusions, and communicate findings
clearly:

```
F1 DATA → INGESTION → NORMALIZATION/STORAGE → ANALYTICAL TOOLS
   → SAIF1 ANALYST AGENT → CRITIC/VALIDATION → FINAL INSIGHTS
   → VISUALIZATION → REPORT → social/publishing channels
```

This is **not** a generic AI news bot. Numerical conclusions come from
deterministic calculations over real timing data; an LLM layer (built in a
later phase) reasons over those calculated facts, it never invents them.

The project is being built in deliberately small, testable phases:

1. **Data + analysis foundation** *(Phase 1)* - reliable ingestion of
   completed session data and deterministic race-pace/strategy metrics.
2. **Analytical reliability & persistence** *(Phase 1.5, this phase)* -
   confidence-gated event resolution, explicit named pace/quality policies,
   and structured JSON persistence of analysis output.
3. Agentic analyst layer - tool-calling agent that investigates a race.
4. Critic/validation layer - challenges unsupported claims before publish.
5. Visualization, reporting, and automated content generation.

Do not assume later phases exist yet; this README reflects Phase 1.5.

## Current capabilities (Phase 1.5)

- Load any completed FastF1-supported session (`data/loader.py`) with clear
  errors instead of raw tracebacks or silent wrong-event fuzzy-matches - see
  **Event validation** below.
- Deterministic analysis functions, all returning structured data (dicts /
  lists of dicts), not prose:
  - `analysis.pace` - `calculate_race_pace` / `calculate_green_flag_pace`
    (median/mean/best per driver, each tagged with which policy produced
    it) and head-to-head pace comparison.
  - `analysis.stints` - tyre stint extraction (compound, lap range,
    per-lap times).
  - `analysis.tyres` - per-stint degradation trend (linear fit) and
    per-compound pace summary.
  - `analysis.strategy` - pit stops, grid-to-finish position changes, and
    lap-by-lap position progression.
  - `analysis.quality` - the three named lap-filtering policies every
    function above is built on, plus per-driver exclusion accounting and
    a session-level track-condition summary (see **Data quality &
    assumptions** below).
- Five chart types (`visualization/charts.py`): lap time progression,
  driver pace comparison, tyre stints, position progression, pit stop
  timeline.
- Structured JSON persistence (`persistence.py`) of a full session's
  analysis output to `data/results/` - see **Persisted result schema**.
- A CLI (`scripts/analyze_race.py`) that ties it together end-to-end for a
  single session.
- Unit tests (offline, no network) for every analysis function against
  synthetic edge cases (empty data, missing values, deleted laps, unknown
  drivers, DNF drivers, duplicate rows), including cross-check tests that
  verify the exclusion-accounting classifier agrees with the real
  filtering functions rather than trusting them to agree by construction.

## Architecture

```
saif1/
├── config.py            Session identification, cache path, constants
├── exceptions.py         SAIF1Error hierarchy for clear failure messages
├── persistence.py         JSON assembly + writing of analysis results
├── data/
│   ├── loader.py             FastF1 session loading + validation
│   ├── event_resolution.py    Confidence-gated event-name resolution
│   └── cache.py               FastF1 on-disk cache setup
├── analysis/
│   ├── quality.py          Named lap-filtering policies + exclusion accounting
│   ├── pace.py              Race pace + driver comparison
│   ├── stints.py            Tyre stint extraction
│   ├── tyres.py              Degradation + compound performance
│   ├── strategy.py           Pit stops + position changes + lap-by-lap positions
│   ├── race_control.py       FIA race control messages -> persisted records
│   └── pit_context.py        Pit stops against track conditions (computed, not persisted)
└── visualization/
    └── charts.py             Matplotlib chart functions
```

Three-layer separation, enforced going forward:

- **Data layer** never contains LLM-generated information.
- **Analysis layer** is deterministic and reproducible - same input laps
  always produce the same output numbers.
- **Intelligence layer** (future phase) reasons over analysis-layer output;
  it does not calculate facts itself.

`analysis/quality.py` was added beyond the originally sketched structure
because every other analysis module needs the same lap-filtering rules;
centralizing it avoids four slightly-different, silently-inconsistent
filters.

## Data source

[FastF1](https://docs.fastf1.dev/) (v3.8.3 at time of writing), which
sources timing data from the F1 live timing API and Ergast. FastF1's
on-disk cache is enabled automatically at `data/cache/` to avoid
re-downloading session data on repeat runs.

### What is in `data/results/`, and where ingestion runs

The files in `data/results/` are this project's analysis output for each session: per-lap times, stints, pit stops, positions and the statistics derived from them. They are computed here from the F1 live timing data (through FastF1) and are not a copy of the raw feed, which is not in this repository (the FastF1 cache is git-ignored). The corner numbers shown on track maps are third-party data from MultiViewer, read through FastF1: hand-made, not official FIA data, and not derived by this project.

Ingestion runs on a local machine, not in GitHub Actions: `livetiming.formula1.com` blocks GitHub Actions IP ranges at the WAF layer (confirmed 2026-09-23; see the header of `.github/workflows/ingest.yml`), so the scheduled workflow stays disabled.

### Environment variables

| Variable | Effect |
|---|---|
| `SAIF1_CACHE_DIR` | Directory used for FastF1's cache instead of `data/cache/`. Blank counts as unset; read once at import (restart the process after changing it). **A directory that does not exist is refused with an error** rather than created: an empty cache would turn every cached session into a network fetch, and F1's live-timing archive now requires an authenticated account, so those fetches fail. The cache is irreplaceable - in a recovery, mount it and point this at it. |
| `SAIF1_PYTHON` | Interpreter used by `scripts/run_ingest_local.ps1` instead of searching for `.venv` / `venv`. A path that does not exist fails loudly; it never falls back to another interpreter. |

### Two external dependencies, not one

Loading a session reaches two upstream services besides the F1 timing archive:
Jolpica (`api.jolpi.ca`, the Ergast successor) and `raw.githubusercontent.com`.
Measured while regenerating 14 persisted sessions from a cache copy under
FastF1 3.9.0: 24 requests to `api.jolpi.ca`, 4 to `raw.githubusercontent.com`,
none to `livetiming.formula1.com` - so loading a *cached* session still
contacts Jolpica. See the first-lap section below for what depends on it.

## Event validation

FastF1's own `get_session(year, "some string", session_type)` fuzzy-matches
whatever string you pass against its event schedule and always returns its
single best guess - even a poor one - only logging a warning when the match
wasn't precise. A missed log line means silently analyzing the wrong Grand
Prix.

`data/event_resolution.py` resolves the requested event name against the
same underlying schedule fields FastF1 uses (event name, official name,
location, country), but requires the query to be an **unambiguous, exact
substring match** against exactly one event before accepting it:

- `"Bahrain Grand Prix"`, `"Bahrain GP"`, and `"bahrain"` all resolve
  identically (each is an exact substring match against Bahrain's
  Country/EventName fields once common words like "Grand Prix"/"GP" and
  the year are stripped).
- Anything that isn't an unambiguous substring match - a typo, an
  unrelated name, a query matching more than one event - **raises
  `SessionNotFoundError`**, it is never silently accepted. `loader.py`
  then requests the session by the resolved **round number**, not the
  original string, so FastF1's own fuzzy matcher is never invoked a
  second time.
- `rapidfuzz` (already an unavoidable transitive dependency of FastF1
  itself, now declared explicitly in `requirements.txt`/`pyproject.toml`)
  is used **only** to build a "did you mean '{closest event}'?" hint in
  the error message after matching has already failed - it never
  selects or resolves an event that then gets loaded and analyzed. A
  fuzzy match alone can never cause a session to load.

## Installation

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
pip install -e .
```

### Two FastF1 environments, on purpose

| Environment | FastF1 | Used for |
|---|---|---|
| **project venv** (`.venv` / `venv`) | **3.8.3, exactly** (`requirements.txt`, `pyproject.toml` and `FASTF1_PIN` in `scripts/ingest_due_sessions.py` all say so; a test keeps them equal) | everything: analysis, persistence, the API, scheduled ingestion (reads the local cache only) |
| **fetch venv** (separate, outside the repo and outside any git worktree, e.g. `C:\Users\<you>\saif1-fetch-venv`) | **3.9.x** | `scripts/fetch_session.py` only: the one place a sign-in happens |

Why two: F1's live-timing archive now requires a signed-in account (a free one is enough), and only FastF1 3.9.x can sign in. The pipeline must not depend on a credential, so a 3.9.x session **fetches** interactively into a staging directory and the pinned 3.8.3 **reads** it offline before anything is copied into the shared FastF1 cache (the cache format is identical - API core version 15, plain pickle - and the fetch tool verifies that for every session before promoting). A project venv rebuilt with `pip install -e .` gets 3.8.3; if it somehow has another version, ingestion fails loudly at its version guard rather than ingesting with an unvetted release.

```powershell
# one-off: create the fetch venv (NOT inside a git worktree) and install FastF1 3.9.x into it
python -m venv "C:\Users\<you>\saif1-fetch-venv"
& "C:\Users\<you>\saif1-fetch-venv\Scripts\python.exe" -m pip install "fastf1==3.9.0"

# after a race weekend, in your own terminal (you type your F1 email + password; nothing is stored):
& "C:\Users\<you>\saif1-fetch-venv\Scripts\python.exe" scripts\fetch_session.py --year 2026 --round 18 --session R
```

`fetch_session.py` stages, leak-scans, verifies with the pinned version and only then promotes into `data/cache`, never overwriting different bytes (see its docstring and `saif1/data/cache_promote.py`). Raw telemetry (about 90 MB a session) is not promoted unless you pass `--promote-telemetry`. A staging run that was kept (telemetry fetched, not promoted) is promoted later, with no network and no sign-in, by `scripts/promote_staged.py <run dir> --promote-telemetry` (project venv): it re-verifies with the pinned FastF1 against the run's `fetch_report.json` and applies the same promotion rules; running it twice is a no-op.

## Usage

```bash
python scripts/analyze_race.py --year 2024 --event "Bahrain Grand Prix" --session R
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--year` | required | Championship year, e.g. `2024` |
| `--event` | required | Event name, e.g. `"Bahrain Grand Prix"` |
| `--session` | `R` | `FP1`/`FP2`/`FP3`/`Q`/`S`/`SQ`/`R` |
| `--drivers` | top 6 finishers | Comma-separated driver codes, e.g. `VER,HAM` |
| `--output-dir` | `analysis_output` | Where charts are saved |
| `--results-dir` | `data/results` | Where the persisted JSON result is saved |
| `--log-level` | `INFO` | Python logging level |

This prints race pace (both policies), stints, compound performance, pit
stops, and position changes to the console, saves five charts as PNGs, and
saves one structured JSON result (see **Persisted result schema**).

## Analytical methodology

**Representative pace** uses the *median* lap time, not the mean - it is
far less sensitive to the handful of outlier laps (traffic, a locked
wheel, a scrappy first lap) that survive filtering but still aren't
representative of true pace.

**Tyre degradation** is a simple linear regression (lap time vs. tyre age,
via `numpy.polyfit`) over one stint - a deterministic calculation, not a
predictive model. The fitted slope is a **net** trend, not pure tyre
degradation: fuel burn-off speeds laps up as a stint progresses, working
directly against tyre wear (which slows them down), and track evolution
can move lap times either way independently of both. A shallow or even
negative slope does not mean the tyre wasn't degrading - it may mean fuel
burn-off outweighed wear. Read the slope as net trend direction and rough
magnitude, never as a physical tyre-wear rate. Uses the strictest
(`green_flag_pace`) lap filter, since a single stint already has few data
points and any flag-affected lap is disproportionate noise on such a small
sample.

**Pit stop duration** (`pit_lane_time_s`) is measured from the lap
crossing the pit-entry line to the following lap crossing the pit-exit
line. This is pit-lane transit time, not the stationary "box" time you
see on a TV broadcast - FastF1's basic timing data (without telemetry)
does not expose stationary time separately. Treat it as an approximation
of total time lost, not a precise stop duration. **During a red flag**,
this same calculation spans the entire stoppage (observed directly in the
2023 Australian GP verification run: pit lane times over 900 seconds) -
it is technically correct (time from pit-entry to pit-exit) but not
meaningful as a "stop duration" during a red flag; a consumer of this
field should be aware a red flag occurred (see `track_conditions` below)
before treating a large value as a slow pit stop.

## Data quality & assumptions

F1 timing data contains laps that don't represent true pace: in/out laps,
deleted laps, laps FastF1 flags as timing-inaccurate, and laps run under
yellow flags, Safety Car, VSC, or a red flag. None of this data is
arbitrarily discarded. `analysis.quality` provides one general mechanism
(`filter_usable_laps`) and three named, explicitly documented policies
built on it - every other analysis function picks one of these three by
name (the canonical descriptions live in `quality.POLICY_DEFINITIONS`,
which `persistence.py` reads directly rather than duplicating the prose):

| Policy | Excludes | Used by |
|---|---|---|
| `all_usable_laps` | deleted, inaccurate, pit in/out laps only | `stints`, `strategy` (structural analyses that need full lap coverage regardless of flags) |
| `representative_race_pace` | + Safety Car, VSC, red flag | `pace.calculate_race_pace`, `tyres.compound_performance` (the default pace metric) |
| `green_flag_pace` | + any yellow-flagged lap (all flags excluded) | `tyres.stint_degradation`, `pace.calculate_green_flag_pace` (strictest, smallest sample) |

`representative_race_pace` keeps yellow-flagged laps deliberately: a
yellow is usually localized to one sector and often barely changes overall
lap time, so excluding every yellow-affected lap by default would discard
a lot of legitimate data for comparatively little benefit. `green_flag_pace`
excluding yellow-flagged laps on top of that is **a deliberately strict
analytical policy, not a claim that every yellow-affected lap is
inherently invalid** - it exists for callers who want zero flag
interference at all, even at the cost of a smaller sample.

**`representative_race_pace` and `green_flag_pace` are not two equally
valid answers to pick between.** `representative_race_pace` is *the*
answer to "how fast was this driver" - the one any report or comparison
leads with. `green_flag_pace` is a **sensitivity check** on that answer:
"does this pace gap survive the stricter policy too?" A season-scale check
across all 33 persisted 2024 sessions found the two identical (every
driver, every stat) in 14/33 (42.4%) - once laps are already excluded for
being deleted/inaccurate/pit-related, very little is usually left for a
stray yellow flag to additionally remove (5 of 2024's 6 Sprints landed in
this bucket - short, clean sessions rarely catch a yellow that wasn't
already excluded for another reason). A session where the two agree is
itself informative (yellow flags didn't distort the picture); a session
where they diverge is a signal to look closer, not evidence the headline
number is wrong. **Never present both side by side as if choosing between
them** - that invites "which one is right?" when the honest framing is
one is the answer, the other is the check. The planned Phase 3 critic
layer should run this comparison automatically as part of validating any
pace-based claim (see Roadmap).

**Empirical finding from verification runs** (2023 Australian GP - 3 red
flags; 2023 Canadian GP - 1 Safety Car, no red flag): in both races, every
driver's Safety-Car/VSC/red-flag-affected laps were *also* independently
flagged inaccurate or were pit in/out laps, so `representative_race_pace`
and `all_usable_laps` retained the exact same lap count for every driver
in both races, even though genuine SC/VSC/red-flag periods definitely
occurred (confirmed via `track_conditions`, see below). This appears to be
because FastF1's accuracy heuristic is sensitive to the erratic,
bunched-up timing typical of Safety Car/VSC laps. It is not a bug - the
`representative_race_pace` vs. `all_usable_laps` exclusion sets are
correct and cross-checked (see below) - it just means the severe-condition
exclusion rule frequently has no *additional* effect beyond what accuracy
filtering already removes, in the two real races tested so far. Do not
assume this always holds; it just means when you see no difference, check
`track_conditions` before concluding SC/VSC didn't occur.

### Per-driver exclusion accounting (`lap_exclusions`)

Every excluded lap is classified with **every applicable exclusion
reason** (`quality.classify_all_exclusion_reasons`), not just one - a lap
that is simultaneously under Safety Car *and* flagged inaccurate is
labeled with *both* `"inaccurate"` and `"safety_car"`, not whichever comes
first. `excluded_laps_detail` carries this directly per lap:
`{"lap_number": 14, "reasons": ["inaccurate", "safety_car"], "primary_reason": "inaccurate"}`.
`primary_reason` is the single highest-precedence label
(`quality.EXCLUSION_PRECEDENCE`: `deleted` > `pit_in` > `pit_out` >
`inaccurate` > `red_flag` > `safety_car` > `virtual_safety_car` >
`yellow_flag` - structural reasons outrank flag conditions since a
deleted/pit/inaccurate lap is invalid regardless of what flag was active;
`pit_in`/`pit_out` outrank `inaccurate` because pit laps are very often
*also* flagged inaccurate by FastF1, and the pit-lane label is far more
meaningful to a reader) - kept for display purposes only, never used to
decide what's excluded.

`excluded_by_reason` (per policy) is a **multi-label tally**: a lap
counted under `"inaccurate"` can *also* be counted under `"safety_car"` if
both genuinely applied, so summing every reason bucket's count can exceed
`excluded_laps` (which counts each excluded lap once, however many
reasons applied). That's expected, not a bug - `excluded_laps_detail` is
the ground truth; the per-reason buckets are a derived, human-scannable
view of it.

`quality.summarize_exclusions_by_policy(driver_laps)` computes this once
per driver and derives all three policies' retained/excluded counts from
it. The **primary correctness check** (in `tests/test_quality.py`) is not
the arithmetic invariant (`retained_laps + excluded_laps == laps_recorded`,
which holds by construction and proves nothing on its own) - it's that
`retained_laps` for each policy is cross-checked against calling the real
`all_usable_laps` / `representative_race_pace_laps` / `green_flag_laps`
filter functions directly, across synthetic edge-case fixtures (empty,
all-deleted, all-inaccurate, a DNF-like driver with fewer laps than race
distance, duplicate rows) and real 2023/2024 race data (manual
verification). No disagreement has ever been found between the classifier
and the real filter chain. This cross-check result is unaffected by
multi-label attribution: because each policy's excluded-reason set is a
prefix of `EXCLUSION_PRECEDENCE`, checking "is the primary reason in this
policy's set" and "is any applicable reason in this policy's set" give
identical retained/excluded results for every lap - verified by test
(`test_multi_label_does_not_change_cross_check_result`), not just argued.

### Session-level track conditions (`track_conditions`)

`quality.summarize_track_conditions(laps)` answers "was Safety Car/VSC/red
flag/yellow active during lap range X" at the **session level** - a
**union across all drivers' laps**, not a per-driver claim, by taking the
union of every driver's `TrackStatus` for each lap number and collapsing
it into contiguous ranges.

**This is not the same question as "was driver D under this condition on
lap N".** Concretely observed at the 2023 Canadian GP: `track_conditions`
reports VSC active for lap range 7-8, but VER's own `TrackStatus` for lap
7 is `"12"` (yellow only, no VSC code) - both facts are correct
simultaneously, because they answer different questions (was VSC active
*anywhere in the field* during lap 7-8, vs. was VER's *own* lap 7 run
under VSC). For the per-driver, per-lap answer, use
`lap_exclusions[].excluded_laps_detail[].reasons` instead - each entry
lists every condition genuinely present on that specific driver's
specific lap. Cross-checked directly on real data (2023 Canadian GP and
Australian GP): every lap any driver's `excluded_laps_detail` labels
`"safety_car"` falls inside one of that session's `track_conditions`
Safety Car windows - zero mismatches found in either race.

### Real edge cases found while testing

- FastF1's own `pick_not_deleted()` silently collapses a zero-row `Laps`
  frame to zero *columns* as well (a pandas boolean-indexing quirk), which
  would otherwise break every downstream `pick_*()` call.
  `filter_usable_laps` short-circuits on empty input specifically to avoid
  this.
- FastF1's `get_event_by_name`/fuzzy event matching (see **Event
  validation** above) will accept and silently "correct" almost any input
  string rather than failing - this is why `event_resolution.py` exists
  as an independent, stricter check on top of it.

## Persisted result schema

Every `analyze_race.py` run writes one JSON file to `data/results/`
(git-tracked - see below), containing every driver's analysis output, not
just whichever drivers `--drivers` chose to print/chart. Filename:
`{year}_{round:02d}_{event-slug}_{session_type}.json`, e.g.
`2024_01_bahrain-grand-prix_R.json`. The slug is derived from FastF1's
*resolved* `EventName`, not the raw string you typed, so re-running the
same session however it was invoked overwrites the same file rather than
creating duplicates.

**Non-session files in `data/results/`** (currently just
`_ingest_status.json`, written by `scripts/ingest_due_sessions.py` - see
"Automated ingestion" in `docs/api_contract.md`) are prefixed with an
underscore, which a session filename never starts with. A consumer that needs
"every session" either matches the session filename pattern
(`[0-9][0-9][0-9][0-9]_*.json` - what `saif1.aggregation.load_season_index`,
`scripts/persist_season.py` and the test suite do) or reads file content and
skips anything that doesn't parse as a session, logging that it did (what
`saif1.api.app.SessionStore` does). The content-based check is the better
default where you can afford it: a filename match can't tell a genuine session
file from a malformed one, and the content check catches that too.

```jsonc
{
  "schema_version": "1.5",
  "provenance": {
    "data_source": "FastF1",
    "fastf1_version": "3.8.3",
    "saif1_methodology_version": "1.8.0",
    "generated_at": "2026-08-17T18:04:00+00:00",
    "session_identifier": "2024-01-R",
    "lap1_times_source": "ergast"
    // "ergast" | "unavailable" | "not_applicable" (Sprints) - see "Regeneration
    // is not bit-reproducible" below
  },
  "session": {
    "year": 2024, "event_name": "Bahrain Grand Prix", "round_number": 1,
    "session_type": "R", "location": "Sakhir", "country": "Bahrain",
    "event_date": "2024-03-02", "session_date": "2024-03-02T15:00:00"
  },
  "drivers": [
    {
      "driver": "VER", "driver_number": "1", "full_name": "Max Verstappen",
      "team": "Red Bull Racing", "grid_position": 1, "finish_position": 1,
      "status": "Finished",
      "points": 26.0, "laps_completed": 57, "finish_time_s": 5504.742
      // schema 1.4, from session.results (Points, Laps, Time). points is what
      // FastF1 reports, which includes the 2024 fastest-lap bonus point (26 here
      // for a win plus the fastest lap). finish_time_s is
      // FastF1's own Time column in seconds: the winner's total race time, and
      // for everyone else the gap behind the winner; null when there is none.
    }
    // one entry per session.results row; grid_position/finish_position
    // are explicit null (never 0, never omitted) when FastF1 reports none
  ],
  "race_pace": {
    "representative_race_pace": [ /* one calculate_race_pace() dict per driver with laps */ ],
    "green_flag_pace": [ /* one calculate_green_flag_pace() dict per driver with laps */ ]
  },
  "stints": [ /* extract_stints() output, all drivers - compound is a real
                 name, "UNKNOWN", or "UNRECOGNIZED", see below */ ],
  "tyre_degradation": [ /* one stint_degradation() result per stint, all drivers */ ],
  "compound_performance": [ /* compound_performance() output - real, rankable compounds only */ ],
  "pit_stops": [ /* extract_pit_stops() output */ ],
  "position_changes": [ /* position_changes() output - drivers[] is canonical for grid/finish position, this must always agree with it */ ],
  "position_progression": [
    { "driver": "VER", "first_lap": 1, "positions": [3, 3, 3, "..."] }
    // schema 1.2. Lap-by-lap running position; positions[i] is the position on
    // lap first_lap + i (null where FastF1 has none, or a lap the driver has
    // no row for). One array per driver instead of one {lap, position} object
    // per lap: the object form measured +1.64 MB across the 33 sessions, this
    // form +0.36 MB. Drivers with no laps (did not start) are omitted.
  ],
  "gap_progression": [
    { "driver": "PIA", "first_lap": 1, "gap_ahead_s": [null, 0.684, "..."], "gap_leader_s": [null, 0.684, "..."] }
    // schema 1.4. Index-aligned with position_progression (same first_lap,
    // same length). gap_ahead_s[i] = the driver's lap-(first_lap+i) completion
    // time minus that of the car ahead (position p-1); gap_leader_s the same
    // to the leader (0.0 for the leader). Computed from PUBLIC lap data only
    // (session.laps Time and Position), never fastf1.api's raw timing stream.
    // null: no such car, a time/position missing, a red-flag stoppage inside
    // the lap, or the driver a lap or more behind that car (the stream's "1L").
    // How this was verified against the stream: docs/agent_tools.md.
  ],
  "session_status": [ { "time_s": 3362.173, "status": "Aborted" } ],
  // schema 1.4. FastF1's session-status timeline (Inactive, Started, Aborted,
  // Finished, Finalised, Ends); "Aborted" is a stoppage (a red flag). 2023
  // Australia has 3, the four "RED FLAG" race control messages notwithstanding.
  "fastest_lap": { "driver": "HAM", "lap_number": 63, "lap_time_s": 74.165 },
  // schema 1.4. The quickest non-deleted lap of the session (null if none).
  "race_control_messages": [
    {
      "time": "2024-05-26T13:14:27", "lap": 1, "category": "Other",
      "message": "TURN 8 INCIDENT INVOLVING CARS 10 (GAS) AND 31 (OCO) NOTED - CAUSING A COLLISION",
      "flag": null, "scope": null, "sector": null, "status": null,
      "racing_number": null, "drivers": ["GAS", "OCO"]
    }
    // schema 1.2. The FIA's own text, verbatim, in FastF1's order. `drivers`
    // is the one derived field: the roster codes this message is about - the
    // structured racing number, plus any "(XXX)" code in the text that is on
    // the roster ("(PIT)" is not). 863 of the 1680 driver-naming messages in the
    // 33 persisted sessions have no racing number (penalties, deleted laps),
    // so the text is the only way to find them. `time` is timezone-naive, on
    // the same clock as session.session_date (Monaco lights-out 13:00).
  ],
  "lap_exclusions": [
    {
      "driver": "VER",
      "laps_recorded": 57,
      "excluded_laps_detail": [
        {"lap_number": 14, "reasons": ["inaccurate", "safety_car"], "primary_reason": "inaccurate"}
        // one entry per excluded lap - ALL applicable reasons, not just one
      ],
      "policies": {
        "all_usable_laps": {
          "retained_laps": 52, "excluded_laps": 5,
          "excluded_by_reason": {
            "deleted": {"count": 1, "lap_numbers": [46]},
            "pit_in": {"count": 1, "lap_numbers": [17]},
            "pit_out": {"count": 1, "lap_numbers": [18]},
            "inaccurate": {"count": 2, "lap_numbers": [1, 38]},
            "red_flag": {"count": 0, "lap_numbers": []},
            "safety_car": {"count": 0, "lap_numbers": []},
            "virtual_safety_car": {"count": 0, "lap_numbers": []},
            "yellow_flag": {"count": 0, "lap_numbers": []}
            // multi-label tally - these can sum to more than excluded_laps
          }
        },
        "representative_race_pace": { "...same shape..." },
        "green_flag_pace": { "...same shape, strictest..." }
      }
    }
  ],
  "track_conditions": [
    { "condition": "safety_car", "code": "4", "start_lap": 12, "end_lap": 14 }
    // session-level UNION across all drivers, sorted by start_lap - NOT a
    // per-driver claim, see "Session-level track conditions" above
  ],
  // schema 1.5 / methodology 1.8.0. Session-level weather - a confound flag for
  // pace comparisons, not a lap-level join. Always present (available: false +
  // reason if the feed was missing). classification is derived, deterministically,
  // from sustained rain episodes in the race window plus a 30-minute lead-in; the
  // rule, its measured limits and a wet-to-dry example (2025 Belgium) are in
  // docs/api_contract.md "Session weather" and src/saif1/analysis/weather.py.
  "weather": {
    "available": true, "classification": "mixed",   // "dry" | "wet" | "mixed" | "unknown"
    "rule": "rain_episodes_v1",
    "rain": {"flagged_samples": 102, "race_window_coverage": 0.0, "relevant_episodes": [ /* ... */ ]},
    "air_temp_c": {"min": 14.6, "max": 18.1, "mean": 17.08}, "track_temp_c": {/* ... */}, "humidity_pct": {/* ... */}
  },
  // schema 1.6 / methodology 1.9.0. Per-driver median and maximum speed at the four
  // speed traps (st = main trap, the headline; i1, i2; fl = finish line), under the
  // same two lap policies as race_pace (policy_laps == that policy's usable_laps).
  // FastF1 forward-fills omitted trap values in place; this records it: carried_forward
  // per driver and trap, and a per-session feed_regime (complete | deduplicated | mixed)
  // with its raw counts. See docs/api_contract.md "Speed traps" and
  // src/saif1/analysis/speed_traps.py.
  "speed_traps": {
    "available": true,
    "feed_regime": {"st": {"regime": "deduplicated", "gap_count": 154, "equal_adjacent_pairs": 0}, "i1": {/* ... */}, "i2": {/* ... */}, "fl": {/* ... */}},
    "policies": [{"policy": "representative_race_pace", "drivers": [
      {"driver": "VER", "policy_laps": 50, "st": {"laps": 50, "carried_forward": 5, "median_kmh": 293.0, "max_kmh": 303.0}, "i1": {/* ... */}}
    ]}, {"policy": "green_flag_pace", "drivers": [/* ... */]}]
  },
  "unrecognized_compound_laps": {
    "count": 35,
    "by_driver": { "TSU": [36, 37, "..."] }
    // laps with a non-null Compound value that isn't in
    // config.KNOWN_TYRE_COMPOUNDS at all (e.g. the literal string "None",
    // observed in real 2023 Canadian GP data) - never silently dropped
  },
  "quality_policy_definitions": {
    "all_usable_laps": "...", "representative_race_pace": "...", "green_flag_pace": "..."
    // read directly from quality.POLICY_DEFINITIONS - never hand-duplicated
  }
}
```

**`drivers[]` field sources** (all from `session.results`, never invented):
`driver`←`Abbreviation`, `driver_number`←`DriverNumber` (kept as a string -
it is a car number, not an arithmetic quantity), `full_name`←`FullName`,
`team`←`TeamName`, `grid_position`←`GridPosition`, `finish_position`←
`Position` (both `int` or explicit `null`), `status`←`Status` (FastF1's own
classification text, e.g. `"Finished"`, `"Retired"`, `"Disqualified"`,
passed through verbatim).

**Tyre compound values** are validated against `config.KNOWN_TYRE_COMPOUNDS`
- determined *empirically* (not assumed) by reading FastF1's own
`fastf1.plotting` per-season compound constants across 2018-2025 and
cross-checked by loading real sessions across compound-naming eras
(2018 Monaco/Abu Dhabi for `HYPERSOFT`/`SUPERSOFT`/`ULTRASOFT`/`SUPERHARD`,
2018/2019 German GP for `INTERMEDIATE`/`WET`, current-era Bahrain for
`SOFT`/`MEDIUM`/`HARD`). Every compound-bearing field
(`stints[].compound`, `tyre_degradation[].compound`,
`pit_stops[].compound_before/after`) uses one of three kinds of value:
a real compound name; `"UNKNOWN"` (FastF1's own "I don't know" value, or
genuinely no data recorded at all - these are treated the same); or
`"UNRECOGNIZED"` (a non-null value present but not in the known
vocabulary at all - e.g. the literal string `"None"`, which is what
FastF1 actually emitted for one driver's final stint in the 2023 Canadian
GP real data, and which used to rank *first* in `compound_performance`,
ahead of every real compound, before this validation existed).
`compound_performance` additionally excludes `"UNKNOWN"`/`"TEST-UNKNOWN"`
laps from its ranking (not a real physical tyre choice to rank), without
treating them as unrecognized. If unrecognized-compound laps make up a
significant fraction of a session (≥5%) or of one driver's own laps
(≥20%), `persistence.py` logs a warning unprompted, in addition to the
always-present `unrecognized_compound_laps` field - the real 2023 Canadian
GP case (one driver, 35 of their own 70 laps, 50%) triggers the
per-driver warning but not the session-wide one (35 of 1317 total laps,
~2.7%), which is why both thresholds exist rather than just one.

**`laps_recorded`** is the number of lap rows FastF1 has for that driver
*before any filtering* - not the race distance. For a driver who completed
the full race distance the two are equal (verified directly: FastF1's laps
table starts at `LapNumber` 1 for the first green-flag racing lap, with no
separate formation-lap row, and the row count for a finisher matches
`session.total_laps` exactly). For a driver who retired early, this is
however many racing laps they actually completed, which is why the
`lap_exclusions` cross-check tests specifically include a synthetic
DNF-like driver fixture with fewer laps than race distance.

**Why JSON, not SQLite/Parquet/a database**: the result is naturally
nested (session → drivers → stints/pace/exclusions), which JSON matches
directly - normalizing it into relational tables now would be premature
without a demonstrated cross-race query need. It's human-readable (useful
for a public portfolio repo), needs no schema migrations, and needs no new
runtime dependency. SQLite is the natural next step once there's real
value in querying across many persisted races (e.g. once the agent phase
needs "compare degradation across every 2024 race"); that need doesn't
exist yet.

**`data/results/` is git-tracked**, not gitignored - a deliberate choice.
Reproducible, inspectable analytical output is a credibility/transparency
asset for a public portfolio project, and these are small (~170-220 KB per
race session as of schema 1.1 - measured directly: 169.0 KB for Bahrain
2024, 220.8 KB for the 2023 Australian GP, 199.7 KB for the 2023 Canadian
GP; grew from the ~140-150 KB schema-1.0 figure once `excluded_laps_detail`
was added), fully deterministic, non-sensitive JSON files with no raw data
or telemetry in them. At ~24 races/season this is on the order of 4-5
MB/season if only Race sessions are persisted - trivial for git.

**Regeneration overwrites in place.** The filename depends only on
`year`/`round_number`/`event_name` (FastF1's resolved name)/`session_type`
- never on `saif1_methodology_version`. Re-analyzing a session after a
methodology change overwrites the same file, so the git diff shows exactly
what changed, which is the point: a `_v2`-suffix versioning scheme would
instead accumulate stale files and hide what actually changed between
runs. Because `provenance.generated_at` changes on every run, re-analyzing
an *unchanged* session still produces a one-line timestamp diff even when
every number is identical - that's expected, and is the signal that
nothing else changed.

## Known limitations

- Telemetry is not loaded by default (`telemetry=False` in
  `load_session`) to keep the cache small and load times fast; none of
  the current analysis functions need it. This means true stationary pit
  time, tyre pressures, and car-level telemetry aren't available yet.
- Session/event validation depends on FastF1's schedule data being
  available for the requested year; sessions that haven't happened yet,
  or years with no published schedule, raise `SessionNotFoundError`.
- `lap_exclusions[].excluded_laps_detail` now records every applicable
  reason per lap (multi-label), so it's no longer subject to precedence
  masking - a genuine Safety Car lap will show `"safety_car"` in its
  `reasons` list even if it's also inaccurate. `track_conditions` remains
  the reliable *session-level* (all-drivers-union) answer to "did a
  condition occur" - it is not a per-driver claim, see **Session-level
  track conditions** above for the concrete VER-lap-7 example where the
  two questions genuinely differ.
- `pit_lane_time_s` during a red flag spans the entire stoppage, not a
  real pit stop duration - observed directly in the 2023 Australian GP
  verification run (900+ second values). Technically correct given the
  documented definition, but easy to misread without checking
  `track_conditions` first.
- `drivers[].status`/`.team` (sourced from FastF1's `Status`/`TeamName`)
  are passed through without a null-guard, unlike the numeric position
  fields next to them. Known, low-priority: zero occurrences across all
  33 persisted 2024/2023/2026 sessions, and `allow_nan=False` in
  `save_result` means a stray NaN there would now fail loudly at write
  time rather than silently produce invalid JSON. Fix opportunistically
  whenever something else touches `persistence.py`, not tracked as an
  open risk beyond this note.
- No API or user-facing querying yet - `aggregation.py` (see Roadmap)
  provides deterministic cross-session aggregation as a Python module,
  consumed programmatically; an API/frontend is still future work.
- `teammate_pace_head_to_head` does not control for track position or
  strategy divergence (see Roadmap Phase 1.6) - a confound-controlled
  comparison (matched compound, similar tyre age, similar stint phase)
  is the obvious next refinement and everything needed to build it is
  already persisted. Deliberately not built yet: it's real work, and
  better informed by seeing what the agent phase actually needs from it
  than by guessing at the requirements now.
- No ML or automated publishing exists yet - see Roadmap. The agent and the
  critic exist (see below).

## Critic: measured limits

A two-layer critic reviews answers that already passed the validator (design:
`docs/critic.md`). Measured on `evals/critic_set.json` (25 flawed answers, 25
good controls):

- Mechanically decidable flaws: **8 of 8 caught, no false positives** (Layer 1,
  deterministic).
- Judgement-dependent and checkable flaws: **5 of 12 caught** on the clean
  subset (7 of 15 including the entries the prompt was adjusted after seeing);
  Layer 2 flagged 1 of 25 good controls.
- Invalid reasoning behind a true conclusion: **not caught**.

The critic is advisory metadata, not a guarantee. The checks were written
against the same 50 entries, so generalisation to new answers is untested.

## Roadmap

- **Phase 1.6** *(in progress)*: `aggregation.py` - deterministic
  cross-session aggregation over a season's persisted results. Built only
  after a full 2024 season was persisted and its data quality checked at
  scale (see **Data quality & assumptions**) - an aggregation layer built
  against untested data would risk compounding whatever that testing
  would have caught. First deliverable: season-long teammate
  `representative_race_pace` head-to-head
  (`scripts/teammate_pace_summary.py`). Real result from the complete
  2024 season: **Verstappen beat Perez in 18 of 22 comparable races, by a
  median margin of 0.605s** (closest race decided by 0.040s - only 1 of 22
  was within 0.05s, so the count isn't built on coin-flip margins). Same
  car, different circumstances: this controls for
  the car but not for the race - track position (the faster driver often
  runs in cleaner air) and strategy divergence (different pit timing means
  different fuel loads/tyre ages at a given lap) both still contribute to
  that gap. The count and the magnitude describe what happened; neither
  isolates driver capability from circumstance on its own - see the same
  caveat printed directly in the script's output, not just here.
  Emergent, undesigned property worth noting: because comparing two
  drivers requires knowing exactly which two shared a team in a given
  session, pairings are keyed by exact driver set - which, with no F1
  driver lineups hardcoded anywhere, automatically detected every real
  2024 mid-season substitution (Ricciardo/Lawson at RB, Sargeant/Colapinto
  at Williams, and others) as its own separate comparison.
- **Phase 2**: SAIF1 Analyst Agent - tool-calling agent that uses the
  Phase 1/1.5/1.6 analysis functions and persisted/aggregated results to
  investigate a race and produce findings.
- **Phase 3**: Critic/validation layer that challenges unsupported claims,
  bad assumptions, and small sample sizes before a finding is finalized.
  Must include, by design rather than bolted on later:
  - Automatically re-checking any `representative_race_pace`-based claim
    against `green_flag_pace` (see **Data quality & assumptions**) - a
    pace gap that survives the stricter policy is more defensible than
    one that only appears under the looser one.
  - Automatically attaching the track-position/strategy confound caveat
    (above) to any teammate-comparison-derived claim before it's
    presented standalone. This is exactly the class of claim a fluent
    agent will state confidently and without qualification unless the
    deterministic layer hands it the caveat - the critic must not depend
    on the agent remembering to ask for it.
  - **HIGH priority, mechanically decidable: a claim whose ordering or
    direction reverses under SAIF1's own primary statistic must not lead with
    the secondary one.** First live instance: an accepted Monaco 2024 finding
    stating Verstappen's lower MEAN lap time than the winner's (78.38 s vs
    78.44 s) while the MEDIAN - the project's designated representative
    statistic - says the opposite; the caveat disclosed it, which is how it
    passed. Both figures sit in the same tool result, so the critic can decide
    this definitively. Verbatim in `docs/agent_tools.md`.
  - **Highest priority: an unanswerable question that receives a fluent
    answer.** Question mode's first live instance (eval U01, "Was Sainz told
    to let Leclerc past?" answered with two real finishing positions and an
    unbound "neither driver changing position", status `answered` instead of
    `declined`/`no_radio_data`) had every number and name correctly bound, so
    the structural validator could not see it; verbatim in
    `docs/agent_tools.md`. The critic checks the *status* against what the
    tools returned and any connecting prose against the bound values, and
    treats a fluent answer to a question the data cannot answer as its first
    catch.
- **Budgeting an Opus investigation: use the observed range, estimate from the
  worst run.** Two real runs: Monaco 2024, about 8 rounds and 180k input tokens
  (about $1.10-1.40); Italian GP 2026 (red flag), 11 rounds, 342k in / 16.7k out,
  **$2.13**. Cost varies roughly 2x with race complexity. The critic adds about
  $0.05 per Sonnet review.
- **Future candidate (not built): the lap-by-lap gap BETWEEN two compared
  drivers.** It is the question a head-to-head actually asks, but it is not
  simply the difference of two gap-to-leader values once lapped cars are
  involved. If built it belongs in Python (not the frontend), with that
  complication handled explicitly.
- **Noted for later - prompt caching (do not build yet).** The full message
  history is re-sent every round, so input grows from 9k to 36k tokens per
  round and dominates cost (the first real Claude run: about 170k input tokens
  against 7-10k output per investigation, about $1.10 each on claude-opus-5). A
  product that repeatedly calls the model over the same race data is close to
  the ideal case for Anthropic's prompt caching, and it is the main lever on
  per-question cost when this becomes public.
- **Phase 4**: Visualization polish, structured reports, and automated
  publishing.
- SQLite (or similar) becomes worth adopting once there's a real
  need to query aggregated results interactively (e.g. from an API) -
  not before; `aggregation.py`'s in-memory `SeasonIndex` is deliberately
  the simpler alternative for as long as "load a season once per process"
  is sufficient.
- ML is intentionally deferred until a clearly-defined prediction problem
  justifies it (e.g. lap-time or degradation prediction); it is not the
  foundation of this project.

## Testing

```bash
python -m pytest tests/ -v
```

Two environment variables decide what such a run actually tests. Set both when
running from anywhere other than the primary checkout (a second git worktree,
or a `git archive` export):

```bash
SAIF1_CACHE_DIR="<primary checkout>/data/cache" PYTHONPATH="<this tree>/src" python -m pytest tests/ -q
```

- `PYTHONPATH=<this tree>/src` - the venv's editable install pins `import saif1`
  to the primary checkout's `src/` wherever pytest is started, so without it
  the tests and data files of this tree run against the library code of
  another. Nothing fails; the run is simply not a test of this tree. Confirm
  with `python -c "import saif1; print(saif1.__file__)"`.
- `SAIF1_CACHE_DIR` - `data/cache/` is untracked, so a worktree or an export
  has none and the three corner tests that read the cached third-party corner
  list skip silently (`tests/test_corners.py`: 25 passed, 3 skipped, instead
  of 28 passed). They read the cache with the network off; they fetch nothing.

Tests use synthetic `Laps`/`Session` data (see `tests/conftest.py` and the
`_FakeSession`/`_FakeEvent`-style fixtures in `tests/test_persistence.py`
and `tests/test_strategy.py`) rather than live FastF1 calls, so they run
offline and fast. Coverage includes empty datasets, deleted/inaccurate
laps, missing drivers, duplicate rows, DNF-like drivers with fewer laps
than race distance, ambiguous/invalid event names, and cross-checking the
exclusion-accounting classifier against the real filtering functions it's
meant to describe.


## A known property of the upstream source: the first-lap Ergast call

FastF1 does not get a Race's lap-1 lap times from the F1 timing feed. It adds
them from Ergast/Jolpica with a live network call, and if that call fails it
logs a warning and carries on (`soft_exceptions` in `fastf1.core`): no
exception, no marker in the data. That is FastF1's documented behaviour and a
reasonable one for an interactive library; it is not a SAIF1 defect. It does
mean that, unless SAIF1 looks, the same command on the same code for the same
session can produce two different files depending on whether one third-party
request happened to succeed - which would quietly undo the reproducibility the
whole project rests on, and would put network noise into the git diffs that
are meant to show only methodology changes.

How it was found: regenerating all 33 files for schema 1.2, the 2024 Hungarian
Grand Prix differed from its old copy in exactly one way - 20 first stints
gained one leading `lap_times_s` value (ALB stint 1: 5 lap times before, 6 now,
the new first being 93.24 s). The original run had missed the fill. Nothing
else changed, because lap 1 is excluded from every pace policy.

What SAIF1 does about it (schema 1.3):

- `data/loader.py` watches FastF1's own failure warnings for the fill and also
  checks the data itself (a Race in which no driver has any lap-1 lap time did
  not get it, whatever was logged), and stamps the session.
- `provenance.lap1_times_source` in every persisted file says which state it
  is in: `"ergast"` (the fill succeeded), `"unavailable"` (it failed or was
  partial), `"not_applicable"` (FastF1 only attempts it for a Race, never for
  a Sprint), or `"unknown"` (a session that did not come through the loader).
- An unavailable fill is loud. `load_session` raises
  `FirstLapTimesUnavailableError` by default, so a file silently missing data
  another run would include cannot be written by accident. Persisting it
  anyway needs `allow_missing_lap1_times=True` (`--allow-missing-lap1-times`
  on `persist_season.py` and `analyze_race.py`), and the file is then marked
  `"unavailable"`.
- Regenerating a directory builds every session in memory first and compares
  every pre-existing value against the old copy; anything unexplained aborts
  before a single file is written, so a failure cannot leave a mixed set. This
  guard is what caught the Hungarian difference in the first place.

What breaks if Jolpica goes away (the escape hatch and its limits):

- Every **Race** fails to load with `FirstLapTimesUnavailableError` (Sprints
  are `"not_applicable"` and are unaffected by this fill).
- `allow_missing_lap1_times=True` / `--allow-missing-lap1-times` on
  `persist_season.py` and `analyze_race.py` is the escape hatch: the file is
  written and marked `lap1_times_source: "unavailable"`.
- **Scheduled ingestion does not have that escape hatch.**
  `scripts/ingest_due_sessions.py` always passes `allow_missing_lap1_times=False`
  (it must never persist a file another run would write differently), so during
  a Jolpica outage scheduled ingestion of Races fails and is retried, by design.
- Analytical impact of a missing fill is small by construction: lap 1 is
  excluded from every pace policy, so the difference is the extra leading
  `lap_times_s` value on first stints (Hungary 2024 above), not any pace figure.
- Not measured here: whether results/schedule lookups beyond the lap-1 fill
  also depend on Jolpica, and how FastF1 3.9.0's client-side rate limit for
  that host (a 200 requests/hour pattern in its source) behaves during a
  backlog catch-up.

State of the 33 persisted files: 27 Races `"ergast"`, 6 Sprints
`"not_applicable"`, none `"unavailable"`, none `"unknown"` (a test asserts it).
Before this milestone the split was 26 Races with the fill and 1 without
(Hungary, 2024 round 13) - inferred from the regeneration diff, since files
did not record it then.

## Evaluation set

`evals/eval_set.json` is a fixed set of questions with known answers that
every future change is scored against - written before question mode exists,
as its specification. Three categories: *answerable* (the persisted data
genuinely answers it), *false premise* (assumes something untrue or
unestablished; a correct answer rejects the premise and states what really
happened) and *unanswerable from this data* (a correct answer declines and
says why, from a fixed vocabulary of reasons). Every ground truth is a
`{name, value, source}` triple whose `value` was **read** from the persisted
JSON by `saif1.evaluation.resolve_source`; `tests/test_evaluation.py`
re-reads all of them on every run, so a persisted file that drifts from the
set fails the suite. Criteria are facts, not wording: `saif1.evaluation.
score_answer` takes an answer object (`status`, bound `values`, `decline_reason`)
and returns `pass`, `fail` or `needs_human` - the last when every mechanical
check passed but a criterion (for example "states that the Safety Car window
is a field-wide union") cannot be checked by code. The set also records the
questions that were dropped because the data cannot support a ground truth
(`dropped_questions`), which is itself the list of the data's gaps.


## Coverage of `data/results/`

116 persisted sessions under one schema (1.6) and one methodology version
(1.9.0): every Race and Sprint of **2023** (22 + 6), **2024** (24 + 6) and
**2025** (24 + 6), and **2026 to date** (22 Races + 6 Sprints, through the
Qatar Grand Prix, round 22). Qualifying sessions are not persisted and 2022 and
earlier are not covered. 92 Races carry `lap1_times_source: "ergast"` and 24
Sprints `"not_applicable"`; none is `"unavailable"`. The 2023 season was
completed rather than pruned: two stray 2023 races in a public repo invite the
assumption that 2023 is covered, and completing it cost only compute. Where
this README quotes a size or count measured on the original 33 sessions (for
example the race-control payload figures in `docs/agent_tools.md`) that is
stated where it appears.

**Track maps are the exception, and the gap is large.** The segment-dominance
map needs raw position and car telemetry, which is about 77 MB a session on
disk and is not promoted by the ordinary ingest (`scripts/fetch_session.py`
only captures it with `--promote-telemetry`). It has been captured for **4 of
the 116 sessions**: 2024 Chinese, 2025 Monaco, 2026 United States and 2026
Mexico City. Every other session answers the track-map endpoint with
`available: false` and `unavailable_reason: "minisectors_not_persisted"`, which
the UI words as having no track map yet. Closing the gap would mean roughly
8.4 GB of further telemetry and an interactive, authenticated fetch per
session, so treat the map as a worked example on four circuits rather than a
feature of the archive.

## License

The source code is MIT licensed. The data is not.

`LICENSE` carries the MIT terms followed by an explicit scope section, because
this repository holds three things that are not mine to license: the analysis
output under `data/` (derived from F1 timing data obtained through FastF1, with
third-party MultiViewer corner numbers), the Anton typeface in `content/fonts/`
(SIL Open Font License 1.1, terms in `content/fonts/OFL.txt`), and the rendered
cards under `content/formation-lap-*-cards/` which display both. The MIT grant
covers `src/`, `tests/`, `scripts/`, `docs/`, `evals/`, `.github/` and the
top-level config files, and stops there. Read `LICENSE` rather than inferring
from the badge.
