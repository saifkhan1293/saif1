# Decision record: publishing the repository

Recorded 2026-12-02, before the repository was made public.

## Decided

- **Git history is not rewritten.** The ingest commit log is part of the evidence for how the data is produced.
- **README states what the data is** (this project's analysis output computed from F1 live timing through FastF1, not a copy of the raw feed, which is not in the repository), that corner numbers are third-party MultiViewer data, and why ingestion runs on a local machine (the live-timing host blocks GitHub Actions IP ranges at the WAF layer, confirmed 2026-09-23). It deliberately does not say "not timing data": the files carry per-lap times, stints, pit stops and positions, and that is timing data.
- No licence disclaimer beyond that factual statement; licensing is the owner's decision, not an engineering one.

## Open: the `.gitignore` entry for new result files

The branch ignores `data/results/[0-9][0-9][0-9][0-9]_*.json`, so new session files are never added to git. Measured with a real experiment on the branch, not assumed:

- a new session-named file is not staged by `git add data/results`;
- a modified, already-committed result file IS staged (git's ignore rules do not apply to tracked files), so a re-ingestion pass of a committed session still produces a commit and a visible diff;
- `data/results/_ingest_status.json` is not matched and stays tracked.

The cost: ingest commits for brand-new races stop appearing in the log, and a fresh clone's API serves only the files already committed. The benefit: no new result files accumulate in a public repository. Whether that trade is worth it is the owner's call; the rest of this branch (the README section, this record) does not depend on it, and the one-line `.gitignore` change can be dropped without touching anything else.
