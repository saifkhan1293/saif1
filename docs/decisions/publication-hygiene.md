# Decision record: publishing the repository

Recorded 2026-12-02, before the repository was made public.

## Decided

- **Git history is not rewritten.** The ingest commit log is part of the evidence for how the data is produced.
- **README states what the data is** (this project's analysis output computed from F1 live timing through FastF1, not a copy of the raw feed, which is not in the repository), that corner numbers are third-party MultiViewer data, and why ingestion runs on a local machine (the live-timing host blocks GitHub Actions IP ranges at the WAF layer, confirmed 2026-09-23). It deliberately does not say "not timing data": the files carry per-lap times, stints, pit stops and positions, and that is timing data.
- No licence disclaimer beyond that factual statement; licensing is the owner's decision, not an engineering one.

## Decided: new result files stay in git

A `.gitignore` entry that stopped new session files being added to git was built and measured, then dropped (2026-12-02). Measured on the branch: a new session-named file is not staged by `git add data/results`; a modified, already-committed one still is; `_ingest_status.json` is unaffected. The cost was that ingest commits for brand-new races would stop appearing in the log, and a fresh clone would serve only the files already committed. The benefit was that no new result files would accumulate in a public repository, which buys little: 115 derived result files were already being published, so the exposure is qualitative, not a matter of volume. The ingest commit log, with its per-session diffs, is the evidence that the data is produced as described, so it stays complete. If that changes, the entry is one line in `.gitignore`.
