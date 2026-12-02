# Decision record: publishing the repository

Recorded 2026-12-02, before the repository was made public.

## Decided

- **Git history is not rewritten.** The ingest commit log is part of the evidence for how the data is produced.
- **README states what the data is** (this project's analysis output computed from F1 live timing through FastF1, not a copy of the raw feed, which is not in the repository), that corner numbers are third-party MultiViewer data, and why ingestion runs on a local machine (the live-timing host blocks GitHub Actions IP ranges at the WAF layer, confirmed 2026-09-23). It deliberately does not say "not timing data": the files carry per-lap times, stints, pit stops and positions, and that is timing data.
- No licence disclaimer beyond that factual statement; licensing is the owner's decision, not an engineering one.

## Decided by the owner: new result files stay in git

The owner chose this explicitly, as a direct choice between keeping and dropping a `.gitignore` entry that would have stopped new session files being added to git: drop it, keep committing (2026-12-02). The entry was built and measured first, then decided against. The measurements are kept because they are expensive to rediscover:

- a new session-named file is not staged by `git add data/results`;
- a modified, already-committed result file IS staged, because git's ignore rules do not apply to tracked files. This is the load-bearing half: it is why a re-ingestion pass of a committed session produces a visible diff, which is how the "only the intended fields changed" story is checkable, under either choice;
- `data/results/_ingest_status.json` is unaffected.

Reasons for dropping it: ingest commits for brand-new races would have stopped appearing in the log, and a fresh clone would have served only the files already committed. The ingest commit log, with its per-session diffs, is the evidence that the data is produced as described, so it stays complete. The benefit of ignoring (no new result files accumulating in a public repository) is small: 115 derived result files were already being published, so the exposure is qualitative, not a matter of volume. If that changes, the entry is one line in `.gitignore`.
