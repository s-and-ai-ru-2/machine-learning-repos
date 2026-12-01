# R43-T042: Prevent split leakage

This check uses the six fictional records in `fixture.json` and a fixed manifest:
train `[t1,t2,t3,t4]`, validation `[t5]`, and test `[t6]`. Repeated manifest
generation returns the same IDs. The fixture has no group, user, or timestamp
fields; the validator rejects cross-split group/user overlap if those fields are
added and enforces chronological boundaries when timestamps are present.

The records are a pipeline fixture, not a real news corpus. Results must not be
presented as real-world or clinical performance.

Run from the repository root:

```sh
python3 -m unittest discover -s 'projects/data-analysis/Sentiment Analysis - Dow Jones (DJIA) Stock using News Headlines/course-checks/r43-t042' -p 'test_*.py'
```