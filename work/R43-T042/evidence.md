# R43-T042 Check Evidence

- Input: `projects/data-analysis/Sentiment Analysis - Dow Jones (DJIA) Stock using News Headlines/course-checks/r43-t042/fixture.json`
- Fixture: six fictional records `t1`-`t6`, with the exact requested headline text and labels.
- Expected manifest: train `[t1,t2,t3,t4]`, validation `[t5]`, test `[t6]`; repeated generation is identical and all rows occur once.
- Expected failures: duplicate/overlapping IDs, cross-split group overlap, and non-chronological timestamp boundaries are rejected.
- Actual: all four unit tests passed; the expected manifest was identical on repeated calls and all contamination fixtures raised the specified `ValueError`.
- Command: `python3 -m unittest discover -s 'projects/data-analysis/Sentiment Analysis - Dow Jones (DJIA) Stock using News Headlines/course-checks/r43-t042' -p 'test_*.py'`
- Result: `Ran 4 tests ... OK` (nonzero test count; assertion mismatches make `unittest` exit nonzero).
- Tool version: Python 3.15.2.
- Interpretation: fictional pipeline verification only; not a real news corpus or performance claim.