# journal/

This folder holds the study for the journal version of ENGRAM.

- `analysis_plan.md` is the plan, frozen on 2026-11-27 before any test run: questions, data, systems, endpoints,
  statistics, and the decisions made on validation data. Read it first.
- `sets.py` builds `sets/*.json`, the frozen validation and test sets. They are committed and never re-drawn.
- `sets/SUMMARY.md` gives counts per set.

To rebuild the sets and check that they are unchanged:

```
python -m journal.sets --epic data/demo --charades data/charades_ann/CharadesEgo \
    --adl ~/Documents/Engram/datasets/ADL/ADL_annotations --checkpoint models/hoi_tcn.pt --out journal/sets
git diff --stat journal/sets      # must be empty
python -m pytest tests/test_journal_sets.py
```

The data is not in the repository:
- EPIC-KITCHENS-100 annotations: GitHub `epic-kitchens/epic-kitchens-100-annotations`.
- Charades-Ego: AI2.
- ADL: `web.cs.ucdavis.edu/~hpirsiav/papers/ADLdataset/`.
