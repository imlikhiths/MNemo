# How ENGRAM is evaluated

The plan is in `docs/evaluation_plan.md`. It was frozen on 2026-11-27, before any test run, and lists the questions,
data, systems, endpoints, statistics, and the decisions made on validation data only. Later changes are listed in it
as dated amendments.

## Where the parts are

| Part | File |
|---|---|
| Frozen validation and test sets (seeded, committed, never re-drawn) | `evaluation/sets.py` → `evaluation/sets/*.json` |
| Recordings and sessions in session time, simulated camera-off blocks | `evaluation/recording.py` |
| Ground truth from EPIC-KITCHENS-100, Charades-Ego and ADL annotations | `evaluation/truth.py` |
| Questions, expected answers, useful / unsafe / abstain scoring | `evaluation/questions.py` |
| Which windows each system describes (ENGRAM and the matched baselines) | `evaluation/selectors.py` |
| One diary per system with its own VLM calls (prompt-keyed cache) | `evaluation/diary_runner.py` |
| GPU job lists and the runner used on Kaggle | `evaluation/jobs.py`, `evaluation/run_diaries.py` |
| What is open or switched on: the true state, and how a memory is scored | `evaluation/state_probes.py` |
| The state memory (a probability per object) and how it is fitted | `modules/state_memory.py`, `evaluation/fit_state_memory.py` |
| Answers with the coverage rule ("can't tell" when the time was not seen) | `query/coverage_qa.py` |
| Baselines: LLoVi-style captions, the VLM asked directly | `evaluation/qa_baselines.py` |
| Small models v2 (HOI-TCN v2, intake detector) and their training | `model/small_tcn.py`, `model/train_small.py` |
| Perception stored per recording (features for any camera-off condition) | `model/perception_store.py` |
| Fetching the EPIC pieces | `tools/fetch_epic_sets.py` |
| Scoring the runs (gate G0 so far) | `evaluation/analyze.py` |
| Luck level: what the same diary lines find at wrong times | `evaluation/luck.py` |
| The three main results with their statistics (amendment A2) | `evaluation/final_analysis.py`, validation report `evaluation/gate_results/final_analysis_val.md` |
| "Left open" alerts: memory, the app's rule and captions (amendment A4) | `evaluation/alerts.py`, validation report `evaluation/gate_results/alerts_val.md` |
| The system freeze: every setting, prompt, code file and model file that decides a result | `evaluation/freeze.py` → `evaluation/frozen.json` |
| Mnemo's cheap mode: only the windows our small models choose are described | `evaluation/window_choice.py`, report `evaluation/chosen_moments.py` |
| Every answering system on the GPU; typed questions, as in the app | `evaluation/run_answers.py`; `query/ask.py` |
| The questions people write: the job file, how every system reads and answers them (amendment A3) | `evaluation/typed.py` |
| Are all feature files there and undamaged? | `tools/check_features.py` |
| Which code and packages made a result | `tools/version.py` |
| What people judge and write: visible moments, questions with true answers | `evaluation/human/` |
| Kaggle notebooks | `colab/epic_fetch.ipynb`, `colab/home_videos.ipynb` and `colab/test_features.ipynb` (CPU), `colab/diaries.ipynb` and `colab/answers.ipynb` (GPU) |

## Rebuild the sets and check that they are unchanged

```
python -m evaluation.sets --epic data/demo --charades data/charades_ann/CharadesEgo \
    --adl ~/Documents/Engram/datasets/ADL/ADL_annotations --checkpoint models/hoi_tcn.pt
git diff --stat evaluation/sets      # must be empty
python -m pytest tests/test_eval_sets.py
```

The data is not in the repository:
- EPIC-KITCHENS-100 annotations: GitHub `epic-kitchens/epic-kitchens-100-annotations`.
- Charades-Ego: AI2.
- ADL: `web.cs.ucdavis.edu/~hpirsiav/papers/ADLdataset/`.
