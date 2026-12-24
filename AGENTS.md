# AGENTS.md — Mnemo / ENGRAM

**Read `docs/handoff/STATUS.md` first, every time.** Then read only the files your task needs: the owner's AI credits
are limited. `docs/handoff/RUNBOOK.md` has every remaining step; `docs/handoff/PROMPTS.md` has one prompt per task;
`docs/handoff/KNOWLEDGE.md` has the architecture, decisions and numbers.

## What this is

Mnemo (the paper calls it ENGRAM) is a chest-camera memory assistant. Two small models of ours, HOI-TCN v2 (hand
actions) and Intake-TCN (drinking, eating, medicine), choose which 4-second moments Qwen3-VL-4B describes. The
descriptions become a text diary; the video is deleted. Questions ("Did I drink anything after 9:10?") are answered
from the diary only. Goals: a Q1 journal paper (target: Expert Systems with Applications) and a demo app.
Owner: Likhith. Team: Sathwik, Akshitha, Sneha, Avinash.

The evaluation is pre-registered: `docs/evaluation_plan.md` was fixed before any test run, every later change is a
dated amendment (A0 … A5.2), and the system is frozen by fingerprints. **The final test has not been run.**

## Where things are

| Path | What |
|---|---|
| `docs/evaluation_plan.md` | the frozen analysis plan and every amendment. It decides; nothing else does |
| `TODO.md` | task list with ids (F5, H1, E4, S1 …) and the log |
| `docs/handoff/` | STATUS, RUNBOOK, KNOWLEDGE, PROMPTS, MY_CHECKLIST |
| `evaluation/` | evaluation code: `jobs.py` (job lists), `run_diaries.py` and `run_answers.py` (GPU), `final_analysis.py` (main results), `typed.py` (questions people write), `alerts.py`, `window_choice.py`, `cost.py`, `freeze.py` + `frozen.json`, `human/kit.py` (team files), `human/judge_answers.py` (blind judging) |
| `evaluation/sets/`, `evaluation/jobs/` | frozen recording lists and job files (`test.json`, `test-answers.json`) |
| `evaluation/gate_results/` | validation reports, the source of every validation number |
| `query/`, `search/` | answering (`ask.py`, `coverage_qa.py`, `time_phrases.py`) and diary search |
| `modules/` | Qwen describer (`vlm_logger.py`), state memory, hand and object detectors |
| `model/`, `intake/` | our small models, their features and training |
| `tools/` | `check_features.py`, `check_runs.py` (is a Kaggle run complete?), `make_notebooks.py` |
| `colab/` | Kaggle notebooks, generated: edit `tools/make_notebooks.py`, then `python -m tools.make_notebooks` |
| `tests/` | 452 tests (24 Dec), all passing |

**Not in git (on Likhith's laptop only):** `data/` (EPIC-KITCHENS and Charades-Ego label files), `models/` (our model
weights), `~/Documents/Engram/datasets/` (videos and features), `~/Documents/Engram/evaluation_work/runs/` (unpacked
Kaggle results), `~/Documents/Engram/backups/` (model backup with SHA256SUMS). Work on that laptop.
The app is a separate repo, `imlikhiths/mnemo-software` (local `~/Documents/Engram/software`, branch `shared-answers`).

## Setup (laptop, CPU only, Linux)

```bash
cd ~/Documents/Engram/mnemo
python3 -m venv .mnemovenv        # only if .mnemovenv is missing
.mnemovenv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2     # models are cached; there is no GPU
```

Run Python from the repo root as `.mnemovenv/bin/python -m <module>`. The shell is zsh: quote globs.

## Commands

| Task | Command | Good result |
|---|---|---|
| all tests (about 2 min) | `.mnemovenv/bin/python -m pytest -q` | all passed |
| still frozen? | `.mnemovenv/bin/python -m evaluation.freeze` | `Everything is as it was frozen.` |
| check team question files | `.mnemovenv/bin/python -m evaluation.human.kit check questions A.json B.json` | `no problems found` |
| check team judgement files | `.mnemovenv/bin/python -m evaluation.human.kit check moments A.json B.json` | `no problems found` + agreement |
| check feature files | `.mnemovenv/bin/python -m tools.check_features --stage test --sets <sets>` | `every file is there and undamaged` |
| is a Kaggle run complete? | `.mnemovenv/bin/python -m tools.check_runs diaries\|answers --jobs <job file> --runs <folders>` | `COMPLETE` |
| rebuild notebooks | `.mnemovenv/bin/python -m tools.make_notebooks` | only intended diffs in `colab/` |

GPU work runs on Kaggle (T4 x2), through the notebooks in `colab/`; they clone the GitHub branch `evaluation`, so
work done on another branch (for example `handoff`) must be merged into `evaluation` before Kaggle can use it.
Exact steps: `docs/handoff/RUNBOOK.md`.

## Rules (for every agent and every task)

1. **The final test runs once.** Never open, compute or peek at test results before all runs of an endpoint are
   finished. Never tune anything on test data. Never rerun the test to get a better number.
2. **Frozen files are not changed** (`evaluation/freeze.py` lists them; `python -m evaluation.freeze` checks them). If
   a frozen file has a real bug: stop, tell Likhith, write a dated amendment in `docs/evaluation_plan.md` with the
   reason, then `python -m evaluation.freeze --write "why"`.
3. **Never invent** questions, answers, timestamps, judgements, results or citations. Missing human work is marked
   MISSING. Never write or "fill in" the team's questions or judgements with AI.
4. **Report every result**, including where Mnemo loses. Validation numbers are labelled as validation.
5. **Never commit** passwords, tokens, `.env`, videos (`*.mp4`), `PROJECT CONTEXT BRIEF .md`, or label-derived
   training targets. Kaggle and Ego4D keys live only in Kaggle Secrets.
6. Mark anything you are unsure of as **UNVERIFIED**.
7. **Git:** work on a branch; plain-English commit messages; never add AI co-author or "Generated with" lines; ask
   Likhith before every push; never force-push.
8. Downloaded files (Kaggle zips): unpack into a new empty folder, never run code from them, read them with `python -I`.
9. Long CPU jobs only when the laptop is plugged in (`cat /sys/class/power_supply/AC*/online` prints 1), with `nice`.
10. Write docs and messages in plain, short English. Say what a command will do before running anything long.
11. When a task is done: run the tests, update `docs/handoff/STATUS.md` and `TODO.md` with the evidence (file, commit
    or number), then commit.
