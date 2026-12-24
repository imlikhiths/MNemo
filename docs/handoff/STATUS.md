# STATUS — Mnemo / ENGRAM (last checked 24 December 2026)

Read this first. Each line has evidence you can open. "UNVERIFIED" means the previous agent could not check it.
Steps in detail: `RUNBOOK.md`. Background and numbers: `KNOWLEDGE.md`.

## The three facts that matter most

1. **The system is frozen and the final test has NOT been run.** `python -m evaluation.freeze` prints "Everything is
   as it was frozen." (checked 24 Dec on branch `handoff`, built from `evaluation` at commit `10541c6`). The final test
   must run exactly once.
2. **The main mode in the frozen plan is "the gate chooses the windows".** Amendment **A5** (18 Dec, commit `10541c6`,
   `docs/evaluation_plan.md`) makes Mnemo = ENGRAM-chosen: HOI-TCN v2 (≥ 0.55) or Intake-TCN (≥ 0.500) or a 20 s
   heartbeat chooses which windows Qwen describes. Describing every window (ENGRAM-cov) is reported only as the
   ceiling. `evaluation/final_analysis.py` uses `MAIN = "engram-chosen-cov"`. The 17 Dec guide-update doc that says
   "the full diary of every window" was written before A5 and is **out of date**. The architecture page of 18 Dec is
   correct.
3. **Blocked on the team:** no question file (H1) and no judgement file (H2) has reached the laptop. Searched on
   24 Dec: `~/Documents`, `~/Downloads`, `~/Desktop`, `evaluation/sets/` — no `questions_*.json`, no `moments_*.json`,
   no `evaluation/sets/human_questions.json`, no `evaluation/sets/human_moments.json`. **MISSING.**

## Table

| Task (TODO id) | State | Evidence | Owner | Next action |
|---|---|---|---|---|
| Evaluation plan, test sets locked | done | `docs/evaluation_plan.md` (27 Nov, `ae3b8a6`), `evaluation/sets/*.json`, `tests/test_eval_sets.py` | — | none |
| Prompt chosen (G0) | done | `evaluation/gate_results/g0.md`: lines-v3, 175 vs 114 above luck | — | none |
| State memory (D2) | done | `evaluation/gate_results/state_memory.md`: 0.86 vs 0.71 | — | none |
| HOI-TCN v2 trained, threshold 0.55 (M1–M3, G2) | done | `evaluation/gate_results/g2.md`; weights `models/small/gate_seed0.pt` (laptop only) | — | none |
| Intake-TCN (I1–I2, G1) | done | `evaluation/gate_results/g1.md`, `intake_input.md`; `models/small/intake_pictures_seed1.pt` | — | none |
| Own diary writer (D4) | done, not kept | `evaluation/gate_results/writer.md` (−7 kitchen actions, range −47 to +30) | — | report as negative result |
| Answering, "can't tell", wordings (A1–A3, A6, A8, A9) | done | `answers_balanced.md`, `a6.md`, `a9.md` in `evaluation/gate_results/` | — | none |
| Medicine set aside (I3, A0.13, A0.17) | done (title left for W2) | plan A0.13, A0.17 | Likhith + guide | choose title in W2 |
| System frozen (E3) + refreezes A3, A4, A5 | done | `evaluation/frozen.json` (50 code files, 5 models, 42 settings); commits `d47530d`, `dc0bf48`, `bd6c38f`, `10541c6`; A5.1 and A5.2 on branch `handoff` | — | keep frozen |
| Rehearsal on validation (E3b) | done | `evaluation/gate_results/endpoints_preview_rehearsal.md`, commit `16f4d1b`: 56/56 jobs | — | none |
| Feature checker (F3) | done | `tools/check_features.py`, commit `61a83d6` | — | none |
| Final analysis code (S1) | built, frozen; test run pending | `evaluation/final_analysis.py`, `tests/test_final_analysis.py`, `evaluation/gate_results/final_analysis_val.md` | agent | run once after E4 |
| Path for the people's questions (H1 code, A3) | built, frozen | `evaluation/typed.py`, `tests/test_typed.py`, commit `dc0bf48` | agent | make job file when questions arrive |
| Left-open alerts code (S3, A4) | built, frozen; test run pending | `evaluation/alerts.py`, `evaluation/gate_results/alerts_val.md` | agent | run once after E4 |
| Team-file checker (`kit check`) | done 24 Dec | `evaluation/human/kit.py`, `tests/test_human_kit.py` | — | use on arrival |
| Kaggle-run checker | done 24 Dec | `tools/check_runs.py`, `tests/test_check_runs.py`; the rehearsal run checks as 56/56 COMPLETE | — | use after every GPU run |
| Freeze watches the people's files | done 24 Dec | `evaluation/freeze.py` (`PEOPLE_FILES`, `jobs_sha`): empty until they arrive, then they must be frozen with A6 | — | RUNBOOK step 7 |
| Kitchen test features (F5, part 1) | done | commit `96e0f4f`: 8 sessions, 100 clips, 145 picture files, all pass F3 | — | none |
| Charades-Ego test picture features (F5) | done | 760 files in `~/Documents/Engram/datasets/features/clip`, pass F3 (`--only pictures`) | — | none |
| Charades-Ego test hand features (F5) | **not started** | `datasets/features/test/charades_sessions/` does not exist | agent (laptop, plugged in) | RUNBOOK step 3 |
| `engram-adl` Kaggle dataset (H0) | made (UNVERIFIED) | Likhith reported on 17 Dec that he ran `colab/home_videos.ipynb` and has the dataset; the agent could not see Kaggle | Likhith | share with Sneha, Avinash, Sathwik, Akshitha; RUNBOOK step 1 |
| ADL test features (F5, part 2) | **not started** | no `test_features_home_0.zip` in `~/Downloads` | Likhith (Kaggle) | RUNBOOK step 2 |
| 200 questions on P_01–P_20 (H1) | **MISSING** | no file on the laptop (searched 24 Dec); due date was 18 Dec | Sneha (P_01–P_10), Avinash (P_11–P_20) | RUNBOOK step 4; authorship check (see below) |
| Judgements of 365 moments (H2) | **MISSING** | no file on the laptop | Sathwik, Akshitha | RUNBOOK step 5 |
| Final test diaries (E4, part 1) | not started; waits for F5, H1, H2 (plan order) | `evaluation/jobs/test.json` (526 jobs) | Likhith (Kaggle) | RUNBOOK step 8 |
| Windows chosen by the gate on test (A5) | not started; needs test diaries + all features | `evaluation/window_choice.py` | agent | RUNBOOK step 9 |
| Final test answers (E4, part 2) | not started | `evaluation/jobs/test-answers.json` (827 questions) | Likhith (Kaggle) | RUNBOOK step 10 |
| Main results (S1), alerts (S3) on test | not started | — | agent | RUNBOOK step 12 |
| Cost and waiting time (SE3, part of S2) | built, frozen (A5.1); test run pending | `evaluation/cost.py`, `tests/test_cost.py`, `evaluation/gate_results/cost_val.md` | agent | run once after E4 (step 13) |
| Blind judging sheet for answers in words (H5 tool, A5.2) | built, frozen | `evaluation/human/judge_answers.py`, `evaluation/human/answers.html`, `tests/test_judge_answers.py` | agent makes the sheet; two teammates judge | RUNBOOK step 11, after the test answers |
| Other results (S2 rest), mistakes (S4), diary-line judging (H3) | not started | TODO.md S2, S4, H3 | agent + team | RUNBOOK step 13 |
| Time phrases measured (A5/H4: 150 phrases) | not started | TODO.md A5, H4 | team (UNVERIFIED who) | optional; RUNBOOK step 13 |
| Hand-contact baseline (M4) | not started | TODO.md M4 | Sathwik | optional, or a written reason in the paper |
| Paper rewrite (W2), reply to review (W4), related work (W3) | not started | only the October draft exists (`~/Documents/Engram/paper/engram_paper.tex`) | Likhith + agent; W3 Sneha | RUNBOOK step 14 |
| App: final system + HOI-TCN v2 + Intake-TCN gate + memory alerts (APP1, APP2) | not started | app gate still uses the old `models/hoi_tcn.pt` (`software/services/trigger/app.py`) | agent | RUNBOOK step 15 |
| App privacy (APP3) | not started | TODO.md APP3 | Akshitha | — |
| Upright video too slow (V4), laptop speed/energy (V2) | not started | TODO.md V4 (after E4), V2 (needs admin rights for power counters) | agent | after E4 |
| Merge `evaluation` into `main`, README (R2) | not started | — | agent, Likhith approves push | after the paper |
| Guide decisions | **waiting** | confirm A5 main mode; one environment (home); caregiver questionnaire with ethics; Avishkar event and rules | Likhith asks the guide | MY_CHECKLIST part A |

## Authorship of the people's questions (must be checked)

The plan (section 7, A0.3) says the 200 questions are written by team members who **watched the video before seeing
any Mnemo output**. No question file has been received, so who wrote the P_11–P_20 set (Avinash's half) is
**UNVERIFIED**. When the files arrive: ask each writer, in writing, whether any question, answer or time was drafted by
an AI tool. If yes, a team member must check each such question against the video, and the paper must say so
(RUNBOOK step 4). Never generate these questions with AI.

## Git state

- Research repo `imlikhiths/MNemo`: branch `evaluation` = `10541c6` on GitHub. Kaggle notebooks clone **`evaluation`**,
  so anything Kaggle needs must reach that branch. This handoff is on the local branch `handoff` (made from
  `evaluation`), not pushed. Before RUNBOOK step 7, bring it into `evaluation` with Likhith's OK:
  `git switch evaluation && git merge --ff-only handoff`, then push `evaluation`.
- Tests: 452 passed on 24 Dec (`.mnemovenv/bin/python -m pytest -q`).
- App repo `imlikhiths/mnemo-software`: branch `shared-answers` pushed, not merged into `main`.
