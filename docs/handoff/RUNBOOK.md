# RUNBOOK — every remaining step, in the order the frozen plan requires

Read `STATUS.md` first. Each step says **who**, **inputs**, **do**, **expect**, **time**, **check** and **if it fails**.
"Agent" means the AI coding agent working on Likhith's laptop in `~/Documents/Engram/mnemo` (setup: `AGENTS.md`).
Times marked "estimate" are not measured. Kaggle limits (12 h per session, a weekly GPU quota of about 30 hours per
account) are UNVERIFIED for 2027: check them on Kaggle.

Order (from `docs/evaluation_plan.md` and `TODO.md`): features (F5) and the team's files (H1, H2) → freeze them →
final diaries (E4) → windows chosen by our gate → final answers (E4) → people judge answers in words (H5) → main
results (S1, S3) → other results (S2, S4, H3) → paper (W2–W4) → app and demo → backups → merge (R2).

Throughout: `PY=.mnemovenv/bin/python`, `export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2`, run from the repo root.
Kaggle notebooks clone the GitHub branch **`evaluation`**: whatever they need must be pushed there (Likhith approves
every push). The handoff work sits on the local branch `handoff`; merge it into `evaluation` first
(`git switch evaluation && git merge --ff-only handoff`).

---

## Step 1. Share the home videos with the team (H0)
- **Who:** Likhith. **Input:** the private Kaggle dataset `engram-adl` (made 17 Dec by running `colab/home_videos.ipynb`).
- **Do:** Kaggle → Your Work → Datasets → `engram-adl` → Settings / Share → add the Kaggle accounts of Sneha, Avinash,
  Sathwik and Akshitha as viewers. Keep it private: these are research videos and are never published.
- **Expect:** each teammate can open it and sees `adl/videos/P_01.MP4` … `P_20.MP4` (20 files, about 2.5 GB).
- **Time:** 5 minutes. **Check:** ask one teammate for a screenshot of the 20 files.
- **If it fails:** if fewer than 20 files exist, run `colab/home_videos.ipynb` again with the dataset attached as input
  (finished videos are kept), then make a new dataset version.

## Step 2. Features of the 20 home videos (F5, part 2)
- **Who:** Likhith (Kaggle), then the agent (laptop). **Input:** `engram-adl`.
- **Do (Likhith):** upload `colab/test_features.ipynb` from the `evaluation` branch to Kaggle. Attach **only**
  `engram-adl`. Accelerator **None**, Internet **On**. Save Version → Save & Run All. Download
  `test_features_home_0.zip` from Output into `~/Downloads`.
- **Expect:** near the top `THIS RUN: home videos`; at the end `ALL DONE for the home videos`.
- **Time:** several hours of CPU, no GPU (9.1 h of video; estimate).
- **If it says NOT COMPLETE:** add this notebook's own output as input and Save & Run All again. Finished files are kept.
- **Do (agent):**
  ```bash
  D=~/Documents/Engram/evaluation_work/downloads/test_features_home_0; mkdir -p $D
  python3 -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" ~/Downloads/test_features_home_0.zip $D
  $PY -m tools.check_features --stage test --sets adl_sessions --stores $D --pictures $D/clip
  F=~/Documents/Engram/datasets/features; cp -rn $D/adl_sessions $F/test/ && cp -n $D/clip/*.npz $F/clip/
  $PY -m tools.check_features --stage test --sets adl_sessions
  ```
- **Check:** both checks print `every file is there and undamaged` (20 recordings, 20 picture files).
- **If it fails:** the checker names each bad file; rerun the notebook with its output attached. Never edit `.npz` files.

## Step 3. Hand features of the 27 Charades-Ego test sessions (F5, part 3)
- **Who:** agent, on the laptop, **plugged in** (`cat /sys/class/power_supply/AC*/online` prints 1).
- **Input:** `~/Documents/Engram/datasets/CharadesEgo/videos_test/` (760 videos, already unpacked and checked).
- **Do:**
  ```bash
  R=~/Documents/Engram/evaluation_work/roots_test.json
  echo "{\"epic\": \"$HOME/Documents/Engram/datasets/epic_val\", \"charades\": \"$HOME/Documents/Engram/datasets/CharadesEgo/videos_test\", \"adl\": \"$HOME/Documents/Engram/datasets/ADL\"}" > $R
  for i in 0 1 2 3 4 5 6 7; do
    OMP_NUM_THREADS=1 nice -n 10 $PY -m model.perception_store --stage test --sets charades_sessions --roots $R \
      --out ~/Documents/Engram/datasets/features/test --proc $i/8 > ~/Documents/Engram/evaluation_work/hands_$i.log 2>&1 &
  done; wait
  $PY -m tools.check_features --stage test --sets charades_sessions
  ```
- **Expect:** each log ends with `FINISHED`; the check prints `every file is there and undamaged` for 27 recordings
  (hands) and 760 videos (pictures, made earlier).
- **Time:** about 1 to 2 hours (6.1 h of video at about 33 frames per second with 8 processes; estimate). No GPU.
- **If it fails:** a log line `MISSING …` names the video; run the same command again: finished files are skipped.

## Step 4. The 200 questions (H1)
- **Who:** written by Sneha (P_01–P_10) and Avinash (P_11–P_20) with the team kit; checked by the agent.
- **Inputs:** `questions_<name>.json` from each writer (saved by `questions.html`).
- **Do (agent):** save both files unchanged in a new folder `~/Documents/Engram/team_results/` (never in git). Then:
  ```bash
  $PY -m evaluation.human.kit check questions ~/Documents/Engram/team_results/questions_sneha.json ~/Documents/Engram/team_results/questions_avinash.json
  ```
- **Expect:** two summary lines (`100 questions about 10 recordings` each) and `no problems found`. The check covers:
  10 per recording (3 yes, 3 no, 2 when, 2 what), two different wordings ending in "?", an answer, a time inside the
  recording for every kind but "no", no duplicate question, every recording written by exactly one person, in their half.
- **If it fails:** send the printed problems to the writer; only the writer fixes their file (in `questions.html`: "Continue
  from a file I downloaded before"). The agent never edits, adds or invents questions.
- **Authorship (required before step 7):** ask each writer to reply in writing: "I watched the video before writing; I
  saw no Mnemo output; no question, answer or time was drafted by an AI tool." If any was AI-drafted (check especially
  the P_11–P_20 set), a team member must check every such question against the video, and amendment A6 (step 7) and
  the paper must say so. Record the replies in `docs/handoff/STATUS.md`.
- **Save:** only when the check passes: `$PY -m evaluation.human.kit questions <the two files>` writes
  `evaluation/sets/human_questions.json`. Then `$PY -m evaluation.typed jobs` writes `evaluation/jobs/test-typed.json`
  (wordings only, never answers).
- **Time:** 10 minutes per round of checks.

## Step 5. The judgements of the 365 moments (H2)
- **Who:** Sathwik and Akshitha judge (`moments.html`); the agent checks.
- **Inputs:** `moments_<name>.json` from each judge.
- **Do (agent):** save both in `~/Documents/Engram/team_results/`, then
  `$PY -m evaluation.human.kit check moments <file 1> <file 2>`.
- **Expect:** `365 of 365 judged` for both, the agreement (share the same and Cohen's kappa), how many moments are
  visible after merging, and `no problems found`.
- **If it fails:** missing or unknown moments → the judge finishes in `moments.html` (it continues where it stopped).
- **Save:** `$PY -m evaluation.human.kit moments <file 1> <file 2>` writes `evaluation/sets/human_moments.json`.
- **Note:** a low kappa is reported as it is; nothing is re-judged to raise it.

## Step 6. If the team's files stay incomplete (decision for Likhith, before step 7)
Honest options, each written down as an amendment **before** any test run:
1. **Wait and finish all 200 questions and 365 judgements.** Best for the paper (review point 3 asks for human-written
   questions). Cost: the test starts later.
2. **Use fewer questions**, e.g. only recordings whose 10 questions pass the check and the authorship statement. Cost:
   the people's part of PE3 is smaller and its ranges wider; the paper states the number. The automatic 827 questions
   are unaffected.
3. **No people's questions.** Cost: review point 3 stays unanswered; the paper must say so as a limitation.
4. **Moments not judged:** the main results stay on all moments anyway (A0.5); only the "visible moments" report is
   lost. Cost: reviewers cannot see how many failures are invisible moments.
Never fill gaps with AI-written questions or judgements.

## Step 7. Freeze the people's files (amendment A6), before any test run
- The code that asks and scores their questions and the final analysis were already frozen by amendment A3 (17 Dec)
  and A5 (18 Dec). This step freezes the files themselves.
- **Who:** agent; Likhith approves the text.
- **Do:** add to `docs/evaluation_plan.md`, after A5, a dated amendment **A6** with: how many questions and judgements
  arrived, who wrote them, the authorship replies (and any AI drafting and how it was checked), the kappa, and any
  option of step 6 that was taken. Then:
  ```bash
  $PY -m evaluation.freeze            # now lists the people's files as differences: expected
  $PY -m evaluation.freeze --write "Amendment A6: the people's questions, their job file and the moment judgements are frozen before any test run."
  $PY -m evaluation.freeze            # Everything is as it was frozen.
  $PY -m pytest -q                    # all passed
  ```
  Commit `evaluation/sets/human_questions.json`, `evaluation/sets/human_moments.json`, `evaluation/jobs/test-typed.json`,
  `evaluation/frozen.json` and the plan. Push to `evaluation` (Likhith approves).
- **Check:** `frozen.json` now holds `settings / people / questions_file`, `moments_file` and `typed_jobs_sha` (not null).

## Step 8. The final test: diaries (E4, part 1). Runs ONCE.
- **Who:** Likhith on Kaggle (several accounts can share it). **Inputs:** datasets `engram-epic-test` and
  `engram-adl` (Charades-Ego is downloaded by the notebook).
- **Do:** upload `colab/diaries.ipynb`. In its first code cell set `STAGE = 'test'`, `ACCOUNTS = <number of accounts>`,
  `ACCOUNT = <0, 1, …>` (a different number on each account). Accelerator **GPU T4 x2**, Internet **On**, attach both
  datasets. Save & Run All. Download `diaries_test_<ACCOUNT>.zip` from each account.
- **Expect:** at the end `ALL DONE`. The first cells check that the code is the frozen one and stop otherwise.
- **Time:** about 39 GPU-hours in total for the 526 diaries (estimate from validation speed), split over the accounts.
- **Resume after a session limit:** if it says `NOT COMPLETE`, add **that notebook's own output** as input and Save &
  Run All again on the same account with the same `ACCOUNT`. Finished diaries are kept and never redone. Never delete
  or edit a finished diary; never rerun a finished job "to see if it gets better".
- **Check (agent):** unpack each zip into its own new folder under `~/Documents/Engram/evaluation_work/runs/test/`
  (`account0`, `account1`, …), then
  `$PY -m tools.check_runs diaries --jobs evaluation/jobs/test.json --runs ~/Documents/Engram/evaluation_work/runs/test/account*`
  must print `526 of 526 … COMPLETE`. Do not open or score any diary.
- **Then (agent):** merge all accounts into one folder `runs/test/all/diaries/…` (copy, `cp -rn`), zip it as
  `diaries_test_all.zip` (it must contain `diaries/states` and `diaries/captions`), and Likhith uploads it as a private
  Kaggle dataset `engram-test-diaries`. **Why:** the answers notebook reads only one diaries zip.
- **If it fails:** a job that fails is retried by the next run; the log names it. A red error in the first cells (frozen
  check, missing videos): fix the cause, never the check.

## Step 9. Windows chosen by our gate (A5), on the laptop
- **Who:** agent. **Inputs:** `runs/test/all` (step 8), all test features (steps 2, 3).
- **Do:**
  ```bash
  for J in test-answers test-typed; do
    $PY -m evaluation.window_choice --jobs evaluation/jobs/$J.json --diaries ~/Documents/Engram/evaluation_work/runs/test/all \
      --stores ~/Documents/Engram/datasets/features/test --pictures ~/Documents/Engram/datasets/features/clip
  done
  $PY -m evaluation.freeze            # must still print: Everything is as it was frozen. (fingerprints ignore "chosen")
  ```
- **Expect:** every job of both files gets a `chosen` list; the command prints how many windows were chosen.
- **Check:** `$PY -m evaluation.freeze` passes; commit both job files; push to `evaluation` (Likhith approves).
- **If it fails:** "no hand features" or "no picture features" names a recording: finish step 2 or 3. Never use
  `--allow-missing` on test.

## Step 10. The final test: answers (E4, part 2). Runs ONCE.
- **Who:** Likhith on Kaggle. **Inputs:** `engram-test-diaries`, `engram-epic-test`, `engram-adl`.
- **Do:** upload `colab/answers.ipynb`; set `STAGE = 'test-answers'`, `ACCOUNTS`, `ACCOUNT`; GPU T4 x2; Internet On;
  attach the three datasets; Save & Run All. Download `answers_test-answers_<ACCOUNT>.zip`. Then the same with
  `STAGE = 'test-typed'` (the people's questions) and download `answers_test-typed_<ACCOUNT>.zip`.
- **Time:** about 15 GPU-hours for `test-answers` (estimate from the rehearsal: about 2 s per Mnemo answer, 6 s for
  captions, 20 s for Qwen asked directly), under 1 hour for `test-typed`.
- **Resume:** as in step 8 (attach the notebook's own output, same `ACCOUNT`).
- **Check (agent):** unpack each zip into its own folder under `runs/test-answers/` and `runs/test-typed/`, then
  `$PY -m tools.check_runs answers --jobs evaluation/jobs/test-answers.json --runs <folders>` and the same for
  `test-typed.json`: both `COMPLETE`. Do not open any answer before step 12.

## Step 11. People judge the answers in words (H5), blind
- **Who:** the agent makes the sheet; two teammates judge (tool: `evaluation/human/judge_answers.py`, amendment A5.2).
- **What:** every answer in words to a people's yes/no or "when" question, plus every "where / what" answer, shown
  without the system's name, in random order. Each judge marks useful / unsafe / can't tell (and the "what" answers right
  / partly / wrong). The tool writes `evaluation/sets/human_judged.json` (`{"answers": {system: {"<question id>/<wording>": verdict}}}`)
  and the agreement.
- **Do (agent):**
  ```bash
  $PY -m evaluation.human.judge_answers sheet --runs ~/Documents/Engram/evaluation_work/runs/test-typed/* \
      --out ~/Documents/Engram/team_kit_answers --key ~/Documents/Engram/team_results/answers_key.json
  ```
  Likhith sends the folder `team_kit_answers` (never the key) to two teammates; each opens `answers.html` and sends
  back `judged_<name>.json`. Save them in `~/Documents/Engram/team_results/`, then
  `$PY -m evaluation.human.judge_answers merge <file 1> <file 2> --key ~/Documents/Engram/team_results/answers_key.json`.
- **Expect:** the merge prints the kappa of both scales and writes `evaluation/sets/human_judged.json`.
- **Check:** `evaluation/final_analysis.py` stops and lists any answer still waiting for judgement; after the merge,
  none is waiting.

## Step 12. Main results (S1) and alerts (S3). Once.
- **Who:** agent. **Do:**
  ```bash
  mkdir -p evaluation/test_results
  T=~/Documents/Engram/evaluation_work/runs
  $PY -m evaluation.final_analysis --answers $T/test-answers/* $T/test-typed/* --diaries $T/test/all \
      --out evaluation/test_results/main.md
  $PY -m evaluation.alerts --diaries $T/test/all --jobs evaluation/jobs/test.json --out evaluation/test_results/alerts.md
  ```
- **Expect:** a report with PE1, PE2, PE3 marked met / not met by the rules of A2 and A5, the "visible moments" version
  (A0.5), and the alerts at 1, 2 and 5 minutes. **Report every number as it comes out.** No rule, threshold or
  question set may change after this point; a real bug needs Likhith and a dated amendment that says it came after the
  test.
- **Time:** minutes. Commit `evaluation/test_results/` and update STATUS and TODO.

## Step 13. Other results (S2, S4, H3, SE-list of the plan section 5)
- **Who:** agent (code) and team (H3 judging). Each item of section 5 needs a table or a written reason. Prompts in
  `PROMPTS.md` (tasks P11–P13): cost and waiting time (SE3), model size (SE7: diaries `states-2b` and `states-4-frames`
  on T1 exist in `test.json`), search recall (SE4), other people in the diary (SE9), small models on test (SE1, SE2,
  SE11), typical mistakes (S4), 300 diary lines judged blind by two people (H3, a sheet like step 11), time phrases
  (SE8, only if the 150 phrases of H4 exist).
- **Figures:** draw each from a result file with a small script committed next to it. `evaluation/make_figures.py` is
  from the October draft and must be rewritten for the new results.
- **Order:** write and test each analysis on validation first and commit it; only then run it once on test.

## Step 14. Paper (W2), reply to the review (W4), related work (W3)
- **Who:** Likhith writes, the agent drafts and checks numbers; Sneha checks the references.
- **Target:** Expert Systems with Applications (Elsevier); backup: Engineering Applications of Artificial Intelligence.
  Use Elsevier's `elsarticle` template. Check the current Guide for Authors (length, figures, preprint policy) on the
  journal's page: UNVERIFIED here.
- **Inputs:** `evaluation/test_results/`, `docs/evaluation_plan.md`, `KNOWLEDGE.md`, the October draft
  (`~/Documents/Engram/paper/engram_paper.tex`, IEEE format, out of date), the review of 25 November (summary in
  `KNOWLEDGE.md`; the table "Review of 25 November" at the end of `TODO.md`).
- **Rules:** every number traceable to a result file; the main system is ENGRAM-chosen (A5) with every window as the
  ceiling; medicine is an open problem (A0.13); report where ENGRAM loses (on validation it trails Qwen asked directly);
  the diary writer (D4) is a negative result; non-clinical claims only; no citation that was not opened and read.
- **Check:** the guide has read the whole draft; W4 answers every review point with a section or number.

## Step 15. App: the final system in Mnemo (APP1, APP2) and the demo
- **Who:** agent in `~/Documents/Engram/software` (branch from `shared-answers`), Likhith approves merges.
- **Do:** the app's gate uses the old `models/hoi_tcn.pt`. Replace it with HOI-TCN v2 + Intake-TCN and the A5 rule
  (`evaluation/window_choice.py`: ≥ 0.55, ≥ 0.500, 20 s heartbeat); default prompt `lines-v3`; alerts from the state
  memory (`modules/state_memory.py`), because on validation the last-line rule found 0 of 3 open events. Same answering
  module (`query/ask.py`) as the paper. Run the app's tests and `FAKE=1 ./scripts/run_local.sh`.
- **Demo rehearsal:** one recorded EPIC-KITCHENS video (licence allows non-commercial use with credit; never ADL or
  Charades-Ego videos in public), questions from the audience, a prepared diary as fallback if the GPU link fails.

## Step 16. Backups (do it after every big step, and before the Claude plan ends)
- **Who:** Likhith. **What:** copy to an external drive or Google Drive: `mnemo/models/`, `mnemo/data/`,
  `~/Documents/Engram/datasets/features/`, `~/Documents/Engram/evaluation_work/runs/`,
  `~/Documents/Engram/team_results/`, `~/Documents/Engram/backups/`, `~/Documents/Engram/paper/`. Also
  `git bundle create ~/mnemo.bundle --all` in both repos. Videos can be downloaded again and need not be copied.
- **Check:** `sha256sum -c SHA256SUMS` inside `backups/frozen-models-2026-12-13` passes on the copy.

## Step 17. Merge and publish the code (R2)
- **Who:** agent, Likhith approves. Merge `evaluation` into `main` of `imlikhiths/MNemo`, update `README.md` with the
  test results, run all tests. Never publish videos, `data/` or label-derived files.
