# MY CHECKLIST — only the things Likhith does by hand

Simple rule: the AI agent does the code and the checks. You do Kaggle clicks, talk to people, give OKs, and keep
backups. When a box says "paste P…", copy that prompt from `PROMPTS.md` into a **new chat** with the agent.

## A. Today, before the Claude plan ends

- [ ] Read the top of `docs/handoff/STATUS.md` (three facts). Two minutes.
- [ ] Say "yes, push" if you want the `handoff` branch on GitHub (it is on the laptop only now).
- [ ] Make a backup copy of these folders to a pen drive or Google Drive:
  - `~/Documents/Engram/mnemo/models/`
  - `~/Documents/Engram/mnemo/data/`
  - `~/Documents/Engram/datasets/features/`
  - `~/Documents/Engram/evaluation_work/`
  - `~/Documents/Engram/backups/`
  - `~/Documents/Engram/paper/` and `~/Documents/Engram/report/`
- [ ] On Kaggle, share the dataset `engram-adl` with Sneha, Avinash, Sathwik and Akshitha. Keep it **private**.
- [ ] On Kaggle, run `test_features.ipynb` again with **only** `engram-adl` attached (Accelerator None, Internet On,
  Save & Run All). When it ends, download `test_features_home_0.zip` into Downloads. Then paste **P2**.
- [ ] Plug in the laptop for 2 hours, then paste **P1** (home recordings' hand features).
- [ ] Ask your guide four things and write the answers in `STATUS.md` (or tell the agent):
  - Is the main mode OK: our small models choose which moments Qwen describes?
  - Can the paper focus on one environment, the home?
  - Is a small caregiver questionnaire possible, with ethics approval?
  - Which Avishkar event is it, and what are its rules?
- [ ] Install the new agent (Antigravity or Copilot), open the folder `~/Documents/Engram/mnemo`, and paste the first
  message (it is at the end of this file).
- [ ] Write down which Kaggle accounts (yours and friends') will run the final test. Each needs GPU hours left.

## B. When the questions and judgements arrive

- [ ] Save each file **as it is** into `~/Documents/Engram/team_results/` (make the folder once). Do not edit them.
- [ ] Ask Sneha and Avinash to reply in writing with this sentence (or to say what is different):
  "I watched each video before writing; I saw no Mnemo output; no question, answer or time was written by an AI tool."
  Ask especially about recordings P_11 to P_20.
- [ ] Paste **P3** (questions). If it lists problems, send them to the writer. Repeat until "no problems found".
- [ ] Paste **P4** (judgements). Note the agreement number it prints.
- [ ] If some files never come: read `RUNBOOK.md` step 6 and choose one option. Tell the agent which.
- [ ] Paste **P5**. Read the amendment A6 it writes. Say OK. Say "yes, push" so Kaggle gets it.
- [ ] Final test, part 1 (runs **once**): on Kaggle, open `diaries.ipynb`, set `STAGE = 'test'`, `ACCOUNTS` = how many
  accounts, `ACCOUNT` = 0, 1, … (different on each account). GPU T4 x2, Internet On, attach `engram-epic-test` and
  `engram-adl`. Save & Run All. If it says NOT COMPLETE: attach its own output and run again on the same account.
- [ ] Download every `diaries_test_<n>.zip`. Paste **P7**. Upload the zip it makes as a private dataset
  `engram-test-diaries`.
- [ ] Paste **P8**. Say "yes, push".
- [ ] Final test, part 2 (runs **once**): `answers.ipynb` with `STAGE = 'test-answers'`, then again with
  `STAGE = 'test-typed'`. Attach `engram-test-diaries`, `engram-epic-test`, `engram-adl`. GPU T4 x2.
- [ ] Download every `answers_*.zip`. Paste **P9**.

## C. After the final test

- [ ] Paste **P6**. Send the folder it names (not the key file) to two teammates. Save the two `judged_<name>.json`
  files they send back in `team_results/` and tell the agent.
- [ ] Paste **P10** (main results). Read them as they are. Do not ask for a re-run to get better numbers.
- [ ] Show the results to your guide. Agree on the framing and the journal (first choice: Expert Systems with
  Applications).
- [ ] Paste **P11**, then **P12** once per secondary result, and **P13** (diary-line judging) if the team can do it.
- [ ] Paste **P14** to write the paper, section by section. Your guide reads the whole draft. You submit it.
- [ ] Paste **P15** for the app. Rehearse the demo with one EPIC-KITCHENS video and a ready diary as a fallback.
- [ ] Back up again (same folders as part A, plus `~/Documents/Engram/team_results/`).
- [ ] After submitting: paste **P16** to merge the code into `main`.

## First message for the new agent

```
Read AGENTS.md, then docs/handoff/STATUS.md. Do not explore the rest of the repo yet; my AI credits are limited.
Tell me in five short lines: what is done, what is blocked and by whom, and the next step that you (the agent) can do
now without the team's files. Then wait for me to paste a task from docs/handoff/PROMPTS.md.
```
