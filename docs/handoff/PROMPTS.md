# PROMPTS — one ready-to-paste prompt per remaining task

How to use: start a **fresh chat** for each task, paste the prompt, nothing else. Do them in this order (it follows
`RUNBOOK.md`). Every prompt starts the same way on purpose. AI credits are limited: each prompt names the only files the
agent should read.

Common opening (already inside every prompt): *"Read AGENTS.md. Read only the files named below; do not explore the
repo. Follow the rules in AGENTS.md. When done, run the test named at the end, update docs/handoff/STATUS.md (the row
of this task, with the evidence) and commit on the current branch. Do not push."*

---

### P1. Hand features of the 27 Charades-Ego test sessions (RUNBOOK step 3)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 3) and the row "Charades-Ego test hand features" in
docs/handoff/STATUS.md; do not explore the repo. Follow AGENTS.md. First check the laptop is plugged in
(cat /sys/class/power_supply/AC*/online must print 1); if not, stop and tell me. Then run step 3 exactly as written,
in the background, and wait for all 8 processes to print FINISHED.
Done when: .mnemovenv/bin/python -m tools.check_features --stage test --sets charades_sessions prints
"every file is there and undamaged". Update STATUS.md and TODO.md (F5) with that line, run the full tests
(.mnemovenv/bin/python -m pytest -q: all passed), commit.
```

### P2. Import the home-video features from Kaggle (RUNBOOK step 2, agent part)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 2) and the F5 rows of docs/handoff/STATUS.md. The file
~/Downloads/test_features_home_0.zip is from Kaggle: unpack it into a new folder as step 2 says, never run code from it.
Do the agent part of step 2 exactly.
Done when: .mnemovenv/bin/python -m tools.check_features --stage test --sets adl_sessions prints
"every file is there and undamaged" (20 recordings). If steps 2 and 3 are both done, also run it with
--sets epic_test_clips epic_sessions charades_sessions adl_sessions and mark F5 done in STATUS.md and TODO.md. Commit.
```

### P3. Check and save the 200 questions (RUNBOOK step 4)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (steps 4 and 6) and the H1 row and the "Authorship" section of
docs/handoff/STATUS.md. The writers' files are in ~/Documents/Engram/team_results/ (questions_*.json). Never edit,
add or invent a question, answer or time. Run the check of step 4 and show me every problem it prints, in plain words,
grouped by writer, so I can send them back. Only if it prints "no problems found" AND I confirm that both writers sent
the authorship statement, run the save commands of step 4 (kit questions, then evaluation.typed jobs).
Done when: evaluation/sets/human_questions.json and evaluation/jobs/test-typed.json exist,
.mnemovenv/bin/python -m evaluation.human.kit check questions <the two files> prints "no problems found",
and .mnemovenv/bin/python -m pytest -q tests/test_human_kit.py tests/test_typed.py passes. Update STATUS.md (H1 row and
the authorship replies I give you). Commit. Do not freeze yet (that is P5).
```

### P4. Check and save the 365 moment judgements (RUNBOOK step 5)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 5) and the H2 row of docs/handoff/STATUS.md. The judges'
files are in ~/Documents/Engram/team_results/ (moments_*.json). Never change a judgement. Run the check of step 5 and
report the agreement exactly as printed. Only if it prints "no problems found", run the save command of step 5.
Done when: evaluation/sets/human_moments.json exists and the check prints "no problems found". Write the agreement
(share the same, kappa, number visible) into STATUS.md (H2 row) and TODO.md (H2). Commit. Do not freeze yet (P5).
```

### P5. Amendment A6 and the freeze of the people's files (RUNBOOK steps 6 and 7)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (steps 6 and 7), docs/handoff/STATUS.md (H1, H2 rows and the
Authorship section) and the last two amendments (A4, A5) in docs/evaluation_plan.md to copy their style. Write a
draft of amendment A6 (dated today) with: how many questions and judgements arrived, who wrote them, the authorship
statements (and any AI drafting and how it was checked against the video), the kappa, and any option of step 6 that
I chose. Show me the draft and wait for my OK. Then add it to the plan and run step 7.
Done when: .mnemovenv/bin/python -m evaluation.freeze prints "Everything is as it was frozen.", evaluation/frozen.json
has non-null "people" values, and .mnemovenv/bin/python -m pytest -q passes. Commit, then ask me before pushing
to the evaluation branch (Kaggle needs it there).
```

### P6. Blind judging of answers in words (H5): the tool is DONE (24 Dec, A5.2). Only its use after the test is left:
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 11). After STATUS.md says the test-typed answers are complete,
run the sheet command of step 11 and tell me which folder to send. When I give you the two judged files, run the merge
command. Never change a verdict. Done when: evaluation/sets/human_judged.json exists and the merge printed both kappas;
write them into STATUS.md (H5 row). Commit.
```
The original build prompt, kept for reference:
```
Read AGENTS.md. Read only evaluation/typed.py, the function load_typed in evaluation/final_analysis.py,
evaluation/human/kit.py (for the style of the team pages) and docs/handoff/RUNBOOK.md (step 11).
Build evaluation/human/judge_answers.py with two commands:
 (1) "sheet": from answer run folders (answers/<system>/<rec>__nogap.json of the typed jobs) and
     evaluation/sets/human_questions.json, make an offline HTML page (like questions.html) that shows each answer in
     words WITHOUT the system's name, in a fixed random order (seed 0), next to the question and the writer's true
     answer, and lets one person mark useful / unsafe / can't tell, saving judged_<name>.json. Answers that
     load_typed scores automatically are left out; every "what" answer is included.
 (2) "merge": two judged files → evaluation/sets/human_judged.json in exactly the format load_typed reads
     ({"answers": {system: {"<question id>/<wording>": verdict}}}), where the two people disagree the stricter verdict
     counts (unsafe over can't tell over useful), plus Cohen's kappa (reuse kit.kappa).
Never invent verdicts. Test with made-up answers only.
Done when: new tests in tests/test_judge_answers.py pass (sheet lists exactly the answers load_typed would wait for;
merge output is accepted by load_typed with waiting == []), and .mnemovenv/bin/python -m pytest -q passes. Commit.
```

### P7. After the final diary run: check, merge, zip (RUNBOOK step 8, agent part)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 8). The zips diaries_test_<n>.zip are in ~/Downloads.
Unpack each into its own new folder under ~/Documents/Engram/evaluation_work/runs/test/ (account0, account1, …) with
python -I (never run code from them). Do NOT open, print or score any diary. Run tools.check_runs as in step 8.
If NOT COMPLETE: tell me which account must rerun with its own output attached, and stop.
If COMPLETE: merge into runs/test/all with cp -rn, run tools.check_runs on runs/test/all alone (must be COMPLETE),
and make ~/Documents/Engram/evaluation_work/diaries_test_all.zip containing diaries/states and diaries/captions.
Done when: tools.check_runs diaries --jobs evaluation/jobs/test.json --runs .../runs/test/all prints COMPLETE.
Update STATUS.md (E4 part 1). Commit. Tell me to upload the zip as the private Kaggle dataset engram-test-diaries.
```

### P8. Windows chosen by our gate on the test (RUNBOOK step 9)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 9) and the A5 amendment in docs/evaluation_plan.md.
Run step 9 exactly (both job files). Never use --allow-missing.
Done when: every job in evaluation/jobs/test-answers.json and evaluation/jobs/test-typed.json has a "chosen" list,
.mnemovenv/bin/python -m evaluation.freeze prints "Everything is as it was frozen.", and
.mnemovenv/bin/python -m pytest -q passes. Commit, then ask me before pushing to the evaluation branch.
```

### P9. After the final answer runs: check completeness (RUNBOOK step 10, agent part)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 10). Unpack every answers_test-answers_<n>.zip and
answers_test-typed_<n>.zip from ~/Downloads into its own new folder under runs/test-answers/ or runs/test-typed/.
Do NOT open, print or score any answer. Run tools.check_runs for both job files.
Done when: both print COMPLETE. Update STATUS.md (E4 part 2). Commit. If NOT COMPLETE, tell me which account reruns.
```

### P10. The main results, once (RUNBOOK step 12)
```
Read AGENTS.md. Read only docs/handoff/RUNBOOK.md (step 12) and amendments A2 and A5 in docs/evaluation_plan.md.
Check first: evaluation/sets/human_judged.json exists if the typed answers contain answers in words; the freeze check
passes. Then run step 12 exactly, once. Do not change any code, threshold or question after seeing a number.
Done when: evaluation/test_results/main.md and alerts.md exist. Write a plain summary into STATUS.md with every
endpoint marked met / not met exactly as the report says, including where Mnemo loses. Update TODO.md (E4, S1, S3
done with the numbers). Commit.
```

### P11. Cost and waiting time (SE3): DONE on 24 Dec (`evaluation/cost.py`, A5.1). Only the test run is left:
```
Read AGENTS.md. Read only amendment A5.1 in docs/evaluation_plan.md. After STATUS.md says E4 and step 9 are done, run once:
.mnemovenv/bin/python -m evaluation.cost --diaries ~/Documents/Engram/evaluation_work/runs/test/all --out evaluation/test_results/cost.md
Done when: the file exists; report every row in STATUS.md. Commit.
```
The original prompt, kept for reference:
```
Read AGENTS.md. Read only section 5 (SE3) of docs/evaluation_plan.md, evaluation/run_diaries.py (the "dt" field of
windows) and ~/Documents/Engram/evaluation_work/guide_report/waiting_line.py (a prototype outside the repo).
Make evaluation/cost.py: VLM seconds per video second per dataset and system (ENGRAM-chosen windows only, every
window, captions, 2B, 4 frames), and the queue simulation of SE3 (one GPU worker, measured service times, batches of
8; largest and 95th-percentile delay, share of time over 60 s). Run it on the validation diaries
(~/Documents/Engram/evaluation_work/runs/val) and save evaluation/gate_results/cost_val.md.
Done when: tests/test_cost.py (made-up windows with known delays) passes, the validation numbers match the
prototype's (kitchen every window: 0.70 GPU s per video s, median delay 37 s), and pytest -q passes. Commit.
```

### P12. Other secondary results (SE1, SE2, SE4, SE7, SE9, SE11, S4). One prompt per item.
```
Read AGENTS.md. Read only section 5 of docs/evaluation_plan.md (the row of <SE item>), docs/handoff/KNOWLEDGE.md
(section 4) and the existing code it names: evaluation/analyze.py (val, found counts), evaluation/found.py,
evaluation/luck.py, evaluation/choose_windows.py, search/rank.py, as needed. Build the table for <SE item> as a
small module or command, test it with made-up data, run it on validation first and save
evaluation/gate_results/<item>_val.md. Only after the final test (STATUS.md says E4 done) run it once on test and save
evaluation/test_results/<item>.md. Report every number, including where Mnemo loses.
Done when: its new tests pass, pytest -q passes, the validation report exists. Commit.
```

### P13. Blind judging of 300 diary lines (H3)
```
Read AGENTS.md. Read only section 7 of docs/evaluation_plan.md (judging diary rows), evaluation/human/kit.py and
evaluation/human/moments.html (to copy the page style). Build a sheet that samples 300 diary lines (100 each from
ENGRAM-chosen, every window and captions; T1 and T3; fixed seed 0), shows each line with its 4 seconds of video
(cut with ffmpeg from the test videos into the kit folder, never into git) without the system's name, and lets a
person mark correct / correct but not annotated / near miss / invented. A merge command computes Cohen's kappa;
a third person settles disagreements. Test with made-up lines. Only run it on test data after STATUS.md says E4 done.
Done when: tests pass and a dry run on the validation diaries makes a working sheet. Commit.
```

### P14. Paper rewrite for Expert Systems with Applications (W2) and the reply to the review (W4)
```
Read AGENTS.md. Read only docs/handoff/KNOWLEDGE.md, evaluation/test_results/*.md, the "Review of 25 November"
table at the end of TODO.md, and ~/Documents/Engram/paper/engram_paper.tex (the October draft, out of date).
Write the paper section by section in a new folder ~/Documents/Engram/paper/eswa/ with Elsevier's elsarticle class:
one section per session, starting with Methods and Results. Every number must come from a file named in a LaTeX
comment next to it. ENGRAM-chosen is the system; every window is the ceiling; medicine is an open problem; the
diary writer is a negative result; report where ENGRAM loses; no clinical claims; cite only papers you have opened.
Also write reply_to_review.md: each review point, what changed, and the section or number that answers it.
Done when: the section compiles with latexmk -pdf (or I compile it on Overleaf) and every number has a source comment.
```

### P15. The app: final system, our gate and memory alerts (APP1, APP2; RUNBOOK step 15)
```
Read AGENTS.md. Work in ~/Documents/Engram/software (a separate repo; make a new branch from shared-answers).
Read only its README.md, services/trigger/app.py, services/api/alerts.py, and from the mnemo repo
evaluation/window_choice.py, model/small_tcn.py, modules/state_memory.py. Replace the app's old gate
(models/hoi_tcn.pt) with HOI-TCN v2 (mnemo models/small/gate_seed0.pt) and Intake-TCN
(models/small/intake_pictures_seed1.pt) using the exact A5 rule (>= 0.55, >= 0.49996, 20 s heartbeat); make lines-v3
the default prompt; make alerts use StateMemory. Do not change any file in the mnemo repo.
Done when: the app's tests pass, FAKE=1 ./scripts/run_local.sh processes one short video end to end, and a new test
shows the app chooses exactly the windows evaluation/window_choice.choose chooses for the same scores. Commit; ask me
before pushing or merging.
```

### P16. Merge and publish the code (R2)
```
Read AGENTS.md and docs/handoff/STATUS.md only. Only when STATUS.md says the paper is submitted: merge the branch
evaluation into main of the mnemo repo, update README.md with the final test results from evaluation/test_results/,
and make sure no video, data/ folder, token or "PROJECT CONTEXT BRIEF .md" is tracked (git ls-files).
Done when: pytest -q passes on main and git ls-files shows none of those. Ask me before pushing.
```
