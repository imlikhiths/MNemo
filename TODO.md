# Mnemo: development tracker

This is the single list of what is done, what comes next and what counts as finished. Last updated: **4 December 2026**.

**Rules**
- We follow "The path" from top to bottom, one task at a time.
- A box is ticked only after its **Done when** line has been checked. The proof (a test, a number or a commit) is written next to it.
- A new problem gets its own task as soon as it is found.
- `with the team` means that a teammate is working on it.
- `P0` blocks what comes after it. `P1` is needed for the paper's main results. `P2` is needed before we submit. `P3` can wait.

**Words used here**
- **Diary:** the time-stamped lines Mnemo writes, such as "09:14 drinks water".
- **State memory:** the part that remembers what is open or switched on.
- **Validation videos:** used for making decisions. **Test videos:** used once, at the very end.
- **Luck level:** the score the same diary lines get when they are moved to wrong times. Only what is above it counts.

## Where we are

The app works. The paper draft was judged not ready for a Q1 journal on 25 November, because its tests were small and its main claims were not proven. Since then we have built a larger and fairer evaluation. We are now making the remaining decisions on validation videos. **No final test has been run yet, on purpose.**

| Part | State | Next |
|---|---|---|
| Evaluation plan, data sets, question rules | done | |
| Prompt for Qwen | chosen (v3) | |
| Diary lines | read correctly, empty ones left out | |
| State memory | rewritten, clearly better on the videos we have | **D2: one Kaggle run, then the decision** |
| Small model that picks the moments to describe | trained on 491 kitchen pieces, so far no better than simple rules | M3 |
| Medicine, drinking, eating | hands show almost nothing, pictures a little; the full test is running | I1 |
| Answering questions, with "can't tell" | written and unit-tested, never run with Qwen | A1 |
| Judging and questions by people | pages ready, the team can start | H1, H2 |
| Final tests | not started | E4 |
| Paper | to be rewritten around the new results | W2 |

## The path

1. **D2:** make the state memory trustworthy. The new one is written. It needs one Kaggle run (`colab/diaries.ipynb`, list `val`), because Qwen's old answers were given to a leading question.
2. **I1, then I3:** find out whether medicine can be seen at all, and decide what the paper promises. The laptop does this during step 1.
3. **M3, A1 to A3:** the remaining choices, with validation videos only.
4. **E3:** freeze the system.
5. **E4:** the final tests. The team tasks **H1 and H2** must be finished before this, so they start now.
6. **S1 to S4, then W2 to W4:** results, paper, reply to the review.

---

## D. Diary (Qwen's answers become lines)

- [x] **D1. Places end up inside the object's name** (4 Dec)
  - **Fixed:** all 14,331 lines Qwen wrote in the prompt test are now read correctly: no object or place contains an arrow, and a line with several actions gives several diary lines. Code: `modules/vlm_logger.py`. 28 real lines are unit tests (`tests/test_did_lines.py`).
  - **Checked:** with the same saved answers the prompt test finds 15 more true actions than before, all 191 research tests and 20 app tests pass. The 24 old lines with this fault in the app's own diary were repaired (backup in `backups/`).
- [ ] **D2. The state memory invents changes** `P0` (waits for the Kaggle run `val`)
  - **What:** the old memory writes 272 open/close/on/off changes per hour of video, and 14% of them are true. Once it believes that something is open, it never forgets it. It also adds "is it still open?" to 96% of the questions we send to Qwen, which costs GPU time and leads the answer.
  - **So far (4 Dec):**
    - The kitchen labels miss many closings, so part of the old score was wrong too. The test now uses only moments the labels are sure about (evaluation plan, A0.6).
    - The new memory (`modules/state_memory.py`) keeps a probability for each object. It knows that a fridge is open for seconds and a stove is on for minutes. It writes no diary lines and asks no questions.
    - Telling open from closed for doors and taps on 60 validation clips (0.5 is guessing): new memory 0.86, old memory 0.75, diary lines alone 0.51.
    - **Limits found (4 Dec):** these clips have only 10 moments with an open door, so the new memory has mostly learnt "was it mentioned at all". It cannot yet notice a fridge that is really left open. It must be fitted again with the `val` answers, and the app should say what was seen: "You opened it at 9:14. I did not see you close it."
    - The old memory also wrote extra diary lines, and some were true. Without them the diary loses about 6 of 38 open/close changes (range 0 to 13). The new memory should write a line when it is sure.
    - The `val` results are read with one command: `python -m evaluation.analyze val`.
  - **Done when:** the same holds with Qwen's answers to the new question, on all validation videos, and the diary loses no true actions compared with today. Then the numbers go into the plan and the old memory is removed.
- [x] **D3. Lines that say nothing** (4 Dec)
  - "moves camera", "moves hand" and similar lines are left out: 7% of all lines with prompt v3. The prompt test gives exactly the same numbers, so no true action was lost. "Washes hands" stays.
- [ ] **D4. Train our own diary writer** `needs your decision`
  - **What:** Qwen as it comes finds 29% of the labelled kitchen actions (10% by luck). We can train a copy of it on 521 kitchen pieces from 22 people (7,869 labelled actions) and on the Charades-Ego homes. It should find more, write shorter lines and so run faster than real time. It would also be our own model, which answers "what is yours if you use Qwen?". Two or three Kaggle runs. Every system we compare would be tested with the same writer, and once more with the original Qwen.
  - **Done when:** on validation people it finds clearly more actions above luck than the original, and the diary stays as good outside kitchens. If not, we keep the original.

## F. Features (hands and objects found in the videos)

- [x] **F0. Check the downloaded feature files** (4 Dec)
  - 625 of 1,872 recordings arrived: all three Kaggle runs reached their safe 9-hour stop. No file is damaged. On the clip we compared, every value is the same as on the laptop.
  - Kitchen part, usable now: 491 of 521 training pieces, 12 of 30 validation clips, 3 of 3 validation sessions.
  - Intake part, not usable yet: 115 of 1,307 training videos and 4 of 11 validation sessions, and the hand features carry almost no signal there (see I1).
- [x] **F1. The 18 missing validation clips** (4 Dec)
  - 30 of 30 clips have features. On the 12 clips that Kaggle also made, the laptop gives the same values.
- [ ] **F2. Parallel feature runs choke themselves** `P1`
  - **What:** the object detector raises its thread count in every process (to 8 on the laptop), so parallel processes fight for the processor. With a hard limit of one thread each, the laptop reached 38 frames per second with 8 processes. This very likely explains the slow Kaggle runs too.
  - **So far (4 Dec):** the limit is in `model/perception_store.py`, which the Kaggle notebook also uses. A first run reached 31 frames per second, on battery and with other work running.
  - **Done when:** the normal command reaches at least 35 frames per second with 8 processes and nothing else running.
- [ ] **F3. A command that checks feature files** `P1`
  - **What:** F0 was done with a one-off script. The final test features need the same check.
  - **Done when:** one command prints the F0 table and fails on a damaged or missing file, with a unit test.
- [ ] **F4. The remaining intake features** `on hold until I1`
  - **What:** 1,192 training videos and 7 validation sessions, 13 hours of video, about 2 hours on the laptop after F2. They are not worth running until I1 has chosen what the detector should look at.
  - **Done when:** all 1,872 recordings have features, or the plan says which ones are not needed.
- [ ] **F5. Features for the test videos** `P1` (after E3, H0)
  - **What:** 22 hours of video, on Kaggle. The notebook refuses to start if any test video is missing, which also checks the `engram-epic-test` dataset.
  - **Done when:** every test recording has features and F3 passes.

## M. Small model that picks the moments worth describing

- [x] **M1. Train it on the downloaded kitchen features** (4 Dec)
  - Five training runs on 491 pieces from 22 people, scored on the five validation people (average precision, mean and spread): picking up and putting down 0.55 ± 0.01 (chance 0.40), opening, closing and switching 0.37 ± 0.01 (chance 0.24), both 0.46 ± 0.005. The best run is kept (`models/small/gate_seed0.pt`).
- [x] **M2. Turn its scores into "describe" or "skip" for every video** (4 Dec)
  - `python -m evaluation.choose_windows` compares our model, the old one and five simple rules on the same saved answers, always with the same number of descriptions. No GPU is needed. Tests: `tests/test_choose_windows.py`, `tests/test_eval_found.py`.
- [ ] **M3. Choose its threshold and compare it with simple rules** `P1` (after D2)
  - **What:** gate G2 of the evaluation plan. The simple rules are evenly spaced, random, picture change, hand movement and new scene.
  - **First look (4 Dec, answers of the prompt test, 30 kitchen clips):** our model does **not** choose better moments than simple rules. With 62% of the moments described it finds 62 actions above luck, evenly spaced moments find 60 and "new scene" finds 72. All moments together find 82. Something happens almost all the time in a kitchen, so there is little to choose.
  - **What it means:** the paper cannot be built on "our small model picks the right moments". Its remaining use is the "can't tell" evidence (I2) and saving time in long, quiet recordings.
  - **Done when:** the table is made again with the `val` answers, luck removed, and the plan records the threshold and what we may claim about the model.
- [ ] **M4. Hand-contact detector as a comparison** `P1` `with the team`
  - **What:** the review asks for it by name (Shan et al. 2020).
  - **Done when:** it has run on the validation clips, or the reason it cannot be installed is written in the reply to the review.

## I. Medicine, drinking and eating

- [ ] **I1. Find something that can see them** `P0`
  - **What:** a trial detector was no better than chance for medicine (0.03 against 0.03) and eating (0.10 against 0.09), and slightly better for drinking (0.16 against 0.08). The reason: in these videos a hand is found in only 13 to 19% of the frames, against about 55% in kitchens. Often no hand is in view at all. Qwen also recognised medicine in only 1 of 22 cases. We will compare the hand features with picture features from a small ready-made image model, on the same people. About an hour on the laptop.
  - **So far (4 Dec):** same 115 training and 95 validation videos for both, 3 training runs each (average precision, chance in brackets). The full comparison with all 1,307 training videos is running.

    | Input | medicine | drinking | eating |
    |---|---|---|---|
    | hand features | 0.03 (0.03) | 0.14 (0.08) | 0.11 (0.09) |
    | picture features | 0.07 (0.03) | 0.15 (0.08) | 0.19 (0.08) |
  - **Watch out:** these videos come from a forehead camera, which tips up when someone drinks. Our camera sits on the chest and does not. The chosen input must also work without camera movement.
  - **Done when:** both inputs are scored on the validation people and the better one is written into the plan with its distance from chance. If nothing beats chance for medicine, that is written down too.
- [ ] **I2. Train the detector with that input** `P1` (after I1)
  - **What:** 5 training runs, and the best one on validation is kept. Its alarms also feed the "can't tell" answers.
  - **Done when:** gate G1 is decided: at least 70% of events found, with at least 30% of its alarms correct.
- [ ] **I3. Decide what the paper promises about medicine** `P1` (after I1; you and the guide)
  - **What:** "Did I take my tablets?" is the example the paper opens with. If medicine cannot be detected, the paper has to lead with drinking, eating and appliances, and report medicine as an open problem.
  - **Done when:** the decision and the paper's title are written in the plan.
- [ ] **I4. Look for clearer medicine clips in Ego4D** `P2`
  - **What:** its written descriptions can be searched for "pill" and "medicine", and its videos may show the hands better. The access keys may need renewing.
  - **Done when:** we know how many there are and whether they are worth adding to the training.

## A. Answering questions

- [ ] **A1. Run the answering with the real Qwen** `P1` (after D2; Kaggle GPU)
  - **What:** three systems have to answer the same questions: Mnemo with "can't tell", captions plus a language model, and Qwen asked directly. They are written and unit-tested (`query/coverage_qa.py`, `evaluation/qa_baselines.py`) but have never run with Qwen. The Kaggle runner is missing.
  - **Done when:** all three answer the validation questions on Kaggle and at least 98% of the answers can be read automatically.
- [ ] **A2. One way of answering for the app and the paper** `P1` (before E3)
  - **What:** the app answers with its own rules (`software/services/api/answers.py`) and the evaluation with another module. The paper has to test what the app really does.
  - **Done when:** both use the same module and both test suites pass.
- [ ] **A3. How many frames "Qwen asked directly" can take** `P1` (gate G3)
  - **What:** this comparison has to see as much of the video as the GPU allows, or the reviewer will call it unfair.
  - **Done when:** the largest of 32, 48, 64 or 96 frames that fits on the GPU is written in the plan.
- [ ] **A4. Test the diary search** `P2`
  - **What:** a right answer needs the right diary line to be found first.
  - **Done when:** a table shows how often the right line is among the first 5, 10, 20 and 40, for keyword search and for combined search.
- [ ] **A5. Understand times in questions** `P1` `with the team`
  - **What:** Mnemo reads "today", "yesterday" and "this morning", but not "after 9:12", "last night" or "on Monday". It then searches the whole day. A new `query/time_phrases.py` reads them.
  - **Done when:** it passes its 60 test questions, the app and the evaluation use it, and the share of the 150 phrases (H4) read exactly right is measured.

- [ ] **A6. Answers are judged by meaning and facts, not by wording** `P1` (before E4)
  - **What:** Mnemo has no prepared questions or answers. It builds each answer from the diary, so its words will differ from ours. The rules are in the evaluation plan (A0.2). Yes, no, can't tell and times are read from the answer automatically. "Where" and "what" answers are judged by people (H5).
  - **Done when:** one scoring module applies these rules with unit tests, and on validation questions asked in two wordings at least 90% get the same verdict both times.

- [ ] **A7. The picture model runs with a wrong setting** `P2`
  - **What:** the app's picture search uses CLIP with a slightly different activation function than it was trained with (`CLIP_ARCH` in `config.py`), which blurs its picture descriptions. Stored descriptions would have to be made again.
  - **Done when:** both settings are compared on recognising rooms in the Charades-Ego videos, and the better one is used everywhere.

## E. Final evaluation

- [x] **E1. Show the luck level next to every "found" number** (4 Dec)
  - `evaluation/luck.py`, with tests. The prompt test shows it in every column, and the evaluation plan has it as Amendment A0.1.
- [x] **E6. One meal is one event** (4 Dec)
  - The test videos label many meals twice, so "eating" had 176 events instead of 117. They are merged in `evaluation/truth.py` with a unit test, and the prompt test was recalculated: v3 finds 261 and v6 156, or 175 and 114 without luck.
- [ ] **E2. Even GPU shares and traceable results** `P1`
  - **What:** in the prompt test one GPU worked 371 minutes and the other 177, because videos were shared by number and not by length. Results also do not record which code and package versions made them.
  - **So far (4 Dec):** recordings are shared by length, every result names its code and packages, the notebook takes the code from GitHub by itself, and Qwen describes 8 moments at once. The whole notebook was tested on the laptop with a fake model: 179 diaries, and an interrupted run continues.
  - **Done when:** on Kaggle both GPUs finish within 20% of each other.
- [ ] **E3. Freeze the system** `P0` (after D2, M3, I2, A1 to A3)
  - **What:** after this point nothing is tuned any more. It protects us from "you adjusted it on the test data", one of the review's main points.
  - **Done when:** one commit lists the prompt, the thresholds, the model files with their fingerprints and the question code, as the evaluation plan requires.
- [ ] **E4. Final test runs** `P1` (after E3, F5, H1, H2; Kaggle GPU)
  - **What:** about 85 GPU-hours with the old way of asking. The `val` run will show the new number, which should be about a third of it.
  - **Done when:** every system has a diary and answers for every test recording. Nobody looks at a score before all of them are complete.
- [ ] **E5. One full day of one person** `P2`
  - **What:** the review asks for a long recording and ours are 20 to 30 minutes. EgoLife has whole days.
  - **Done when:** one day is processed and scored, or the reason for leaving it out is in the reply to the review.

## S. Results and statistics

- [ ] **S1. Score the three main results** `P1`
  - **What:** dangerous wrong answers, open or closed, and answers over long recordings. With ranges that respect "same person", correction for several comparisons, and the standard test for two systems on the same questions.
  - **Done when:** the calculation gives the known answer on made-up data in unit tests, then runs on validation, then on test.
- [ ] **S2. The other results in the plan** `P2`
  - **What:** cost and waiting time, model size, diary quality, lines that describe other people, and Ego4D.
  - **Done when:** each item in section 5 of the plan has a table or a written reason.
- [ ] **S3. "Left open" alerts** `P2` (after D2)
  - **What:** Mnemo warns when something was left open or switched on. This has never been tested.
  - **Done when:** correct alerts, missed ones, false alarms per hour and delay are measured.
- [ ] **S4. Typical mistakes** `P2`
  - **What:** the review asks what kinds of mistakes Mnemo makes, beyond one good example.
  - **Done when:** the paper has tables per action and per object, and examples where Mnemo fails.

## H. Tasks for the team (start early, people need time)

- [ ] **H0. Small copies of the 20 home recordings** `P0` `with the team` (H1, part of H2, F5 and E4 need them)
  - **What:** run `colab/home_videos.ipynb` on Kaggle (no GPU, 1 to 4 hours, nothing to watch) and save its output as the private dataset `engram-adl`.
  - **Done when:** the dataset has P_01.MP4 to P_20.MP4 and the team can open it.
- [ ] **H1. Write 200 questions** `P1` `with the team` (after H0, before E4)
  - **What:** two teammates watch 10 home recordings each and write 10 questions per recording with the true answer and time, before seeing any result of the system. Each question is written in two wordings. The page `questions.html` of the team kit leads through it (`evaluation/human/`).
  - **Done when:** 200 questions are saved and `python -m evaluation.human.kit questions` finds no problem.
- [ ] **H2. Mark which medicine, drinking and eating moments can be seen at all** `P1` `with the team` (before E4)
  - **What:** in 8 medicine clips we looked at, the tablet was almost never visible, and a few videos are not first-person. Two teammates mark each of the 365 test events, without seeing any result. We then report all events and the visible ones (evaluation plan, A0.5). The page is `moments.html` of the team kit.
  - **Done when:** every event is marked by two people and `python -m evaluation.human.kit moments` has saved the result with their agreement.
- [ ] **H3. Judge 300 diary lines as right or wrong** `P2` (after E4)
  - **What:** two teammates see a line with its 4 seconds of video, without knowing which system wrote it. They mark it as right, right but not annotated, almost right, or invented.
  - **Done when:** both have judged 300 lines and their agreement is calculated.
- [ ] **H4. Write 150 time phrases with their exact times** `P2`
  - **What:** one teammate writes phrases such as "after lunch", and another notes the exact time range each one means.
  - **Done when:** 150 phrases with their ranges are saved.
- [ ] **H5. Judge the "where" and "what" answers** `P2` (after E4)
  - **What:** about 40 questions need a place, a thing or a number as the answer. Two teammates compare each system's answer with the true one by meaning, without knowing which system wrote it.
  - **Done when:** both have judged all of them and their agreement is calculated.

## V. Speed and devices

- [ ] **V1. Make Qwen faster** `P2` (after D2)
  - **What:** it needs 1.14 seconds per second of video, so it is slower than real time. Options: the 2B model, 4 pictures instead of 8, 4-bit weights, several windows per call. The `val` run measures all of them except the 4-bit weights.
  - **Done when:** a table shows speed against quality on validation videos, and one setting runs below 1.0 with at most 5% fewer actions found.
- [ ] **V2. Speed, memory and energy on the laptop** `P2`
  - **What:** the review says "wearable" is not shown. We measure the laptop, since buying a device is not an option.
  - **Blocked:** the laptop's power counters need a one-time administrator permission.
  - **Done when:** the small models and a small Qwen are in one table.
- [ ] **V3. The small model on a phone** `P3`
  - **What:** on a phone we already own. No recording and nothing to buy.
  - **Done when:** its speed and memory use are in the V2 table.

## APP. The Mnemo app (`software` repository)

- [ ] **APP1. Use the better prompt** `P1` (after D1, D2)
  - **What:** the app still uses v6 by default. At home, v3 finds clearly more (175 against 114, luck removed).
  - **Done when:** the default is v3, the tests pass, and one real recording has gone through with Qwen.
- [ ] **APP2. Move the frozen system into the app** `P2` (after E3)
  - **What:** the new small models and the "can't tell" answers exist only in the research code today. D1 and D2 reach the app by themselves, because it uses the same file.
  - **Done when:** the app and the evaluation give the same answers for the same video.
- [ ] **APP3. Privacy controls** `P2` `with the team`
  - **What:** the diary is only text, but it can still say a lot about someone's day and about other people.
  - **Done when:** the diary does not describe other people, storage is encrypted, old entries are deleted automatically, and a caregiver sees only the intake log and alerts.
- [ ] **APP4. Live mode with a short delay** `P3` (after V1)
  - **What:** live mode exists in the backend, but it has to skip many moments because Qwen is too slow.
  - **Done when:** a 10-minute live test never lags more than 45 seconds and describes at least 90% of the moments the small model picks.

## W. Paper and public claims

- [x] **W1. Correct the "17 to 30" claim** (4 Dec)
  - The same diary lines at wrong times still match 25 of 69, so the real gain is about 5 and could be zero. The README, the old demo page and the paper draft now say so. The website is corrected too, but not uploaded yet (your decision). The Phase-2 report and slides were already submitted and still have the old number.
- [x] **W5. Links to the renamed GitHub account** (4 Dec)
  - README, website, the app's Kaggle notebook and all git remotes use `imlikhiths`.
- [ ] **W2. Rewrite the paper around the new results** `P1` (after S1)
  - **What:** the draft rests on the old, small tests. The new paper is built on the three main results and says plainly where Mnemo loses.
  - **Done when:** the guide has read the whole draft, and every number in it can be traced to a result file.
- [ ] **W3. Update the related work** `P2` `with the team`
  - **What:** read the new 2026 papers in full (SuperMemory-VQA, CapMem, LightMem-Ego, ProactEgoMem, EgoTrigger) and check every citation.
  - **Done when:** every citation has been checked against the paper itself.
- [ ] **W4. Point-by-point reply to the review** `P1`
  - **What:** the table at the end of this file is its start.
  - **Done when:** every point of the review has an answer that points to a number or a section.

## R. Repository

- [x] **R1. A second copy of this work** (4 Dec)
  - The branch `evaluation` is on GitHub and is pushed after every finished task.
- [ ] **R2. Merge into `main` and update the README** `P2` (after E3)
  - **What:** `main` is what visitors see on GitHub, and it still shows the old state.
  - **Done when:** `main` contains the evaluation, all tests pass, and the README has the new numbers.
- [ ] **R3. Remove replaced code** `P3` (after I1)
  - **What:** `intake/extract.py` and `colab/intake_features.ipynb` were replaced by the new feature run. Old code that still looks usable leads to mistakes.
  - **Done when:** they are gone and all tests pass.
- [ ] **R4. Run the tests automatically on GitHub** `P3`
  - **What:** today the tests run only when someone remembers to.
  - **Done when:** every push shows pass or fail on GitHub.

---

## Decisions we need

1. **You and the guide:** what does the paper promise about medicine? (I3, after I1)
2. **You:** do we train our own diary writer? (D4)
3. **The guide:** is a small questionnaire with caregivers or doctors possible, with ethics approval? Without it we aim for Expert Systems with Applications and keep every claim non-clinical.

## Done and verified

- [x] Evaluation plan fixed before any test: `docs/evaluation_plan.md` (27 Nov, `ae3b8a6`).
- [x] Training, validation and test videos chosen once and locked. They rebuild identically (`tests/test_eval_sets.py`).
- [x] EPIC videos on Kaggle: validation (38 of 38 in the log) and training (the feature notebook refuses to start if one is missing, and it started). The test part is checked in F5.
- [x] Every system gets its own Qwen run: 82 diaries made on Kaggle without an error (3 Dec).
- [x] Prompt chosen on validation videos: v3, also with luck removed, 175 against 114 (`evaluation/gate_results/g0.md`, 4 Dec).
- [x] Research code: 158 tests pass (3 Dec, `6252f1e`). Mnemo app: 20 of 20 tests pass, with PostgreSQL (4 Dec).

## Review of 25 November: where each point is handled

| Review point | Tasks |
|---|---|
| 1. The small model wins at one setting only; weak comparisons; few training pieces | M1 to M4, V1, S2 |
| 2. Small tests, reused outputs, a leading question, strict scoring | locked data sets and own runs (done), D2, E1, E4, H3 |
| 3. Too few questions, weak comparisons, easy "no" questions | A1, A3, A6, H1, S1 |
| 4. Medicine, stove and fridge never tested; "no" mixed up with "not seen"; only kitchens | I1 to I3, H2, A1, S3, E4, E5 |
| 5. "Wearable" is not shown | V1 to V3 |
| 6. No clear contribution, old related work | I3, W2, W3 |
| 7. Search not tested | A4, A5 |
| 8. Privacy | APP3, W2 |
| Smaller points | W1, W2, S4 |

## Log

- **4 Dec 2026 (evening):** M1 finished. New state memory and a trustworthy test for it (D2). The Kaggle run `val` is ready.
- **4 Dec 2026:** tracker created. Found while checking: D1, D2, F2, the cause behind I1, W1, A2, E6. D1, E1, E6, F1 and R1 finished. The team kit for H1 and H2 is ready.
- **3 Dec 2026:** prompt v3 chosen.
- **27 Nov 2026:** evaluation plan fixed.
