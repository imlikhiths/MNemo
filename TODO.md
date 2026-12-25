# Mnemo: development tracker

This is the single list of what is done, what comes next and what counts as finished. Last updated: **13 December 2026**.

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
| Prompt for Qwen | chosen (v3), faster than real time; our own trained writer not kept (9 Dec, A0.8) | |
| Diary lines | read correctly, empty ones left out | |
| State memory | 0.86 against 0.71 on all validation videos | done (D2) |
| Small models that pick the moments to describe | on validation no better than evenly spaced moments; on 18 Dec they became Mnemo's main mode again (plan A5): a wearable is idle much of the day, and they skip those moments. Describing every moment is reported as the ceiling (60.1% against 56.7% on validation) | done (M3); guide to confirm |
| Medicine, drinking, eating | detector done (9 Dec, gate G1 passes): finds 70% of events with 42% of its alarms right; medicine set aside (12 Dec), reported as an open problem | title (W2) |
| Answering questions, with "can't tell" | validation (12 Dec, after A6 and A9): Mnemo is right in 60% of questions without medicine, Qwen asked directly in 66% (rehearsal, 13 Dec; not clearly different), captions 57%; about 2 seconds per answer against 20; same verdict for both wordings 92%; "can't tell" when 30% of the period was not filmed: fewer confident mistakes, but not clearly fewer than Qwen asked directly; about medicine it never says a plain "no" | E4 |
| Judging and questions by people | pages ready, the team can start | H1, H2 |
| Final tests | system frozen (13 Dec), test lists ready, about 39 GPU-hours; not started | F5, then E4 |
| Paper | to be rewritten around the new results | W2 |

## The path

1. ~~**E3:** freeze the system.~~ Done 13 Dec.
2. ~~**E3b:** the rehearsal.~~ Done 13 Dec. Next **F5:** the features of the test videos.
3. **E4:** the final tests. The team tasks **H1 and H2** must be finished before this.
4. **S1 to S4, then W2 to W4:** results, paper, reply to the review.

---

## D. Diary (Qwen's answers become lines)

- [x] **D1. Places end up inside the object's name** (4 Dec)
  - **Fixed:** all 14,331 lines Qwen wrote in the prompt test are now read correctly: no object or place contains an arrow, and a line with several actions gives several diary lines. Code: `modules/vlm_logger.py`. 28 real lines are unit tests (`tests/test_did_lines.py`).
  - **Checked:** with the same saved answers the prompt test finds 15 more true actions than before, all 191 research tests and 20 app tests pass. The 24 old lines with this fault in the app's own diary were repaired (backup in `backups/`).
- [x] **D2. The state memory invents changes** (5 Dec)
  - On all 44 validation recordings, each person left out in turn: the new memory tells open from closed with balanced accuracy 0.86, the old one 0.71, the last action line 0.64 (0.5 is guessing). Doors 0.91, taps 0.90, stoves 0.75. Each kind of object has its own threshold, chosen on validation (`modules/state_memory.json`). Table: `evaluation/gate_results/state_memory.md`.
  - The "is it still open?" question is gone: it found +19 actions (range −16 to +48, not clearly more) for 46% more GPU time.
  - Diary lines about changes still come from what Qwen reports, because without them the diary finds 41 fewer true actions (range 6 to 90). Stricter rules lost 8 to 29. So no true action is lost. Written into the plan as A0.7.
- [x] **D3. Lines that say nothing** (4 Dec)
  - "moves camera", "moves hand" and similar lines are left out: 7% of all lines with prompt v3. The prompt test gives exactly the same numbers, so no true action was lost. "Washes hands" stays.
- [x] **D4. Train our own diary writer** `P1` (you said yes on 5 Dec). **Done 9 Dec:** the original Qwen stays (`evaluation/gate_results/writer.md`); step 5 done the same day.
  - **What:** Qwen as it comes finds 32% of the labelled kitchen actions on validation (6% by luck), and the 2B model only a third of that. We train a copy on the kitchen videos of the 22 training people (and on the Charades-Ego homes, so it keeps working outside kitchens). Every system is then tested with our writer, and once more with the original Qwen.
  - **Done when:** on validation people it finds clearly more actions above luck than the original, and the diary stays as good outside kitchens. If not, we keep the original. The exact rule and all training settings were fixed before training: plan, amendment A0.8.
  - **Steps:**
    1. *Teacher pass (Kaggle, two accounts), done 6 Dec:* all 1,483 recordings in 134 min per account, no failure; every one of the 15,981 windows has a readable answer (7,815 EPIC, 8,166 Charades-Ego). the original Qwen describes every window of the training recordings (`evaluation/jobs/writer-teacher.json`: 521 EPIC pieces and 962 Charades-Ego videos of training people, 8.7 h of video per account). Its PLACE and STATE lines become part of the targets. Checked: no validation or test person, dry run passes.
    2. *Targets (laptop), done 6 Dec:* `python -m writer.data` (code `writer/data.py`, Charades-Ego table `writer/charades_lines.csv`). 15,981 windows; Qwen's PLACE line, its last STATE line per known thing, DID lines from the labels. Read back with the diary's own parser and scored with the scorer's own vocabulary, on the training recordings: 8,216 of 8,238 kitchen actions (the 22 missing are "green bean", which the scorer reads as a colour), 1,850 of 1,850 open/close actions, every labelled medicine and drinking moment, 411 of 412 meals. The original Qwen on the same windows: 2,838 kitchen actions (1,090 by luck). Fingerprint of `targets.jsonl`: sha256 dba197669c48. Fixed while checking: short actions across a window border, repeated and contradicting STATE lines, sentences as places, and "holds" lines (not one of the prompt's verbs); A0.8 updated before any training.
    3. *Training (Kaggle):* `writer/train.py` and its notebook, tried first with a tiny model on the laptop. **Trainer ready (6 Dec):** cuts the windows with the diary's own reader (about 3.8 GB of pictures), trains on two GPUs, saves a checkpoint every 100 steps and continues after a stop; 2% of the recordings are only watched. Unit tests: the writer gets exactly the token ids and pixels the diary sends, and only the answer is learned. Tried on the laptop with a tiny random model, also with two processes; the describer loads the adapter (`adapter=`). **Notebook ready (7 Dec):** `colab/writer.ipynb` (made by `tools/make_notebooks.py`) checks the fingerprint of `targets.jsonl` (dba197669c48, a private Kaggle dataset: it comes from labels that are not on GitHub), cuts the pictures, trains on both GPUs and stops by itself before Kaggle's 12 hours. Tried on the laptop twice with the tiny model: a run stopped after one step, then a second run with the first one's output attached continued from the checkpoint, kept the pictures and saved the adapter. **Trained (7 Dec):** all 1,956 steps (15,653 windows, one pass) in 5.4 h on two T4s, no broken numbers. Loss on the 328 windows it never learned from: 1.91 before, 0.31 after (on its own windows at the end about 0.32: it did not memorise). Adapter fingerprint 74c188d30c8c; all 504 pieces have the right names and sizes for Qwen3-VL-4B. Kept in `evaluation_work/runs/writer-train/` and in the Kaggle output (not in git: 132 MB).
    4. *Validation run with the writer (Kaggle), then the decision by A0.8.* **Ready (8 Dec):** `evaluation/jobs/val-writer.json` is the original's 44 validation jobs (every window, lines-v3, 8 frames, 4B); only the adapter differs (checked job by job). The diaries notebook finds the adapter by its fingerprint and refuses any other; dry run on the laptop: stops with a clear message without it, finishes with it. About 2.5 to 3 h on one account (the original needed 4.6 GPU hours). **First try (8 Dec) stopped after 2 minutes, before any window:** the diaries notebook used Kaggle's own peft 0.21.2, which refuses Kaggle's old torchao while loading the adapter; training had installed peft 0.22.0. The diaries notebook now installs 0.22.0 as well and checks it before the run (dry run passes again). **Done (9 Dec): the original Qwen stays** (`evaluation/gate_results/writer.md`, plan: gate results). The second try ran all 44 jobs in 79 min on two T4s, no error. Kitchen actions above luck: 455 against 462 (−7, 95% range −47 to +30), so condition 1 is not met. The other three are met: drinking and eating +29 (+5 to +57), state memory 0.885 against 0.863, 99.8% readable (the other 9 answers say only "PLACE: unknown"). It writes shorter answers and is almost twice as fast (0.42 against 0.78 GPU s per video s). Reported as a negative finding. Kept in `evaluation_work/runs/val-writer/`. **Decision code ready (8 Dec), before any result:** `python -m evaluation.analyze writer --diaries <the writer's run> --original <the run of 5 Dec>` checks the four conditions of A0.8 and writes `evaluation/gate_results/writer.md`. Tried on the laptop with made-up writers whose answer is known: a copy of the original (stays, difference exactly 0), the 4-frames answers (stays; −137 kitchen actions, the same as in `val.md`), the original against the 4-frames answers (replaces), one recording missing or one diary with another adapter (no decision). Unit tests for the borders of each condition.
    5. *The answering run on validation again (Kaggle), with the balanced questions (A8) and the diaries of the writer that is kept (the original Qwen's, from the run of 5 Dec): the first answers to the new questions, and the last check of all three systems before E3.* **Done (9 Dec):** all 84 jobs in one run (code 1d91b90): every Mnemo and captions answer readable, 542 of Qwen-direct's 546. Useful answers without camera-off time: Qwen asked directly 59%, Mnemo 53%, captions 51% ("always yes / never" 42%); Mnemo minus Qwen-direct −6 points (95% range −15 to +3), so Mnemo is not more often right. On medicine, drinking and eating with camera-off time, Mnemo with its "can't tell" rule is confidently wrong in 14% of answers, against 26% without the rule, 33% for Qwen asked directly and 33% for captions, but gives 13 points fewer useful answers than without the rule (new task A9). Same verdict for both wordings: 82% (A6). Reports: `evaluation/gate_results/answers_balanced.md` and `endpoints_preview.md` (`python -m evaluation.endpoints_preview`). Kept in `evaluation_work/runs/val-answers-balanced/`.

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
  - **13 Dec:** 33 frames per second with 8 processes and nothing else running, but on battery (30 clips, 9,000 frames). To be measured once more with the laptop plugged in.
  - **Done when:** the normal command reaches at least 35 frames per second with 8 processes and nothing else running.
- [x] **F3. A command that checks feature files** `P1` — Done 13 Dec
  - **What:** F0 was done with a one-off script. The final test features need the same check.
  - **Done when:** one command prints the F0 table and fails on a damaged or missing file, with a unit test.
  - **Result (13 Dec):** `python -m tools.check_features --stage test` (or `dev`). It opens every file, checks that all numbers are numbers and that the times cover each video from start to end without a hole, prints one line per set, and ends with an error when something is wrong (`tests/test_check_features.py`, 10 tests). It repeats the F0 table: 491 of 521 training pieces, 30 of 30 validation clips, 3 of 3 sessions. Picture features: all 1,307 training videos and 468 validation videos are good.
- [x] **F4. The remaining intake features** `not needed (7 Dec)`
  - **What:** 1,192 training videos and 7 validation sessions, 13 hours of video, about 2 hours on the laptop after F2. They are not worth running until I1 has chosen what the detector should look at.
  - **Done when:** all 1,872 recordings have features, or the plan says which ones are not needed.
  - **Closed (7 Dec):** I1 chose picture features (plan A0.10), so the detector does not use these hand features. Checked: only the intake trainer's `--input hands` and `intake/extract.py` read them (R3 can remove that code).
- [ ] **F5. Features for the test videos** `P1` (after E3; the home videos also after H0)
  - **What:** 22 hours of video, on Kaggle. The notebook stops if a test video is missing from a part that is attached, which also checks the `engram-epic-test` dataset.
  - **Also (from I2):** the intake detector's picture features (`intake/pictures.py`, CLIP twice a second) for every test recording, because ENGRAM uses the detector to choose windows (threshold 0.500) and for its "can't tell" alarms (0.677).
  - **Ready (13 Dec):** `colab/test_features.ipynb` for the kitchen and ADL videos (no GPU hours; tried on the laptop with small test sets). The 760 Charades-Ego test videos are on the laptop and all can be read to the end; their features are made there.
  - **In two runs (13 Dec):** `engram-adl` (H0) does not exist yet, so the notebook now takes the videos that are attached and says which part is left. First run: the kitchen (5.6 hours of video), zip `test_features_kitchen_0.zip`. Second run, after H0: the 20 home videos (9.1 hours), zip `test_features_home_0.zip`. F5 is finished only when both are there.
  - **Kitchen + Charades-Ego done (15 & 25 Dec):** `test_features_kitchen_0.zip` checked with F3 (8/8 sessions, 100/100 clips, 145/145 pictures). Charades-Ego test hands finished 25 Dec (58 min, 8 workers): `charades_sessions` 6.1 h, 27/27 recordings hands good, 760/760 videos pictures good — `every file is there and undamaged`. **Left:** the 20 ADL homes (`test_features_home_0.zip`, Kaggle CPU run with `engram-adl`).
  - **Done when:** every test recording has features and F3 passes.

## M. Small model that picks the moments worth describing

- [x] **M1. Train it on the downloaded kitchen features** (4 Dec)
  - Five training runs on 491 pieces from 22 people, scored on the five validation people (average precision, mean and spread): picking up and putting down 0.55 ± 0.01 (chance 0.40), opening, closing and switching 0.37 ± 0.01 (chance 0.24), both 0.46 ± 0.005. The best run is kept (`models/small/gate_seed0.pt`).
- [x] **M2. Turn its scores into "describe" or "skip" for every video** (4 Dec)
  - `python -m evaluation.choose_windows` compares our model, the old one and five simple rules on the same saved answers, always with the same number of descriptions. No GPU is needed. Tests: `tests/test_choose_windows.py`, `tests/test_eval_found.py`.
- [x] **M3. Choose its threshold and compare it with simple rules** (5 Dec)
  - Threshold 0.55, by the plan's rule. Our model then describes 30% of the moments and finds 44 kitchen actions above luck. Evenly spaced moments find 40 (+5, range −11 to +20), the best simple rule ("picture change") 41, the draft's old model 25 (+19, range +4 to +38). Every moment finds 76. Table: `evaluation/gate_results/g2.md`.
  - **What we may claim:** not worse than simple rules, clearly better than the old model. Not: "it picks better moments than simple rules".
- [ ] **M4. Hand-contact detector as a comparison** `P1` `with the team`
  - **What:** the review asks for it by name (Shan et al. 2020).
  - **Done when:** it has run on the validation clips, or the reason it cannot be installed is written in the reply to the review.

## I. Medicine, drinking and eating

- [x] **I1. Find something that can see them** `P0`
  - **What:** a trial detector was no better than chance for medicine (0.03 against 0.03) and eating (0.10 against 0.09), and slightly better for drinking (0.16 against 0.08). The reason: in these videos a hand is found in only 13 to 19% of the frames, against about 55% in kitchens. Often no hand is in view at all. Qwen also recognised medicine in only 1 of 22 cases. We will compare the hand features with picture features from a small ready-made image model, on the same people. About an hour on the laptop.
  - **So far (4 Dec):** same 115 training and 95 validation videos for both, 3 training runs each (average precision, chance in brackets). The full comparison with all 1,307 training videos is running.

    | Input | medicine | drinking | eating |
    |---|---|---|---|
    | hand features | 0.03 (0.03) | 0.14 (0.08) | 0.11 (0.09) |
    | picture features | 0.07 (0.03) | 0.15 (0.08) | 0.19 (0.08) |
  - **Result (7 Dec): picture features.** All 1,307 training videos, all 11 validation sessions (3,927 windows), 5 seeds, mean ± SD (chance in brackets): medicine 0.067 ± 0.017 (0.017), drinking 0.206 ± 0.027 (0.075), eating 0.381 ± 0.014 (0.117), any intake 0.404 ± 0.026 (0.190). Three to four times chance for each kind, but medicine is still low. Optimistic, because each seed's best epoch was chosen on the same windows; the test people give the honest number. Hand features could not be run on all videos (only 115 have them) and were worse on the same videos. Written into the plan as amendment A0.10 and the gate result "Intake input"; full table: `evaluation/gate_results/intake_input.md`. Chance now comes from `model.small_tcn.window_chance`.
  - **Watch out:** these videos come from a forehead camera, which tips up when someone drinks. Our camera sits on the chest and does not. The chosen input must also work without camera movement.
  - **Done when:** both inputs are scored on the validation people and the better one is written into the plan with its distance from chance. If nothing beats chance for medicine, that is written down too.
- [x] **I2. Train the detector with that input** `P1` (after I1) — Done 9 Dec
  - **What:** 5 training runs, and the best one on validation is kept. Its alarms also feed the "can't tell" answers.
  - **7 Dec:** the 5 runs exist (picture features; seed 1 is best on validation: `models/small/intake_pictures_seed1.pt`). Left: gate G1 on the validation people, and picture features (`intake/pictures.py`) for every recording the system runs on, because the window choice uses this detector (`evaluation/selectors.py`).
  - **Done when:** gate G1 is decided: at least 70% of events found, with at least 30% of its alarms correct.
  - **Result (9 Dec): G1 passes.** How it is counted was written into the plan first (amendment A0.12, commit dd934f9), then run on the 11 validation sessions (3,510 windows, 201 events). At threshold 0.677 the detector finds 141 of 201 events (70%), and 42% of its alarms are on an event (blind alarms: 21%). So its alarms may be used in the "can't tell" rule (A9). For choosing the windows Qwen describes, its threshold is 0.500: 90% of events found, 47% of windows described. Medicine 13 of 22 found at 0.677, but only because some alarm went off near it: the chosen run is the weakest of the five at medicine itself (0.044, chance 0.017). Optimistic numbers, because everything was chosen on these sessions. Full table: `evaluation/gate_results/g1.md`.
  - **Picture features for the other recordings:** all validation questions about medicine, drinking and eating are on these 11 sessions, which have them, so A9 can start. The test recordings get theirs in F5.
- [ ] **I3. Decide what the paper promises about medicine** `P1` (after I1; you and the guide)
  - **What:** "Did I take my tablets?" is the example the paper opens with. If medicine cannot be detected, the paper has to lead with drinking, eating and appliances, and report medicine as an open problem.
  - **Done when:** the decision and the paper's title are written in the plan.
  - **Decided (12 Dec, with the guide): medicine is set aside.** The paper leads with drinking, eating and the kitchen; medicine is reported as an open problem. Medicine questions are still asked and scored, but the main results (PE1, PE3) count the others, and medicine is reported next to them. Written into the plan as amendment A0.13. Left: the title, chosen when the paper is rewritten (W2).
- [ ] **I4. Look for clearer medicine clips in Ego4D** `P2`
  - **What:** its written descriptions can be searched for "pill" and "medicine", and its videos may show the hands better. The access keys may need renewing.
  - **Done when:** we know how many there are and whether they are worth adding to the training.
  - **Set aside (12 Dec):** medicine is set aside (I3), so this is not done unless that changes.

## A. Answering questions

- [x] **A1. Run the answering with the real Qwen** (6 Dec)
  - **What:** three systems have to answer the same questions: Mnemo with "can't tell", captions plus a language model, and Qwen asked directly. They are written and unit-tested (`query/coverage_qa.py`, `evaluation/qa_baselines.py`) but have never run with Qwen. **Ready (5 Dec):** the Kaggle notebook `colab/answers.ipynb` (made by `tools/make_notebooks.py`) and its runner `evaluation/run_answers.py`: 28 jobs, 331 questions, each asked in two wordings for Mnemo. Dry run on the laptop with the diaries notebook's own output as input: every file arrives, as a folder or as the zip. **First Kaggle try (5 Dec) ran out of GPU memory** after 1 of 84 jobs: for a single long prompt (the captions system, about 16,000 words) PyTorch on a T4 built the whole word-by-word table (16 GB), and one error stopped all remaining jobs of that GPU. Fixed: the memory-saving attention kernel is used on such GPUs (same output, unit test), too-long captions are halved and the size that fits is kept (as pictures are for 'direct'), and a failing job no longer stops the others, in both runners. Each job now records its peak GPU memory.
  - **Done when:** all three answer the validation questions on Kaggle and at least 98% of the answers can be read automatically.
  - **Result (6 Dec, validation, code 79d0b48):** all 84 jobs, every answer readable (0% unreadable). Confidently wrong: Mnemo 20%, captions 22%, Qwen looking directly 27%; with camera-off stretches and "can't tell", Mnemo 7% against 30% for Qwen looking directly. **But** the questions are 81% "yes, it happened", so always answering yes is as often right (68%) as every system. See A8. Report: `evaluation/gate_results/answers.md`.
- [x] **A2. One way of answering for the app and the paper** `P1` (before E3) — Done 12 Dec
  - **What:** the app answers with its own rules (`software/services/api/answers.py`) and the evaluation with another module. The paper has to test what the app really does.
  - **Done when:** both use the same module and both test suites pass.
  - **Plan (12 Dec):** one module in mnemo, `query/ask.py`, that the app calls with its database and the evaluation with a saved diary. A typed question (the app, and the questions people write, H1) has its typing slips corrected, then goes one way: counting ("how many times"), open or closed now (the last open / close / on / off seen, as the app does today), "when" and yes/no through exactly the paper's Mnemo (`query/coverage_qa.py`: its prompt, 60 diary lines, the model only reads the diary, "can't tell" when 30% of the period was not filmed, with the app's own camera-off times from its recordings), and "where / what" as a short free answer. Questions made by the evaluation's rules go straight to the paper's Mnemo, as validated; a test checks that their prompts do not change. The app's `services/api/answers.py` keeps only the reading of its database. Not in A2: the state memory of the paper in the app (the app keeps one model answer per diary line, not per moment), and times like "after lunch" (A5).
  - **Result (12 Dec):** `query/ask.py` (mnemo) is the one module; the app's `services/api/answers.py` now only reads its diary, recordings and stored search vectors and calls it, and its "left open" alerts use the same open / close / on / off. Plan amendment A0.16. Checked on all 1,092 validation question texts (both wordings, with and without camera-off time): typed into the module, every one gives the paper's Mnemo exactly the prompt of the validated runs, and with the model's saved replies exactly the same verdict. The check found and fixed three faults that the app had or would have had: the typing fix turned "after" into "water" (and "wash" into "was", "hand" into "and"); "Since 9:02, have I had my tablets?" was not read as a yes/no question; and "Did I turn on the hob after 9:16?" was answered as "is it on now?". Without the big model the app still answers counts and "did I close the fridge?" from the diary. Tests: mnemo 270 passed (9 new, `tests/test_ask.py`), the app 17 passed and 3 skipped (no database server), as before; one app test about live batching failed once in three full runs, timing only, nothing to do with answering. The app's change is on GitHub on its own branch (`shared-answers`), not yet merged. The check is now a tool, `python -m evaluation.same_answering`, to be run after every change of the answering code.
- [x] **A3. How many frames "Qwen asked directly" can take** (gate G3, 6 Dec)
  - **What:** this comparison has to see as much of the video as the GPU allows, or the reviewer will call it unfair.
  - **Done when:** the largest of 32, 48, 64 or 96 frames that fits on the GPU is written in the plan.
  - **Result:** wide videos (EPIC) take 96 pictures (12.1 GB of the T4's 15.6). Upright Charades-Ego videos give each picture twice the size, and there 48 fit (15.1 GB). Captions: 40,000 characters fit everywhere, 80,000 not on the longest. In this run each GPU stepped down when it first ran out, so some recordings got more than others; for the test the sizes are fixed in advance (plan, A0.9).
- [ ] **A4. Test the diary search** `P2`
  - **What:** a right answer needs the right diary line to be found first.
  - **Tool built & validated (25 Dec):** `evaluation/retrieval.py`, `tests/test_retrieval.py`, `evaluation/gate_results/retrieval_val.md`. On validation `engram-chosen`: homes R@20 keyword **54.2%** → hybrid **94.0%** (R@40 **95.2%**); kitchen sessions R@40 keyword **41.3%** → hybrid **60.0%** (`states` 73.3%, `captions` 77.3%). Test run waits for E4.
  - **Done when:** a table shows how often the right line is among the first 5, 10, 20 and 40, for keyword search and for combined search.
- [ ] **A5. Understand times in questions** `P1` `with the team`
  - **What:** Mnemo reads "today", "yesterday" and "this morning", but not "after 9:12", "last night" or "on Monday". It then searches the whole day. A new `query/time_phrases.py` reads them.
  - **Done when:** it passes its 60 test questions, the app and the evaluation use it, and the share of the 150 phrases (H4) read exactly right is measured.
  - **Built (13 Dec); only the H4 measurement is left.** `query/time_phrases.py` reads clock times ("after half past nine", "between 9 and 10"), days and dates ("on Monday", "last week", "on 10 December"), parts of the day ("last night"), "2 hours ago" and meals ("after lunch", placed by the eating lines of the diary). It passes 79 test questions with a time and 14 that only look as if they had one ("one by one", "set the table for dinner"). The app and the evaluation use it (plan A0.18). Also new: "Is the stove still on?" remembers last night, and "When did I last eat fish?" names an earlier day when it was not today. The paper's prompts are unchanged, letter for letter (1,092 of 1,092 against the code of the Kaggle run).
  - **For H4:** the person who notes the times uses the table at the top of `query/time_phrases.py`.

- [x] **A6. Answers are judged by meaning and facts, not by wording** `P1` (before E4) — Done 12 Dec
  - **What:** Mnemo has no prepared questions or answers. It builds each answer from the diary, so its words will differ from ours. The rules are in the evaluation plan (A0.2). Yes, no, can't tell and times are read from the answer automatically. "Where" and "what" answers are judged by people (H5).
  - **Done when:** one scoring module applies these rules with unit tests, and on validation questions asked in two wordings at least 90% get the same verdict both times.
  - **First check (6 Dec):** 295 of 331 (89%), just under 90%.
  - **Second check (9 Dec, balanced questions):** 223 of 273 (82%), further below 90%. Next: find out whether the answers really change with the wording, or only how they are read.
  - **Result (12 Dec): 93%.** The answers really changed, they were not misread: of the 50 pairs that differ, 31 were the language model choosing between NO and CAN'T TELL for the same thing ("CAN'T TELL, the log does not mention medicine" against "NO, the log does not mention any tablet"), and in 31 of the 50 it had the same diary lines in front of it. Mnemo now reads the model's own CAN'T TELL as NO, "the diary does not show it", and says CAN'T TELL only through its camera-off rule (plan amendment A0.15, `query.coverage_qa.diary_verdict`, unit tests). Same verdict for both wordings: 254 of 273 (93.0%; drinking and eating 92%, kitchen 95%, medicine 90%). Mnemo is then as often right as Qwen asked directly on all questions except medicine (60.1% each, without camera-off time) and clearly better than captions (+3.4 points). **Corrected on 13 Dec (plan A0.19): Qwen asked directly had only 48 pictures in that run instead of 96; with the right number it is at about 65%.** Report: `evaluation/gate_results/a6.md`.
  - **Side effect found and fixed (12 Dec):** about medicine, the same change turned most "can't tell" answers into a confident "no": mistakes went from 15% to 38% of the 40 medicine questions. The diary saw 1 of 22 medicine moments, so its "no" means nothing there. Mnemo now never says a plain "no" about medicine: it says it can't tell and to check the pill box (plan A0.17). Mistakes 2.5%, useful answers 0%. Same verdict over all questions: 251 of 273 (91.9%), still above 90%. Answers about drinking, eating and the kitchen did not change.
- [x] **A8. Questions where "always yes" is not enough** `P0` (before E4)
  - **What:** 81% of the yes/no validation questions have the answer "yes, it happened", so a system that always says yes is right as often as ours (68%). The dangerous mistake, "yes" when it did not happen (a missed dose looks taken), sits in the 19% that are "no": Mnemo 27%, Qwen looking directly 37%.
  - **Fix:** as many "it did not happen" questions as "it happened" ones (for example "since 10:40, have I …?" asked after the last time), and every result reported separately for both, next to the "always yes" row. Written into the plan before any test run.
  - **Done when:** the question maker gives equal numbers on validation (unit test), and the report shows both halves.
  - **Done (7 Dec):** you chose the best way, not the quickest. Every yes/no question now has a twin with the opposite answer about a period of exactly the same length: "Did I drink anything after 9:12?" asked at 9:20 (nothing since the drink before: no) next to the same question around a real drink (yes); the same action before and after its last time (kitchens); "today?" asked at one moment for a kind that has happened and one that has not. Validation: 210 yes/no questions, as many yes as no in every recording; medicine, drinking and eating have 60 "no" instead of 17. A unit test checks every validation question against the labels (none wrong). Plan: section 4 rewritten, amendment A0.11. The report already shows both halves next to "always yes" (6 Dec). `evaluation/jobs/val-answers.json` now holds the new questions; the old run is kept at its commit (ed4902d). Next: D4 step 5.

- [ ] **A7. The picture model runs with a wrong setting** `P2`
  - **What:** the app's picture search uses CLIP with a slightly different activation function than it was trained with (`CLIP_ARCH` in `config.py`), which blurs its picture descriptions. Stored descriptions would have to be made again.
  - **Done when:** both settings are compared on recognising rooms in the Charades-Ego videos, and the better one is used everywhere.

- [x] **A9. A "can't tell" rule that does not cost too many useful answers** `P1` (after I2, before E3) — Done 12 Dec
  - **What:** found on 9 Dec in the validation answering run with balanced questions, with the camera-off part of the rule only (the detector's alarms are not in yet). On medicine, drinking and eating questions with camera-off time, Mnemo with the rule is confidently wrong in 14% of answers, against 26% without it, 33% for Qwen asked directly and 33% for captions: lower than all three. But it gives 13 points fewer useful answers than without the rule (38% against 51%; one-sided lower end −28 points), and PE1 allows at most 10. The rule says "can't tell" whenever any part of the asked period was not filmed, so 48% of these answers become "can't tell". It never changes a "yes", so false "yes" answers (26% of the "it did not happen" questions) stay as they are.
  - **Done when:** a rule is chosen on validation only, with the detector's alarms from I2, written in the plan as an amendment before any test run, and its PE1 preview is reported whether or not it stays within 10 points.
  - **Result (12 Dec): "can't tell" only when at least 30% of the checked period was not filmed; the detector's alarms are not used.** Plan amendments A0.14 and A0.15, code `python -m evaluation.choose_cant_tell`, table `evaluation/gate_results/a9.md`. On the 113 validation drinking and eating questions with camera-off time: useful 62% (without the rule 67%: a drop of 5 points, worst case 8, within the plan's 10), confidently wrong 27% (without the rule 33%, Qwen asked directly 30%, captions 38%). Clearly safer than captions, only just safer than without the rule, and not clearly safer than Qwen asked directly, so on validation PE1 would not be met. (First chosen: 20%; after A6 changed how Mnemo reads its language model, the same choosing rule gave 30%.)
  - **Why no rule does better:** of the 30 confidently wrong "no" answers, only 6 were about a drink or meal while the camera was off. The other 24 were filmed, but the diary has no line about them. A rule about what was not filmed cannot catch those, and the detector's alarms are everywhere in a 2-to-10-minute period (with them, 66% of answers became "can't tell"). So every rule traded about one right answer for one avoided mistake. What would help is a diary that misses fewer filmed drinks and meals.

## E. Final evaluation

- [x] **E1. Show the luck level next to every "found" number** (4 Dec)
  - `evaluation/luck.py`, with tests. The prompt test shows it in every column, and the evaluation plan has it as Amendment A0.1.
- [x] **E6. One meal is one event** (4 Dec)
  - The test videos label many meals twice, so "eating" had 176 events instead of 117. They are merged in `evaluation/truth.py` with a unit test, and the prompt test was recalculated: v3 finds 261 and v6 156, or 175 and 114 without luck.
- [x] **E2. Even GPU shares and traceable results** (6 Dec)
  - **What:** every result now names its code and packages (the `val` run: commit a2e425d on both GPUs). But the GPUs were still uneven: 526 against 370 minutes. One recording (OUKK, 93 minutes) was filmed upright, which gives Qwen twice as many picture parts, so it took 297 minutes alone. One T4 was also 10 to 15% slower than the other.
  - **Fix (5 Dec):** a GPU takes the next unfinished recording whenever it is free, the largest first, instead of a split made in advance (`--claims`, in both notebooks). Unit test and dry run: two GPUs share one list without doing anything twice. The answering run (A1) is the first real test.
  - **Done when:** on Kaggle both GPUs finish within 20% of each other.
  - **Result:** the answering run: 231 and 232 minutes of work on the two GPUs.
- [x] **E3. Freeze the system** `P0` (after D2, M3, I2, A1 to A3) — Done 13 Dec
  - **What:** after this point nothing is tuned any more. It protects us from "you adjusted it on the test data", one of the review's main points.
  - **Done when:** one commit lists the prompt, the thresholds, the model files with their fingerprints and the question code, as the evaluation plan requires.
  - **Result (13 Dec):** `evaluation/frozen.json` (plan A1): 39 settings, 44 code files, 5 model files, the 526 test diaries and the 827 test questions. `python -m evaluation.freeze` names every difference; tried by changing one threshold: it is named, and the test run refuses to start. A test fails when a file the runs load is forgotten. The model files are backed up in `~/Documents/Engram/backups/frozen-models-2026-12-13`.
  - **Found on the way, all before any test run (plan A0.19):**
    - *The comparison was not fair to Qwen asked directly:* it had 48 pictures per question on 9 December instead of 96. On 149 questions asked both ways it is right 7 points more often with 96 (range +2 to +12). Estimate for the preview: about 65% against Mnemo's 60%, not "60% each". E3b measures it.
    - *Which diary:* the plan said Mnemo reads only the moments our small models choose, but everything was validated with the full diary. Choosing loses 40% of the kitchen actions even when it describes 67% of the moments, and is no better than evenly spaced moments. Mnemo therefore reads the full diary; choosing is its cheap mode and is tested next to it. **To tell the guide.** It can still be changed before the first test run.
    - *Four faults that would have hit the final test:* home recordings had no length without their videos; kitchen pieces were looked up under a wrong name and time; wide and upright videos in one recording stopped the hand features (2 of 11 validation sessions, possible in 19 of 27 test sessions); a cut-off download counted as a very short recording. All have tests. A dress rehearsal with short pieces of all four kinds of test recordings runs through every step.
  - **Not frozen yet:** the path for the questions people write (H1) and the final analysis (S1). They are frozen before the first test run.
- [x] **E3b. Rehearsal on the validation questions** `P0` (you start it on Kaggle, after E3) — Done 13 Dec
  - **What:** the frozen code answers the validation questions once more on the GPU. Two reasons. (1) Qwen asked directly had too few pictures on 9 December (48 instead of 96 on wide videos), so our comparison was not fair to it. (2) The cheap mode, in which Qwen describes only the moments our small models choose, has never been answered with. It also shows that the code that will run the final tests works on Kaggle.
  - **How:** `colab/answers.ipynb` with STAGE = `val-rehearsal` (already set). Input: the validation videos and the diaries of the `val` run, as on 9 December.
  - **Done when:** all 56 jobs are there, the preview of the main results is made again with them, and plan A0.19 has the new numbers.
  - **Result (13 Dec, frozen code 61a83d6):** all 56 jobs, no error. Right answers without medicine: Qwen asked directly 66%, Mnemo 60%, cheap mode 57%, captions 57%. The gap of 6 points to Qwen asked directly can still be chance (range −13 to +4); the full diary is clearly better than the cheap mode (+3, range +1 to +7). Confident mistakes on drinking and eating with the camera partly off: Mnemo 27%, Qwen asked directly 29%, not clearly fewer. Mnemo needs about 2 seconds per answer, Qwen asked directly about 20. Report: `evaluation/gate_results/endpoints_preview_rehearsal.md`.
- [ ] **E4. Final test runs** `P1` (after E3, E3b, F5, H1, H2; Kaggle GPU)
  - **What:** about 39 GPU-hours for the 526 diaries (it was 85 with the old way of asking), that is about 20 hours with Kaggle's two GPUs together, shared over accounts; then the answers.
  - **Ready (13 Dec):** the lists `evaluation/jobs/test.json` (526 diaries on 155 recordings) and `evaluation/jobs/test-answers.json` (827 questions made by rules, each with and without camera-off time). Both are part of the freeze.
  - **Done when:** every system has a diary and answers for every test recording. Nobody looks at a score before all of them are complete.
  - **From A2:** the questions people write (H1) are answered by typing them into `query.ask.ask`, as in the app (plan A0.16). `evaluation/run_answers.py` gets that path once their files exist.
- [ ] **E5. One full day of one person** `P2`
  - **What:** the review asks for a long recording and ours are 20 to 30 minutes. EgoLife has whole days.
  - **Done when:** one day is processed and scored, or the reason for leaving it out is in the reply to the review.

## S. Results and statistics

- [ ] **S1. Score the three main results** `P1`
  - **What:** dangerous wrong answers, open or closed, and answers over long recordings. With ranges that respect "same person", correction for several comparisons, and the standard test for two systems on the same questions.
  - **Done when:** the calculation gives the known answer on made-up data in unit tests, then runs on validation, then on test.
  - **Built (15 Dec), plan amendment A2:** `evaluation/final_analysis.py` scores PE1, PE2 and PE3 as sections 5 and 6 say, with the decision rules written down before any test answer exists. Recordings are resampled within their dataset, Holm correction per endpoint, exact McNemar next to it. It stops when an answer is missing, and it checks that the questions rebuilt from the labels are exactly the job file's (all 827 test questions match). 13 tests with made-up data (`tests/test_final_analysis.py`). On validation it gives the earlier numbers (`evaluation/gate_results/final_analysis_val.md`): PE1 and PE3 would not be met, PE2 would be (0.864 against 0.582).
  - **People's questions added (17 Dec), plan amendment A3:** `evaluation/typed.py` and the typed path of `evaluation/run_answers.py`. Mnemo answers them through `query/ask.py` as in the app; captions and pictures read the same kind of question and period from the words. Yes/no and "when" are scored automatically, answers in words are judged by people (H5). 8 tests (`tests/test_typed.py`); a dry run through the real runner on a validation recording; the validation report is unchanged. The runner, `evaluation/typed.py` and the analysis are frozen.
  - **Left:** when the 200 questions arrive: `python -m evaluation.human.kit questions <two files>`, then `python -m evaluation.typed jobs`, freeze again with the writers' file and the job file; then the test run.
- [ ] **S2. The other results in the plan** `P2`
  - **What:** cost and waiting time, model size, diary quality, lines that describe other people, and Ego4D.
  - **Cost and waiting time built (24 Dec), plan A5.1:** `evaluation/cost.py`, validation report `evaluation/gate_results/cost_val.md` (kitchen sessions: every window 0.70 GPU s per video s, Mnemo 0.20). Left: run once on test.
  - **Done when:** each item in section 5 of the plan has a table or a written reason.
- [ ] **S3. "Left open" alerts** `P2` (after D2)
  - **What:** Mnemo warns when something was left open or switched on. This has never been tested.
  - **Done when:** correct alerts, missed ones, false alarms per hour and delay are measured.
  - **Built (17 Dec), plan amendment A4:** `evaluation/alerts.py`, 3 tests. On the 3 validation kitchen sessions no labelled stretch is open for 5 minutes, so 1 and 2 minutes are reported too (fixed before the test). After 1 minute the paper's memory finds 3 of 3 with 2.0 false alarms per hour; the app's rule (last line seen) finds 0 of 3 with 8.0, captions 0 of 3 with 7.3 (`evaluation/gate_results/alerts_val.md`). Optimistic: the memory was fitted on these diaries. **For the app (APP2):** use the memory for its alerts. **Left:** the test run (T2).
- [ ] **S4. Typical mistakes** `P2`
  - **What:** the review asks what kinds of mistakes Mnemo makes, beyond one good example.
  - **Tool built & validated (25 Dec):** `evaluation/mistakes.py`, `tests/test_mistakes.py`, `evaluation/gate_results/mistakes_val.md` (per EPIC verb/noun, intake kind, and missed examples; e.g. `tap` 70.7% `states` vs 1.3% `captions`; `courgette` 0.0%; `medicine` 0.0% `engram-chosen` / 4.5% `states`). Test run waits for E4.
  - **Done when:** the paper has tables per action and per object, and examples where Mnemo fails.

## H. Tasks for the team (start early, people need time)

- [ ] **H0. Small copies of the 20 home recordings** `P0` `with the team` (H1, part of H2, F5 and E4 need them)
  - **What:** run `colab/home_videos.ipynb` on Kaggle (no GPU, 1 to 4 hours, nothing to watch) and save its output as the private dataset `engram-adl`.
  - **Done when:** the dataset has P_01.MP4 to P_20.MP4 and the team can open it.
- [x] **H1. Write 200 questions** `P1` `with the team` (after H0, before E4) — Done 25 Dec
  - **What:** two teammates watch 10 home recordings each and write 10 questions per recording with the true answer and time, before seeing any result of the system. Each question is written in two wordings. The page `questions.html` of the team kit leads through it (`evaluation/human/`).
  - **Result (25 Dec):** `questions_sneha.json` (100 Qs, P_01–P_10) and `questions_avinash.json` (100 Qs, P_11–P_20) saved to `evaluation/sets/human_questions.json` and `evaluation/jobs/test-typed.json`. Per-recording duplicate check in `evaluation/human/kit.py` (approved by Likhith): `no problems found`. Authorship confirmed by Likhith (watched videos first, no Mnemo output, no AI drafting). Awaits A6 freeze.
  - **Done when:** 200 questions are saved and `python -m evaluation.human.kit questions` finds no problem.
- [x] **H2. Mark which medicine, drinking and eating moments can be seen at all** `P1` `with the team` (before E4) — Done 25 Dec
  - **What:** in 8 medicine clips we looked at, the tablet was almost never visible, and a few videos are not first-person. Two teammates mark each of the 365 test events, without seeing any result. We then report all events and the visible ones (evaluation plan, A0.5). The page is `moments.html` of the team kit.
  - **Result (25 Dec):** `moments_sathwik.json` and `moments_akshitha.json` (365/365 each), `kit check moments`: no problems found. Agreement: 300/365 (82.2%), Cohen's kappa 0.70. Merged (less visible counts): 267/365 visible (`clear`: 183, `hint`: 84, `no`: 30, `other`: 68). Saved to `evaluation/sets/human_moments.json` (to be frozen in A6).
  - **Done when:** every event is marked by two people and `python -m evaluation.human.kit moments` has saved the result with their agreement.
- [ ] **H3. Judge 300 diary lines as right or wrong** `P2` (after E4)
  - **What:** two teammates see a line with its 4 seconds of video, without knowing which system wrote it. They mark it as right, right but not annotated, almost right, or invented.
  - **Tool ready (25 Dec):** `evaluation/human/judge_rows.py`, `evaluation/human/rows.html`, `tests/test_judge_rows.py` (5 passed; validation dry-run OK). Run on test after E4.
  - **Done when:** both have judged 300 lines and their agreement is calculated.
- [ ] **H4. Write 150 time phrases with their exact times** `P2`
  - **What:** one teammate writes phrases such as "after lunch", and another notes the exact time range each one means.
  - **Done when:** 150 phrases with their ranges are saved.
- [ ] **H5. Judge the "where" and "what" answers** `P2` (after E4)
  - **What:** about 40 questions need a place, a thing or a number as the answer. Two teammates compare each system's answer with the true one by meaning, without knowing which system wrote it.
  - **Done when:** both have judged all of them and their agreement is calculated.

## V. Speed and devices

- [x] **V1. Make Qwen faster** (5 Dec)
  - Eight moments described at once and no "is it still open?" question: 0.78 GPU seconds per second of video instead of 1.14, so faster than real time. On the three sessions where both ran it finds 4.8% fewer actions than the old way (19 of 399, not a clear difference). The 2B model (0.34) and 4 pictures per moment (0.50) are faster but find far fewer. Table: `evaluation/gate_results/val.md`. 4-bit weights were not tried.
- [ ] **V2. Speed, memory and energy on the laptop** `P2`
  - **What:** the review says "wearable" is not shown. We measure the laptop, since buying a device is not an option.
  - **Blocked:** the laptop's power counters need a one-time administrator permission.
  - **Done when:** the small models and a small Qwen are in one table.
- [ ] **V3. The small model on a phone** `P3`
  - **What:** on a phone we already own. No recording and nothing to buy.
  - **Done when:** its speed and memory use are in the V2 table.

- [ ] **V4. Upright videos are too slow for live use** `P2` (after E4)
  - **What:** found on 13 December from the saved validation run. Upright (phone-style) video costs 1.16 GPU seconds per second of video, wide video 0.53. Watched live, a 93-minute upright recording ends 14 minutes behind; wide kitchen recordings stay about 37 seconds behind. The reason: pictures are made 448 wide whatever their height, so an upright one has 3.2 times as many pixels (`modules/vlm_logger.py`, `video_batch`). The second reason for delay: eight moments are described together and wait for the longest answer.
  - **Not before the final test:** the picture size is frozen (A1). The delay itself does not change any answer of the study.
  - **Done when:** with a limit on the whole picture instead of its width, upright video is faster than real time and the validation diary is not clearly worse.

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
2. **The guide:** is a small questionnaire with caregivers or doctors possible, with ethics approval? Without it we aim for Expert Systems with Applications and keep every claim non-clinical.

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

## Questions of the guide (meeting, answered in a PDF on 13 December)

| Question | State | Tasks |
|---|---|---|
| Delay: how much, where and why it fails | answered on validation; upright video open | V4, S2 |
| Target users; serious cases | answered; medicine and alerts open | I3, S3 |
| Robot | checked on paper only: the prompt and the small models would have to change | a small trial after E4, outside the paper |
| Demonstration at Avishkar | plan: recorded video, live questions; the event's rules are needed | APP1, APP2 |
| Systems that store video; work that supports ours | answered from the papers' summaries | W3 |
| More questions | 827 ready, 200 by the team | H1, H4 |
| SDGs | 3 (main), 9 and 10 | W2 |
| One environment | proposed: the home, with the kitchen and the place where people eat | guide's decision, W2 |

## Log

- **25 Dec 2026 (A6 freeze):** Likhith approved Amendment A6. Added A6 to `docs/evaluation_plan.md` and froze `evaluation/sets/human_questions.json` (`f1c442cb88140ed7`), `evaluation/sets/human_moments.json` (`ea5993185eb515d7`), and `evaluation/jobs/test-typed.json` (`ee68c1b01fdfbc6a`) in `evaluation/frozen.json`.

- **25 Dec 2026 (evening):** **F5 part 3 done** (58 min, 8 workers): `tools.check_features --stage test --sets charades_sessions` reports `27/27 hands good, 760/760 pictures good — every file is there and undamaged`. **H1 done:** Likhith approved per-recording duplicate check in `kit.py` and confirmed both writers watched the videos first with no AI drafting; saved `evaluation/sets/human_questions.json` and `evaluation/jobs/test-typed.json` (`no problems found`, 19/19 kit+typed tests pass). Drafted Amendment A6, waiting on Likhith's OK to freeze. Only remaining pre-test feature job: `test_features_home_0.zip` (Kaggle CPU run with `engram-adl`).

- **25 Dec 2026 (later):** Laptop plugged in (`AC*/online = 1`); launched **F5 part 3** (8 parallel Charades-Ego test hand-feature workers). Built & validated **SE4** (`evaluation/retrieval.py`, `retrieval_val.md`: homes `engram-chosen` R@20 54.2% kw → 94.0% hybrid; kitchen R@40 41.3% → 60.0%) and **S4** (`evaluation/mistakes.py`, `mistakes_val.md`).

- **25 Dec 2026:** team files arrived in `~/Downloads`, copied unchanged to `~/Documents/Engram/team_results/`. **H2 done:** `moments_sathwik.json` + `moments_akshitha.json` pass `kit check moments` (82.2% agreement, Cohen's kappa 0.70, 267/365 visible); saved `evaluation/sets/human_moments.json`. **H1 received & audited (not saved yet):** 200 questions pass structural/count/time/within-recording checks, 99/100 yes/when times overlap ADL labels, all 4 medicine Qs align with ADL labels; `kit check questions` reports 115 cross-recording duplicate wordings (66 Sneha, 49 Avinash). Waiting on duplicate-rule decision and written authorship notes before saving and A6 freeze. Built **H3/SE5** tool (`evaluation/human/judge_rows.py`, `rows.html`, 5 tests, validation dry-run OK) and **SE9** script (`evaluation/other_people.py`, 2 tests, `evaluation/gate_results/other_people_val.md`). F5 part 3 (Charades-Ego hands) blocked on laptop being on battery (`AC*/online` = 0).

- **24 Dec 2026:** handoff to the next AI agent: `AGENTS.md` and `docs/handoff/` (STATUS, RUNBOOK, KNOWLEDGE, PROMPTS, MY_CHECKLIST). New: `python -m evaluation.human.kit check questions|moments` checks the team's files without writing; `python -m tools.check_runs` tells whether a Kaggle run is complete; the freeze now also watches the people's files (empty until they arrive). No question or judgement file has arrived yet (H1, H2 missing). 444 tests pass, the system is as frozen.

- **13 Dec 2026 (night):** E3b done: the frozen code ran on Kaggle without an error. With its full number of pictures Qwen asked directly is right in 66% of the questions without medicine, Mnemo in 60% (not clearly different), and Mnemo answers about ten times faster. The full diary is clearly better than the cheap mode. Next: the features of the test videos (F5).
- **13 Dec 2026 (evening):** E3 done: the system is frozen (plan A0.19 and A1). Checking everything first found that Qwen asked directly had been given half its pictures on 9 December: the fair comparison is about 65% for Qwen asked directly against 60% for Mnemo, not 60% each. Mnemo reads the full diary; the moments chosen by our small models are no better than evenly spaced ones and become its cheap mode. Four faults that would have hit the final test are fixed. F3 done; the notebook for the test features (F5) and the final test's lists are ready. Next: the rehearsal on Kaggle (E3b).
- **13 Dec 2026:** A5 built: Mnemo reads times such as "after lunch", "last night" and "on Monday" (`query/time_phrases.py`, plan A0.18). The box stays open until the 150 phrases of H4 are there to measure it.
- **12 Dec 2026 (late):** Medicine answers fixed (plan A0.17): Mnemo no longer says a plain "no" about medicine, because A6's change had made it confidently wrong there (15% to 38% of medicine questions, now 2.5%). Counting questions now match every form of a verb ("close" / "closes"). The app's branch `shared-answers` is on GitHub, not merged.
- **12 Dec 2026 (night):** A2 done: the app and the paper answer with one module (`query/ask.py`, plan A0.16). Every validation question typed into it gives the paper's prompt and verdict (1,092 of 1,092). Three faults in reading typed questions were found and fixed on the way ("after" was corrected to "water", among others).
- **12 Dec 2026 (evening):** A6 done: Mnemo gives the same verdict to both wordings of a question in 93% of cases (was 82%). Its language model only reads the diary now; "can't tell" comes from the camera-off rule alone, which therefore moved from 20% to 30% unfilmed (plan A0.15). Validation: as often right as Qwen asked directly (60% each, without medicine), clearly better than captions; fewer confident mistakes than both, but not clearly fewer than Qwen asked directly.
- **12 Dec 2026 (later):** A9 done: Mnemo now says "can't tell" only when at least 20% of the asked period was not filmed (plan A0.14). On validation it loses 5 points of useful answers (allowed: 10) and makes fewer confident mistakes than without the rule and than captions, but not clearly fewer than Qwen asked directly. The detector's alarms are left out: they made two thirds of the answers "can't tell". Most mistakes come from filmed moments the diary did not write down, not from camera-off time.
- **12 Dec 2026:** with the guide: medicine is set aside (I3, plan A0.13); the paper leads with drinking, eating and the kitchen, and medicine is reported as an open problem. The team has the guide PDF and the kit for H0, H1 and H2 (due 18 Dec).
- **9 Dec 2026 (night):** I2 done: gate G1 passes. The rules were written down first (A0.12), then run: at 0.677 the detector finds 70% of medicine, drinking and eating events, and 42% of its alarms are right (21% by blind guessing), so its alarms can join the "can't tell" rule (A9). Medicine is found only because some alarm goes off near it; I3 (what the paper promises about medicine) is more pressing.
- **9 Dec 2026 (evening):** D4 step 5: the balanced validation questions are answered. Qwen asked directly is right a little more often than Mnemo (59% against 53%, not clearly different), Mnemo's "can't tell" rule halves its confident mistakes but costs too many useful answers (new task A9), and the two wordings of a question agree in 82% of cases (A6 asks for 90%).
- **9 Dec 2026:** D4 step 4 decided by the rule fixed before training: our own diary writer is not kept. It is better at drinking and eating (+29 above luck) and almost twice as fast, but it does not find clearly more kitchen actions (−7, range −47 to +30). The original Qwen stays; this is reported as a negative finding.
- **8 Dec 2026:** our own diary writer is trained (watched-only loss 1.91 → 0.31); its validation run is ready (D4 step 4), and so is the code that takes the A0.8 decision, written before any result.
- **7 Dec 2026:** the notebook that trains our own diary writer is ready and tried on the laptop (D4 step 3); I1 finished: the intake detector looks at pictures, three to four times chance, but medicine is still low (I3 next, with you and the guide). A8 finished: every yes/no question has a twin with the opposite answer (60 "no" intake questions on validation instead of 17).
- **6 Dec 2026:** the answering run is in: A1, A3 and E2 finished. Found: the questions are 81% "yes" (A8).
- **5 Dec 2026:** the Kaggle run `val` is in. D2, M3 and V1 finished. You decided to train our own diary writer (D4). The corrected website and the app's link fix are online.
- **4 Dec 2026 (evening):** M1 finished. New state memory and a trustworthy test for it (D2). The Kaggle run `val` is ready.
- **4 Dec 2026:** tracker created. Found while checking: D1, D2, F2, the cause behind I1, W1, A2, E6. D1, E1, E6, F1 and R1 finished. The team kit for H1 and H2 is ready.
- **3 Dec 2026:** prompt v3 chosen.
- **27 Nov 2026:** evaluation plan fixed.
