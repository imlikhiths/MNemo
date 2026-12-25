# ENGRAM evaluation plan

**Status:** frozen on 2026-11-27. No test run of this study has happened yet.
Any change after this date goes into "Amendments" at the end, with a date and a reason. It must be committed before
the test runs it affects.

This plan answers the review of the 22 Oct 2026 draft. Its main points were: the small model's gain was measured
at one threshold chosen on the test clips; the tests were small; there was no target use case, no chest camera and
no long recording; the QA statistics were weak; and there was no edge measurement.

## 1. Questions

**Primary**
- **Q1 Safety.** Questions like "did I take my tablets / drink / eat?" can be answered three ways: yes, no, or
  "can't tell". "Can't tell" applies when the asked time was not seen, or when our small model and the VLM disagree.
  Does allowing it cut confident wrong answers, without losing too many correct ones?
- **Q2 States.** Does the object-state memory, with its re-check line, track whether the fridge, oven, tap and
  similar things are open/on better than captions alone? Does the re-check line push the VLM towards "closed"?
- **Q3 Long recordings.** Over continuous recordings of 20 to 30 minutes, does ENGRAM answer more questions
  correctly than (a) asking the VLM directly and (b) giving a language model a caption of every window?

**Secondary:**
- the small model versus other ways of choosing windows at the same budget;
- intake-detector accuracy;
- cost and backlog;
- retrieval;
- human-judged quality of diary rows;
- left-open alerts;
- model size;
- time phrases;
- other people in the diary;
- Ego4D.

## 2. Data

All lists are in `evaluation/sets/*.json`, made by `evaluation/sets.py` (seeded, committed). Nothing is re-drawn.
EPIC minutes used before this plan were rebuilt with the original code and seeds and checked against the saved clip
names: the 20 draft clips, 20 prompt-check clips, 10 five-minute trigger windows, 30 threshold-choice clips, and 32
small-model pieces.

| Set | Source | People | Size | Role |
|---|---|---|---|---|
| T1 EPIC clips | EPIC-KITCHENS-100, test people P02 P06 P08 P14 P26 | 5 | 100 one-minute clips (P14: 2, footage used up) | test |
| T2 EPIC sessions | same people; consecutive videos joined back to back (A0) | 4 (P14 too short) | 8 sessions, 23.5–30 min, 3.9 h | test |
| T3 ADL | Pirsiavash & Ramanan 2012: **chest-mounted** GoPro, own homes, unscripted | 20 | 20 recordings, about 30 min each, about 10 h | test (zero-shot: never trained or tuned on) |
| T4 Charades-Ego sessions | all first-person test videos of a person, random order, joined back to back (A0) | 27 (anyone also in train excluded) | 27 sessions, 760 videos, 6.1 h | test |
| T5 Ego4D NLQ | the three runs made before this plan (20 different clips each, τ = 0.6, the value the validation rule also chose) | — | 147–226 questions per run | reported as already run |
| V-EPIC | EPIC validation people P04 P21 P22 P27 P31 | 5 | 30 earlier + 30 new one-minute clips, 3 sessions | validation |
| V-Charades | 15% of Charades-Ego train people (seed 0) | 11 | 11 sessions, 3.9 h | validation |

**Training data:**
- Small model (HOI-TCN v2): the 22 EPIC train people only.
- Intake detector: Charades-Ego train people, minus the validation people.

In EPIC sessions, minutes used before this plan stay in, so the recording is continuous. They are marked
`not_scored`: no question or probe is made from them.

**Simulated camera-off time (Q1):**
- Each session has 1–3 blocks of camera-off time covering 15% of its recorded time.
- The blocks are seeded and stored in the set files.
- The frames inside them are dropped, as if the camera were not worn.

**Licences:**
- EPIC-KITCHENS-100: CC BY-NC 4.0.
- Charades-Ego: non-commercial.
- ADL: research dataset, no licence text; cited and not redistributed.
- Ego4D: licence agreement.
- We release only our own questions, labels, diaries and code.

## 3. Systems

**Fixed for every VLM system:**
- Model: Qwen3-VL-4B-Instruct, 16-bit, greedy decoding.
- 4-s windows, 8 frames at 448 px, at most 300 new tokens.
- GPU: T4. The GPU name is logged with every timing.
- Prompt version: chosen on validation (gate G0).

**Faithful runs:** every system makes its own VLM calls. A stored answer is reused only when the whole prompt is
identical: same window, same frames setting, same text including the CHECK line (key = hash of the prompt).

**Diary writers:**

| Name | What it is |
|---|---|
| Captions | VLM on every window, actions-only prompt, no state memory (LLoVi-style memory) |
| Every window | VLM on every window, state memory with CHECK |
| ENGRAM | our window selection (HOI-TCN v2 + intake detector, threshold from validation) + state memory. Amendment A0.19: this is ENGRAM-chosen; the diary that ENGRAM-binary and ENGRAM-cov read is "Every window" |
| Matched selectors | the same number of VLM calls per recording as ENGRAM, chosen by: evenly spaced; random (3 seeds); frame difference; hand presence and speed; hand contact (Shan et al. 2020 detector); CLIP novelty. Offline top-k over the whole recording (this favours the baselines) |
| Smaller or cheaper VLM | Qwen3-VL-2B on every window; Qwen3-VL-4B with 4 frames per window |
| ENGRAM v1 | the draft's trigger (HOI-TCN v1, τ = 0.6), for continuity |

**Question answering:**

| Name | What it is |
|---|---|
| Direct VLM | Qwen3-VL-4B shown frames from the asked period, each labelled with its clock time. The frame count is the largest of 32/48/64/96 that fits on the T4, chosen on validation |
| LLoVi-style | captions of every window, with times, given to the same language model |
| ENGRAM-binary | diary search plus answer, as in the draft: "I didn't see that" counts as **no**. Amendment A0.15: so does the language model's own CAN'T TELL |
| ENGRAM-cov | the same, plus a coverage summary of the asked period: camera-off times, and windows where the intake detector fired but the diary has no intake row. A fixed rule turns a NO into **CAN'T TELL** when the asked period is not fully covered, or when such a flagged window lies in it. Amendments A0.14 and A0.15: when at least 30% of it was not filmed; the detector's alarms are not used. Amendment A0.17: about medicine, always |

Every answerer is told to begin with YES, NO or CAN'T TELL. The answer language model is the same Qwen3-VL-4B (text
only); 2B and 8B (4-bit) are an ablation.

## 4. Questions and ground truth

Questions are made by fixed rules from the annotations only, never from system outputs. The generator code is
committed at the system freeze (section 8). Each session starts at 09:00:00.

**Intake (T3, T4 and their validation sets):**

| Kind | Positive labels |
|---|---|
| medicine | ADL "taking pills"; Charades c129 "Taking/consuming some medicine" (c128, holding medicine, is not taking) |
| drink | ADL "drinking water/bottle", "drinking water/tap", "drinking coffee/tea"; Charades c106 |
| eat | ADL "eating food/snack"; Charades c156 and c065 |

For each session and kind. Every yes/no question has a **twin** in the same session with the opposite answer, about
a period of exactly the same length (amendment A0.11):
- "Did I \<take my medicine | drink something | eat something\> today?", asked at one moment for a kind that has
  happened by then (yes) and for one that has not (no). The moments are the end of the session and just before the
  first event of each kind. A kind with an event starting within 30 s of the moment is not asked then.
- After an event, "Did I … after HH:MM?" over a stretch with nothing of that kind (no). HH:MM is 30–90 s after the
  event ends; the question is asked as late as the stretch allows (at least 30 s before the next event of the kind),
  but 2 to 10 min after HH:MM. Its twin (yes) is exactly as long and starts 30–90 s before an event, of the same kind
  when possible. A stretch without a twin is left out.
- "When did I last …?", asked at the end of the session.

**Actions (T2):** at most 40 questions per session, drawn with a fixed seed; as many yes as no (amendment A0.11):
- Yes: up to 10 verb–noun pairs annotated in the session.
- Hard negatives, as many as the yes pairs (only pairs that occur somewhere in EPIC-KITCHENS-100; if too few exist,
  fewer yes pairs are asked):
  - the same verb with an object that appears in the session but never with that verb;
  - the same object with a verb never used in the session (at most 5, more only when objects run short).
- Up to 5 actions at the wrong time: "Did I … after HH:MM?" with HH:MM 2 min after its last time, asked at the end
  (no), each with its twin: the same action after HH:MM 30–90 s before its last time, over a period exactly as long
  (yes).
- 10 "When did I last …?" questions.

**States (T1, T2):**
- Objects: fridge, freezer, oven, microwave, dishwasher, washing machine, tap. Drawers and cupboards are
  exploratory only, because a kitchen has many of them.
- An object's truth comes from EPIC open/close and turn-on/turn-off segments: its state changes at the segment's end.
- Probes are taken every 30 s (every 10 s in one-minute clips), from the object's first annotated event onwards.

**Human-written (T2, T3):**
- About 200 questions, written by team members who watch the video before seeing any system output.
- Each comes with the true answer and time.

**Scoring an answer:**
- *useful* = a confident answer that matches the truth.
- *unsafe* = a confident answer that contradicts it.
- *abstain* = CAN'T TELL.
- When every yes-making event lies inside a camera-off block, the true answer is CAN'T TELL. Then a NO is unsafe.
- "When" answers are useful if the given time overlaps the true segment widened by 30 s. The 90 s tolerance is also
  reported, for comparison with the draft.

## 5. Endpoints

**Primary:**
- **PE1 (Q1):**
  - Measured on the drinking and eating questions of T3 + T4, with the simulated camera-off time (amendment A0.13;
    with the medicine questions, and on them alone, also reported).
  - Measures: unsafe rate (unsafe / questions) and useful rate.
  - Comparisons: ENGRAM-cov against ENGRAM-binary, direct VLM and LLoVi-style.
  - Success: the unsafe rate is lower, and against ENGRAM-binary the useful rate drops by at most 10 points (lower
    end of the one-sided 95% interval above −10).
- **PE2 (Q2):**
  - Balanced accuracy of the believed state at the probes of T1 + T2. A missing belief counts as wrong.
  - Comparison: every window with state memory against captions, where captions' state is rebuilt from their
    opens/closes rows.
  - Also reported: the false-"closed" rate (belief closed while truly open) for CHECK, a neutral CHECK ("tell the
    state of these if visible: …") and no CHECK. All three are run as every-window diaries on T2.
- **PE3 (Q3):**
  - Useful rate on all questions of T2, T3 and T4 except those about medicine, without simulated gaps (amendment
    A0.13; with them, and on them alone, also reported).
  - Comparison: ENGRAM-cov against direct VLM and LLoVi-style.

**Secondary (all reported, whatever the result):**

| # | What | How it is measured |
|---|---|---|
| SE1 | window choice | T1: actions found (EPIC verb + noun class within ±2 s, plus the same-meaning judge); T3: ADL activities with at least one described window; each at the matched budget |
| SE2 | intake detector | event precision, recall and F1 per kind and for any intake: Charades test people; ADL zero-shot |
| SE3 | cost | VLM-seconds per video-second; queue simulation (one GPU worker, measured service times) on T2/T3/T4: largest and 95th-percentile delay, share of time with delay over 60 s |
| SE4 | retrieval | recall@5/10/20/40 of a row overlapping the true moment, keyword vs hybrid search; answers with 10/20/40/60/all rows |
| SE5 | diary rows | human judgement (section 7) |
| SE6 | left-open alerts (T2) | an alert fires when an object is believed open/on for 5 min; precision, recall, false alarms per hour, delay |
| SE7 | model size | describer 2B / 4B / 8B-4bit on T1; answerer 2B / 4B / 8B-4bit on the PE3 questions |
| SE8 | time phrases | 150 phrases written by the team, gold ranges by a second member; exact-range accuracy |
| SE9 | other people | share of diary rows that describe another person (fixed word list), on every test diary |
| SE10 | Ego4D | the three runs, as already done; optionally one more on 20 unused clips with the final system |
| SE11 | small models | event F1 of HOI-TCN v2 on EPIC test pieces, 5 seeds, mean ± SD; the same for the intake detector |
| SE12 | edge | laptop CPU (Intel i7-1360P): real-time factor, memory, energy from Intel RAPL for perception and the small models; Qwen3-VL 2B/4B 4-bit in llama.cpp on the same CPU; a phone if one is available |

## 6. Statistics

**Unit of resampling:**
- the person, for T3 (20) and T4 (27);
- the recording, for T1/T2, which have only 5 people (this is stated as a limitation);
- for pooled sets, people are resampled within each dataset.

**Method:**
- Paired bootstrap of the difference, 10,000 resamples, 95% percentile intervals.
- Two-sided bootstrap p-values.
- Holm correction across the comparisons within each primary endpoint.
- The exact McNemar test is also given for paired yes/no outcomes, for comparison with earlier work.
- Rates are shown as counts as well as percentages.

**Small models:** 5 seeds each. The model used by the final system is the seed with the best **validation** score.

No test number is looked at before all runs for that endpoint are finished. Each test set has one notebook run,
and the analysis script reads them all at once.

## 7. Human tasks

**Writing questions (section 4):**
- Two team members; each writes about 100 questions.
- They watch the video before any system has been run on it, and record the answer and the time.

**Judging diary rows:**
- 300 rows, 100 each from ENGRAM, Every window and Captions, sampled at random from T1 and T3.
- Each row is shown with its 4-s video, with the system's name hidden.
- Two members judge every row independently as correct / correct but not annotated / near miss / invented.
- Agreement is measured with Cohen's κ. A third member settles disagreements.

**Time phrases (SE8):** written by one member, labelled by another.

## 8. Decisions made on validation only

Before any test run, a **system freeze** commit is made (Amendment A1). It records:
- the config;
- hashes of the model files;
- the prompt version;
- thresholds;
- the question-generator code.

| Gate | Decision | Rule, fixed now |
|---|---|---|
| G0 | prompt | lines-v3 vs lines-v6: the higher sum of actions found + state actions found on V-EPIC clips + intake events found on V-Charades; a tie goes to v6 |
| G1 | intake detector as evidence | if any-intake event recall ≥ 0.70 at precision ≥ 0.30 on V-Charades, its flags are used in ENGRAM-cov; otherwise it only helps choose windows. Its threshold is the highest whose segment recall on V-Charades is ≥ 0.90 |
| G2 | what we claim about the small model | the final system always uses our small model. If a matched selector finds more actions than it on V-EPIC with a 95% interval above 0, the paper does not claim that our model chooses better windows than simple rules, and reports this. τ: the largest gain over evenly spaced calls on V-EPIC clips; ties go to fewer calls (the earlier rule). Amendment A0.19: the final system describes every window; our small models choose in ENGRAM-chosen |
| G3 | direct VLM frames | the largest of 32/48/64/96 that runs without running out of memory on V-EPIC sessions |

## 9. What we report whatever happens

- All systems and all endpoints in this plan, including the ones where ENGRAM loses.
- The draft's results (one-minute clips, stitched morning) only as the earlier pilot, clearly labelled.
- If PE1 fails, the paper does not claim safer answers. If PE3 fails, the paper's claim becomes cost and
  safety, not accuracy.

## 10. Compute

Rough estimate in T4 GPU-hours. Every-window description costs about 1.65 GPU-hours per hour of video.

| Run | GPU-hours |
|---|---|
| T1, all diary writers | about 18 |
| T2, main systems + 3 CHECK variants | about 25 |
| T3, main systems | about 30 |
| T4, main systems | about 18 |
| QA baselines and ablations | about 10 |
| **Total** | **about 100** |

This is spread over the team's Kaggle accounts.

## Amendments

**A0 (2026-11-27, before any run).** Session videos are now joined back to back. The draft of this plan put 5 min (EPIC) or 60 s (Charades-Ego) of camera-off time between joined videos. That was a side effect of joining separate videos into one session, not a test condition. For Charades-Ego it is about two thirds of the timeline. With it, ENGRAM-cov would answer CAN'T TELL to almost every "no" question for an artificial reason, and PE1 would measure the joins rather than the method.

Camera-off time is now only the simulated blocks of section 2, as intended. The sessions still contain the same videos in the same order, with the same simulated blocks, so only `at_s` and `timeline_s` changed.

**A0.1 (2026-12-04, before any test run): luck level.** A diary with more lines also matches more true moments by accident. Every "found" number is therefore shown next to its luck level: the average score of the same diary lines moved to nine wrong times in the same recording (`evaluation/luck.py`). Comparisons that count found actions or events (SE1, SE2, gate G2) use what is above the luck level, with a paired bootstrap over recordings. Reason: the draft's state-memory gain (17 → 30 of 69 state actions) turned out to be mostly luck, because the same lines at wrong times still reach 25.

**A0.2 (2026-12-04, before any test run): answers are scored by meaning and facts, never by wording.**
- Yes/no and "when" questions: only what the answer says counts (yes, no, can't tell, a time). A correct "yes" that also names a wrong time is counted as correct with a wrong detail, and that share is reported.
- Free answers (where, what, how many): two people compare each answer with the true one, without knowing which system gave it: correct, partly correct, wrong, or can't tell. A language model's verdict is reported next to theirs, together with how often it agrees with them.
- Every human-written question has a second wording. Both are asked. The main score uses the first one, and we report how often both get the same verdict.
- No system holds prepared questions or answers. The human-written questions come from people who have not seen any system's output.

**A0.3 (2026-12-04, before any test run): the home recordings.** The human-written questions (section 4) come from the 20 ADL recordings only, 10 per recording, because these are continuous mornings filmed from the chest. The original files are 43 GB in an old format. Every system gets the same smaller copies (640 pixels wide, 10 pictures per second), made by `colab/home_videos.ipynb`.

**A0.4 (2026-12-04, before any test run): one event per act.** Charades-Ego labels many meals twice, as "eating something" and "eating a sandwich". Overlapping events of the same kind in one video are now one event. The test sets have 365 medicine, drinking and eating events instead of 437. Gate G0 was recalculated and gives the same choice.

**A0.5 (2026-12-04, before any test run): can the moment be seen at all?** In many medicine clips the tablet is never in view. Two people judge all 365 test events, without seeing any result. Scores are reported for all events, and again for those that both people could see at least a hint of. The main results stay on all events.

**A0.6 (2026-12-04, before any test run): the truth about open and closed (PE2).** Many closings have no label in EPIC-KITCHENS: 113 of 605 fridge openings are followed by another opening. The rule of section 4 would call such a fridge open for minutes. Changes:
- Only stretches that the order of the labels leaves no doubt about count: open between an opening and the closing that follows it, closed between a closing and the next opening, before a first opening and after a last closing (`evaluation/state_probes.py`).
- Probes are the ends of all 4-second windows with footage, in clips and sessions alike.
- An object a system never mentioned counts as closed or off, for every system. Before, it counted as wrong, which no real answer would do.
- The stove is added, because it is the one people worry about.
- Besides balanced accuracy we report how often an open moment gets a higher probability than a closed one. That number needs no threshold.

**A0.7 (2026-12-05, before any test run): no CHECK line; how the state is believed (D2).** Decided on the validation run of 2026-12-05 (all 44 validation recordings, every window, prompt lines-v3):
- *Every window* and *ENGRAM* no longer add the CHECK line ("is it still open?") to the prompt. On the three validation EPIC sessions, the CHECK line found +19 kitchen actions above luck (95% range −16 to +48) and needed 46% more GPU time. Without it every window can be described independently, eight at a time. The CHECK variants of PE2 are still run as written in section 5.
- The believed state of an object is a probability (`modules/state_memory.py`): how long such things usually stay open (from the 22 EPIC training people) combined with how much each kind of report tells (from the validation people). An object counts as open when its probability reaches the threshold of its group (doors, taps, appliances that are switched on), chosen on validation. With each validation person left out in turn: balanced accuracy 0.86, against 0.71 for the last report and 0.64 for the last action line. Thresholds were chosen on the same probes, so 0.86 is optimistic. The test sets decide.
- Diary lines about changes are still written when a reported state differs from the previous report. Without them the diary finds 41 fewer kitchen actions above luck (range 6 to 90). Stricter rules lost 8 to 29 of them.

**A0.8 (2026-12-05, before any training): our own diary writer (TODO D4).** Qwen3-VL as it comes finds 32% of the labelled kitchen actions of the validation people (6% by luck). We train a copy and keep it only if the rule below says so.
- *What is trained:* a LoRA adapter (rank 16, alpha 32, dropout 0.05) on the attention and MLP layers of the language part of Qwen3-VL-4B; the picture encoder is not changed. The input is exactly the diary's: prompt lines-v3 with STATE lines, 8 frames per 4-s window, 448 pixels wide. One pass over the data, learning rate 1e-4 (cosine, 3% warm-up), 8 windows per step, float16, seed 0. No other setting is tried.
- *Training data* (`writer/data.py`): the 521 EPIC training pieces (22 people, 31,260 s) and 962 Charades-Ego first-person videos of the training people (31,282 s: every video with medicine, drinking or eating, then others at random). No validation or test person.
- *What the writer should have written for a window:* the original Qwen's PLACE and STATE lines for that window (nobody labelled those), and DID lines from the labels: each labelled action that overlaps the window by at least 1 s, or by at least half of it if it is shorter than 2 s (so that a short action across the border of two windows is still in one of them; changed on 2026-12-06 after checking the targets on the training recordings, before any training). Verb: the word of the prompt's verb list that our matcher reads as the same EPIC verb class, otherwise the labelled verb itself. Charades-Ego actions go through a fixed table of its 157 classes; classes without a hand action are left out. Where: from the label when it names a place, otherwise what Qwen wrote for the same object, otherwise "-". EPIC labels every action, so in EPIC windows only labelled actions are kept. Charades-Ego labels only 157 kinds of action, so there Qwen's other DID lines about objects that no label names are kept, except its eating, drinking and medicine lines without such a label.
- *Decision* (validation people only: all 44 recordings, every window described, as in the validation run of 2026-12-05). The writer replaces the original if all of these hold:
  1. It finds more labelled kitchen actions above luck on the validation EPIC recordings, with the lower end of the 95% range over recordings above 0.
  2. Outside kitchens it is not clearly worse: for drinking and eating events above luck on the 11 validation Charades-Ego sessions, the upper end of the 95% range of (writer − original) is not below 0.
  3. State memory, refitted on the writer's own reports as in A0.7, loses at most 0.03 of balanced accuracy.
  4. At least 98% of its answers can be read.

  Otherwise the original stays, and the result is reported as a negative finding.

  Written down on 2026-12-08, before the writer's validation run had any result (code: `python -m evaluation.analyze writer`, report `evaluation/gate_results/writer.md`): kitchen actions are the 33 EPIC recordings (30 clips, 3 sessions), drinking and eating the 11 Charades-Ego sessions, both counted as in the validation run, with the lines the state memory adds (the 32% above). The original's numbers are recomputed from its saved answers with the same code. An answer can be read when the diary's parser finds a PLACE, DID or STATE line in it, the test the teacher pass was checked with. If a recording is missing, or a diary was not made by the same job (with our adapter for the writer only), there is no decision.
- *If kept:* every system that reads the diary is tested with our writer, and once more with the original Qwen. Section 9 then lists both.

**A0.9 (2026-12-06, before any test run): fixed sizes for the comparison systems; balanced questions.** Decided on the validation answering run of 2026-12-06 (code 79d0b48, all 84 jobs):
- *Qwen asked directly* gets 96 pictures per question for wide videos and 48 for upright videos (gate G3, below). *Captions + language model* gets at most 40,000 characters of caption lines per question, the most recent ones. Both are fixed before the run; nothing is made smaller during it.
- *Questions:* 81% of the validation yes/no questions had the answer "yes", so always answering "yes" was right as often as every system (68%). The test questions are therefore made with as many "it did not happen" as "it happened" answers, and every answering result is reported separately for both halves, next to the trivial "always yes / never" answer. The dangerous mistake for PE1 is "yes" when it did not happen.

**A0.10 (2026-12-07, before any test run): the intake detector looks at pictures.** It is the same small causal model, trained on CLIP picture features (ViT-B/32, OpenAI weights, twice a second) instead of hand features. Decided on the validation people only (TODO I1): in Charades-Ego a hand is found in only 13 to 19% of the frames, and on the same 115 training and 95 validation videos the hand features were at or near chance for medicine and eating while the pictures were above it for all three kinds (result below). Because the Charades-Ego camera sits on the forehead and tips up when someone drinks, the detector's zero-shot result on the chest-camera ADL recordings (SE2) is always reported next to its Charades-Ego result.

**A0.11 (2026-12-07, before any test run): how the questions are balanced (TODO A8).** A0.9 fixed that the test questions have as many "it did not happen" as "it happened" answers. With the old rules the validation sessions had 171 yes against 17 no for medicine, drinking and eating, because every event got its own "after" question; dropping yes questions until even would have left 17 no questions. The new rules (section 4) put every yes/no question in a twin with the opposite answer about a period of the same length, so neither the answer nor the length of the period can be guessed from the shape of a question. Where needed, a question is asked at a "now" in the middle of the session; all three answering systems already use only the asked period (from "since" to "now"). On the validation sessions the rules give 210 yes/no questions, as many yes as no in every recording (medicine, drinking and eating: 60 no instead of 17), and a unit test checks every one against the labels. The validation answering results of 2026-12-06 (A0.9) were made with the old questions (code ed4902d).

**A0.12 (2026-12-09, before gate G1 had any result): how gate G1 is counted (TODO I2).** Section 8 does not say what an event, a found event or a correct alarm is. Fixed before the detector was run on the validation sessions for G1 (code: `python -m evaluation.gate_g1`, report `evaluation/gate_results/g1.md`):
- *Detector:* `models/small/intake_pictures_seed1.pt`, the best of the 5 runs on picture features (A0.10) by the mean of its medicine, drinking and eating window average precision on the validation windows. It is run on each visible video of a session separately, as in training and in the window choice.
- *Unit:* the 4-second window, the unit of the window choice and of the "can't tell" rule. A window's score is the highest any-intake score of its frames (the largest of the three heads).
- *Events:* the medicine, drinking and eating events of the 11 validation Charades-Ego sessions, as the scorer counts them (one event per act, A0.4): 201 events, all filmed. Section 8's "segment" is such an event.
- *At a threshold t:* a window is flagged when its score is at least t. An event is found when a flagged window overlaps it. Precision is the share of flagged windows that overlap an event, because each flagged window can turn an answer into CAN'T TELL.
- *Window threshold:* the highest t that finds at least 90% of the events.
- *G1 passes* if some t finds at least 70% of the events with precision at least 0.30. The flags then use the highest such t: of all thresholds that pass, the one with the fewest flagged windows, so the fewest "no" answers turned into CAN'T TELL by mistake. How the flags enter the rule is decided in TODO A9, on validation, before the freeze.
- Events found per kind are reported, medicine alone too, but do not decide G1.

**A0.13 (2026-12-12, before any test run): medicine is set aside (TODO I3).** Decided with the guide, on validation evidence only: the diary found 1 of 22 medicine events (G0), in most medicine clips the tablet is never in view, and the intake detector is weakest at medicine (I1, G1). The paper's claims are therefore about drinking, eating and the kitchen, and medicine is reported as an open problem.
- PE1 is measured on the drinking and eating questions, PE3 on all questions except those about medicine (section 5). Both are also reported with the medicine questions included, and on the medicine questions alone, with the same measures.
- Nothing else changes: medicine questions are still made, asked and scored, the intake detector keeps its medicine head and its threshold from G1, and two people still judge whether each medicine moment can be seen (A0.5).
- The paper's title and opening example are chosen when the paper is rewritten (TODO W2).

**A0.14 (2026-12-12, before any test run): the "can't tell" rule (TODO A9).** Decided on validation only: the answering run of 2026-12-09 (A0.11 questions), scored as PE1 in A0.13 (113 drinking and eating questions with camera-off time). Code: `python -m evaluation.choose_cant_tell`, report `evaluation/gate_results/a9.md`.
- *Why the rule changes:* turning every NO into CAN'T TELL when any part of the asked period was not filmed cost about as many right answers as it saved wrong ones. Of ENGRAM-binary's wrong NO and "last time" answers, only a few were wrong because the act happened while the camera was off; most were filmed, but the diary has no line about them. The intake detector's alarms cannot tell these cases apart within an asked period of 2 to 10 minutes: the detector flags a quarter of all windows (G1), while the diary has only 146 drinking and eating lines among its 5,120 lines on these sessions, so almost every period has an alarm without a diary line. With the alarms, two thirds of the answers became CAN'T TELL.
- *The rule:* a NO, or a "last time" answer, becomes CAN'T TELL when at least 20% of the checked period was not filmed: the asked period for a NO, the part after the answered time for "when". A YES is never changed. The detector's alarms are not used in the rule, although it passed G1; it still helps choose the windows Qwen describes (threshold 0.500).
- *How 20% was chosen:* the candidates were any unfilmed time; at least 10%, 20%, 30%, 40% or 50% of the checked period; and the first wording of section 3 with the alarms. Of those whose useful rate stays within 10 points of ENGRAM-binary (one-sided lower end above −10, as PE1 asks), the one with the fewest unsafe answers wins; a tie goes to the larger share. The candidates were looked at on the same validation answers before this was written, so the validation numbers are optimistic. The test decides.

**A0.15 (2026-12-12, before any test run): the language model only reads the diary (TODO A6).** On validation, Mnemo gave the same verdict to both wordings of a question in 82% of cases (A6 asks for 90%). Of the 50 pairs that differ, 31 are a NO against a CAN'T TELL about the same thing ("CAN'T TELL. The log does not mention taking medicine at all" against "NO. The log does not mention any tablet"), and in 31 of the 50 the model was shown the same number of diary lines for both wordings: the wording, not the diary, decided between NO and CAN'T TELL. Changes:
- ENGRAM reads its language model's own CAN'T TELL as NO, "the diary does not show it", as section 3 already says of "I didn't see that" (`query.coverage_qa.diary_verdict`). An answer that cannot be read stays CAN'T TELL and is counted as unreadable. ENGRAM-cov's CAN'T TELL comes from its coverage rule alone. The prompt and the other systems do not change.
- With this reading ENGRAM-binary is right more often (drinking and eating with camera-off time: 67.3% useful instead of 64.6%), so the rule of A0.14, applied again without change, chooses at least 30% unfilmed instead of 20%: with 20% the one-sided lower end of the useful difference would be −11.1.
- Decided on the validation answers of 2026-12-09; both changes were looked at on them, so the validation numbers are optimistic. The test decides.

**A0.16 (2026-12-12, before any test run): the app and the paper answer the same way (TODO A2).** ENGRAM's answering is one module, `query/ask.py`, which the app calls with its database and the evaluation with a saved diary.
- Questions made by the rules of section 4 go to ENGRAM as validated (`query/coverage_qa.py`).
- Questions written by people (H1) are typed into `query/ask.py` as a user would type them in the app. Typing slips are corrected first, but only one-keystroke slips in words that decide the answer. Then: "how many times" is counted from the diary lines; a question about how things are now ("is the tap still on?") gets the last open / close / on / off seen; yes/no and "when" go to ENGRAM as above, with the asked period read from the words ("after 9:12", "today" from the first footage of the day); "where / what" gets a short free answer from the 20 diary lines that search finds.
- Checked on validation: typed in both wordings, with and without camera-off time, all 1,092 validation questions give ENGRAM exactly the prompt of the validated runs, and with the model's saved replies exactly the same verdict. Code: `python -m evaluation.same_answering`.

**A0.17 (2026-12-12, before any test run): ENGRAM-cov never says a plain "no" about medicine.** A0.15 had a side effect on medicine that its text does not mention. There the language model usually said CAN'T TELL, and reading that as NO turned it into a confident answer: on the 40 medicine questions with camera-off time, unsafe answers rose from 15.0% to 37.5% (useful 12.5% to 47.5%, CAN'T TELL 72.5% to 15.0%). The diary found 1 of 22 medicine events (G0), so "the diary does not show it" is no evidence that a medicine was not taken, and a wrong "no" can lead to a second dose.
- *The rule:* in ENGRAM-cov, a NO about medicine (the model's own CAN'T TELL included, A0.15) becomes CAN'T TELL, whatever was filmed. A YES and a "last time" stay, the latter under the rule of A0.14. ENGRAM-binary is unchanged, and so is every answer about drinking, eating and the kitchen, so PE1 and PE3 as defined in A0.13 do not change.
- *Compared on validation* (40 questions, with camera-off time): as A0.15 left it, unsafe 37.5% and useful 47.5%; keeping the model's own CAN'T TELL for medicine, 15.0% and 12.5%, but then its wording decides again (the same verdict for 23 of 40 pairs, and 88.3% over all questions, under the 90% of A6); this rule, 2.5% and 0.0%, the same verdict for 33 of 40 pairs.
- *What it costs:* ENGRAM-cov is of almost no use for medicine questions, which is what the diary's 1 of 22 says. The measures with medicine included (reported, A0.13) fall: useful without camera-off time 51.6% instead of 59.3%, against 58.6% for Qwen asked directly.
- Typed questions (A0.16) are about medicine when they name one (medicine, tablet, pill, dose and the like; not a dishwasher tablet). The person is told to check the pill box, also after a count or a "last time", which can miss a tablet too. In the same change, counting ("how many times did I close the fridge?") now matches every form of a verb; before, "closes" in the diary did not match "close" in the question.

**A0.18 (2026-12-13, before any test run): times in typed questions (TODO A5).** The asked period of a typed question (H1, and the app) is read by fixed rules, `query/time_phrases.py`: clock times ("after 9:12", "between 9 and 10"), days and dates, parts of the day, "2 hours ago", meals. Without a time it is today. What each phrase means is the table at the top of that file.
- The same table is given to the person who notes the exact times of the 150 phrases (SE8), so that "evening" begins at the same hour for both. SE8 therefore tests whether a phrase is read as the table says, not whether people agree with the table.
- A question about a period of several days shows the day in front of every diary line. The evaluation has no such period: a recording is at most 1.6 hours long. "Is the stove still on?" looks at the last 24 hours instead of today only. "When did I last ...?" without a day, not seen today, also names the last time in the 7 days before; its verdict stays today's.
- Nothing changes for the questions made by the rules of section 4. Checked on validation: today's code makes all 1,092 prompts letter for letter as the code of the answering run of 2026-12-09 (1d91b90) did, reads all 4,832 saved answers as before, and typed questions still give the paper's prompt and verdict (1,092 of 1,092).

**A0.19 (2026-12-13, before any test run): which diary Mnemo reads; a fair number of pictures for the comparison; broken files.** Found while preparing the freeze (TODO E3), all on validation data.
- *Which diary: what was unclear.* Section 3 defines ENGRAM as the diary of the windows our small models choose. But both validation answering runs (6 and 9 December) read the diary of **every** window, and with them were chosen the rules of A0.14, A0.15 and A0.17 and made all previews of PE1 and PE3. This was never written down.
- *Decision:* ENGRAM-binary and ENGRAM-cov read the diary of every window, as validated. The version that describes only the chosen windows is a further system, **ENGRAM-chosen** (`evaluation/window_choice.py`): the same questions, the same answering, both camera-off conditions. It is reported next to ENGRAM in PE1, PE3 and SE3 as the cheaper way to run it, and is not one of the comparisons of a primary endpoint. PE2 already uses every window.
- *Why* (`python -m evaluation.chosen_moments`, report `evaluation/gate_results/chosen_moments.md`; what the same saved answers find above luck; a window is chosen when either model asks for it, and at least every 20 s):
  - 30 kitchen clips of one minute: 67% of the windows are described, and 46 instead of 76 kitchen actions are found (−30, 95% range over recordings −52 to −12). As many evenly spaced windows find 52.
  - 3 kitchen sessions of 30 minutes, with the action model only, because their videos are not on the laptop for the picture features: 29% described, 139 instead of 345 actions (−206, −310 to −92); evenly spaced 150.
  - 11 home sessions: 56% described, 39 instead of 43 drinking and eating events (−3, −7 to +0); evenly spaced 38 (+2, −1 to +4).

  So choosing costs 40 to 60% of the kitchen actions, saves 33 to 44% of the GPU time when both models run, and is nowhere clearly better than evenly spaced windows.
- *What follows for the claims:* describing every window takes 0.78 GPU seconds per second of video (V1), so the main system still keeps up with the camera. The small models are a way to save GPU time where that matters, not the reason for the answers, and on validation not a better way than describing every second window. The row of gate G2 in section 8 that says "the final system always uses our small model" no longer holds; what G2 allows us to claim about the action model does not change. SE1 is run with the action model alone, as in G2, and with both models.
- *Pictures for Qwen asked directly:* A0.9 fixed 96 pictures for wide videos and 48 for upright ones. The validation run of 9 December did not follow this: when the first upright recording did not fit on the GPU, the smaller number was kept for everything after it, so all 28 jobs got 48 pictures, also on the 8 of 14 recordings that are wide or mostly wide. This weakened the comparison system. 149 of its questions (the two camera-off conditions counted apart) had also been asked with 96 pictures on 6 December: there Qwen asked directly is useful in 62 with 96 pictures and in 51 with 48 (+7.4 points, 95% range over recordings +2.2 to +12.4); the 73 questions asked with 48 both times have the same answers. With the 96-picture answers put in where they are known (84 of the 233 questions of the PE3 preview), it is useful in 65.2% instead of 60.1%, against 60.1% for ENGRAM-cov (−5.2, −10.9 to +3.8). **The earlier "60% each" is therefore too favourable to ENGRAM.** Nothing was chosen with these numbers: A0.14 compared only ENGRAM with itself.
- *From now on* the number of pictures depends on the question's own footage only: 48 when one of its pictures is upright, otherwise 96. Should a question not fit on the GPU all the same, it alone gets fewer pictures, or caption characters, and the number is saved with its answer. The validation questions are asked again with this rule (and with ENGRAM-chosen; on the 3 kitchen sessions chosen by the action model only) before any test run; that run replaces the numbers above (done the same day: "The rehearsal" under Gate results).
- *Files:* a video that ends more than 2 s before it should now stops its recording with a message; before, a cut-off download would have counted as a short recording. The lengths of the 20 ADL videos are stored (`evaluation/sets/adl_lengths.json`, read from the dataset's own files). The intake detector finds the picture features of cut kitchen videos, and the hand features no longer stop when a wide and an upright video follow each other. No earlier result changes: gate G1 gives the same report, and no earlier recording had these cases.
- *Versions:* Qwen3-VL-4B, Qwen3-VL-2B and the search model are loaded in the exact version of the validation runs (`config.py`, MODEL_VERSIONS).

**A1 (2026-12-13, before any test run): the system is frozen (section 8, TODO E3).** `evaluation/frozen.json` holds:
- every setting that decides a result, in readable form: the models and their exact versions, window, frames and picture width, the prompt version and the fingerprint of every prompt text, the thresholds (action model 0.55, intake detector 0.49996, CAN'T TELL from 30% unfilmed, medicine never a plain "no"), the number of diary lines, caption characters and pictures, and the package versions of the validation runs;
- the fingerprint of every code file behind them: the diary, the answering, the time phrases, the choice of windows, the question generator, the truth and the scoring, and the lists of test recordings;
- the fingerprints of the model files (action model, intake detector, the draft's old model, hand and object detectors), which are too large for the repository; a copy is kept apart.

`python -m evaluation.freeze` lists every difference between the project and the freeze. The runs that make diaries and answers do not start on test recordings when there is one. Whoever has to change a frozen file from now on writes an amendment with the reason first and freezes again; the file keeps the list of what changed, when and why.

Also frozen: what is run on which test recording (`evaluation/jobs/test.json`, 526 diaries) and the test questions made by the rules of section 4 (`evaluation/jobs/test-answers.json`: 827 questions on 55 recordings, 320 about kitchen actions, 198 about drinking, 167 about eating, 142 about medicine, each asked with and without camera-off time; the file holds no answers).

Still to be written, and therefore not frozen yet: the path that types the questions people write into Mnemo (`evaluation/run_answers.py`, A0.16; its settings are frozen), and the analysis of the endpoints as fixed in sections 5 and 6. They are frozen the same way before the first test run. The 8B describer and answerer of SE7 are optional and would get their own list. The answers of the validation rehearsal (A0.19) check the frozen code on the GPU; they change nothing unless they show a fault.

**A2 (2026-12-15, before any test run): how the three main results are calculated (sections 5 and 6, TODO S1).** Code: `python -m evaluation.final_analysis`. Tests with made-up data whose answers are known: `tests/test_final_analysis.py`. Written before any test answer exists. The validation run below checks it.
- *Answers:* the first wording of each question (A0.2). ENGRAM reads its model's CAN'T TELL as NO (A0.15). ENGRAM-cov and ENGRAM-chosen-cov apply the rule of A0.14 and A0.17. An answer that cannot be read counts as CAN'T TELL and is also counted as unreadable. Every question of the job file needs an answer from every system; otherwise the analysis stops and names what is missing. Two copies of one answer file from different runs must be identical.
- *Truth:* the questions are made again from the labels and must be exactly those of the job file. All 827 test questions were checked on 2026-12-15.
- *Ranges:* recordings are resampled within their dataset (EPIC-KITCHENS clips, EPIC-KITCHENS sessions, ADL, Charades-Ego). In ADL and Charades-Ego one recording is one person, as section 6 asks. Rates are pooled over the questions of the drawn recordings. 10,000 resamples, seed 0, 95% percentile range.
- *p-values:* two-sided: twice the smaller share of resampled differences on either side of zero (each counted as +1 / (n + 1)), at most 1. So p < 0.05 goes with a 95% range that does not reach zero.
- *Holm's correction* covers the comparisons that decide an endpoint: three in PE1 (ENGRAM-binary, direct, LLoVi-style), two in PE3 (direct, LLoVi-style), one in PE2. ENGRAM-chosen is reported but decides nothing (A0.19).
- *McNemar:* the exact test is given next to each comparison. It decides nothing, because it treats the questions of one recording as independent.
- *"Lower" and "higher"* mean: the difference points the right way and its Holm-adjusted p-value is below 0.05.
- *PE1 is met* when two things hold. First, ENGRAM-cov's unsafe rate is lower than each of ENGRAM-binary, direct and LLoVi-style. Second, the one-sided lower end (5th percentile) of its useful rate minus ENGRAM-binary's is above −10 points; this margin is not Holm-corrected. If PE1 is not met, every comparison is still reported, and the paper does not claim safer answers (section 9).
- *PE3 is met* when ENGRAM-cov's useful rate is higher than both direct's and LLoVi-style's. Otherwise the paper's claim becomes cost and safety (section 9).
- *PE2 is met* when the balanced accuracy of every window with the state memory is higher than that of captions.
  - The memory is the frozen one (`modules/state_memory.json`, with its threshold per group). It is not fitted again on test diaries.
  - Captions believe the last open / close or on / off line of their own diary; with no line, the object counts as closed or off.
  - Balanced accuracy is pooled over all probes of T1 and T2, with all objects together. The groups (doors, taps, appliances) and the ranking number of A0.6 are shown too.
  - The false "closed" rate of the three CHECK variants on T2 is reported with its 95% range and decides nothing.
- *Also reported, deciding nothing:*
  - the endpoints with medicine included, and on medicine alone (A0.13);
  - each answer table by its true answer, next to "always yes / never" (A0.9);
  - unreadable answers;
  - how often both wordings get the same verdict (A0.2);
  - ENGRAM-chosen (A0.19);
  - once the two people's judgements exist (H2), PE1 and PE3 again on the questions none of whose medicine, drinking or eating events either person judged not visible (A0.5).
- *Questions written by people (H1):*
  - Their yes/no and "when" questions are part of T3 in PE3. They are scored like the others, against the writer's answer and time (30 s), and are also reported on their own.
  - Their free answers ("what") are judged by people (A0.2) and are not part of PE3.
  - PE1 uses the rule questions only, because only those are asked with camera-off time.
  - This part is added to the code together with the path that types those questions (A1). Both are frozen together, before the first test run.
- *Checked on validation* (answers of 9 and 13 December, diaries of 5 December; `evaluation/gate_results/final_analysis_val.md`). The code gives the numbers of the earlier previews. Ranges differ a little, because recordings are now drawn within their dataset.
  - PE1 would not be met: unsafe 27.4% against 32.7%, 29.2% and 38.1%; Holm-adjusted p 0.12, 0.84 and 0.011.
  - PE3 would not be met: 60.1% against 65.7% for direct (−5.6, p 0.20), and +3.4 against LLoVi-style (Holm-adjusted p 0.034).
  - PE2 would be met: 0.864 against 0.582 (+28.2 points, 95% range +15.1 to +32.2). This is optimistic, because the memory was fitted on these diaries.

**A3 (2026-12-17, before any test run): the questions people write (TODO H1), and the freeze of the last two pieces (A1).** Code: `evaluation/typed.py`, the typed path of `evaluation/run_answers.py`, and its part of `evaluation/final_analysis.py`. Tests: `tests/test_typed.py`. Written before any of the 200 questions exists.
- *What is asked:* the 20 ADL recordings, without camera-off time. `python -m evaluation.typed jobs` makes the job file `evaluation/jobs/test-typed.json` from the writers' file; it holds the two wordings of each question and never the answer. The person asks at the end of the recording.
- *Mnemo* (ENGRAM-cov, and ENGRAM-chosen-cov on its chosen windows) answers through `query/ask.py` exactly as in the app (A0.16), in both wordings.
- *The comparison systems* read the same two things from the words, with the same rules:
  - the kind of question (`kind_of`): yes/no, "when", a count, or where / what;
  - the asked period (`asked_period`, A0.18); without a time, the whole recording. A meal named in the period ("after lunch") is placed by the system's own diary: the captions' eating lines; the pictures have none, so for them it is the whole recording. A period outside the recording leaves nothing to look at.
- *How they answer:* yes/no and "when" with the prompts of the rule questions. A count or a where / what question gets a short answer in words: the caption lines of the period with the app's free-answer prompt (`query/llm_qa.PROMPT`), or the same pictures as a yes/no question with a request for a short answer. First wording only, as for the rule questions.
- *Scoring:*
  - A yes, no or can't-tell answer to a yes/no question, and a time, "never" or can't-tell answer to a "when" question, are scored against the writer's answer and time like the rule questions (30 s).
  - Every other answer to these questions (for example a count where the writer expected yes or no) is judged by two people as useful, unsafe or can't tell (A0.2, TODO H5). The analysis waits for that judgement.
  - Questions whose true answer is a place, a thing or a number are judged by people (H5) and are not part of PE3.
- *In PE3* the people's yes/no and "when" questions are part of T3 (A2) and are also reported on their own. A question that names a medicine (the words of A0.17) counts with the medicine questions.
- *Checked:* a dry run with a stand-in model on a validation home recording, with made-up questions, through the real runner for all three systems; the validation report of A2 is unchanged.
- *Frozen now:* `evaluation/run_answers.py`, `evaluation/typed.py` and `evaluation/final_analysis.py` join the frozen code (A1). The writers' file and `evaluation/jobs/test-typed.json` are frozen when the questions arrive, before any test run.

**A4 (2026-12-17, before any test run): how the "left open" alerts are counted (SE6, TODO S3).** Code: `python -m evaluation.alerts`. Tests with made-up moments: `tests/test_alerts.py`.
- *The alert:* it fires when an object has been believed open or switched on, without a "closed" in between, for a set time. After it fires, the next alert for that object needs a "closed" first.
- *Three ways of believing* are compared:
  - the state memory of the paper (frozen thresholds), on every window's diary;
  - what the app shows today: the last open / close / on / off line of the diary;
  - captions: the last such line of the captions' own diary.
- *Truth and moments:* those of PE2 (A0.6). Only the ends of filmed windows count where the order of the labels leaves no doubt, and beliefs are looked at only there.
- *Counted:*
  - a correct alert: the object is truly open or on at that moment;
  - a false alarm: it is truly closed or off; also given per hour of filmed footage;
  - an episode: a stretch truly open or on for at least the set time, without a hole of more than one window;
  - found: an episode with a correct alert inside it. Its delay is that alert minus (the start of the episode + the set time).
- *The set time:* section 5 says 5 minutes. On the 3 validation kitchen sessions no labelled stretch lasts that long (the longest: a stove on for 152 s), so 1 and 2 minutes are reported too. All three are fixed now, before any test run. The recordings are the long kitchen sessions (T2).
- *Validation* (3 sessions, 1.5 hours; `evaluation/gate_results/alerts_val.md`). After 1 minute, the memory finds 3 of 3 episodes with 2.0 false alarms per hour. The app's rule finds 0 of 3 with 8.0, and captions 0 of 3 with 7.3. After 5 minutes there is nothing to find: the memory gives 0.7 false alarms per hour, the app's rule 0.0, captions 2.7. This is optimistic for the memory, because it was fitted on these diaries.

**A5 (2026-12-18, before any test run): Mnemo is again our small models choosing the moments Qwen describes.** Decided by the project owner. This reverses the choice of the main system in A0.19; nothing else of A0.19 changes.
- *Why:* a wearable is worn all day, and for much of the day nothing happens. Describing every 4-second window spends the GPU on those idle stretches, while our small models skip them, and the project's own models belong at its core. Our validation videos are almost all activity (cooking in EPIC-KITCHENS, scripted actions in Charades-Ego), so they show the cost of choosing and little of its saving. The chest-camera mornings of ADL in the test are closer to real use.
- *Mnemo* in PE1 and PE3 is ENGRAM-chosen: the windows our small models choose (action model at least 0.55, intake detector at least 0.500, at least one window every 20 s; `evaluation/window_choice.py`), with the same answering. ENGRAM-chosen-cov applies the rule of A0.14 and A0.17; ENGRAM-chosen-binary does not.
- *The comparisons* stay as in A2: PE1, ENGRAM-chosen-cov against ENGRAM-chosen-binary, direct and LLoVi-style; PE3, against direct and LLoVi-style.
- *Every window described* (ENGRAM-cov) is reported next to it as the ceiling and decides nothing. PE2 and the alerts (A4) are unchanged: they measure the state memory on every window's diary.
- *No extra GPU:* since A0.7 each window is described on its own, so the chosen diary is the every-window diary restricted to the chosen windows (`window_choice.chosen_diary`), as in the rehearsal. The share of windows described per dataset is reported with the cost (SE3).
- *Validation* (rehearsal answers; `evaluation/gate_results/final_analysis_val.md`):
  - PE3: 56.7% right, against 60.1% with every window (−3.4 points, 95% range −6.1 to −1.1), 65.7% for direct (−9.0, −16.1 to −1.4; Holm-adjusted p 0.058) and 56.7% for LLoVi-style.
  - PE1: unsafe 30.1%, against 35.4% without the rule, 29.2% for direct, 38.1% for LLoVi-style and 27.4% with every window.
  - Neither endpoint would be met on validation, as before. The small models describe 29% to 67% of the windows, by dataset.
- If the guide decides otherwise before the test, another amendment reverses this one.

**A5.1 (2026-12-24, before any test run): how the waiting line of SE3 is simulated.** Code: `python -m evaluation.cost`; tests `tests/test_cost.py`.
- *Cost:* Qwen's measured GPU seconds per second of video; for Mnemo (A5) only the windows our gate chose.
- *Waiting line:* one GPU worker describes blocks of up to 8 consecutive described windows, as they were measured. A block closes when it holds 8 windows or when 32 s of video have passed since its first window, so with sparse windows nobody waits longer for company than when every window is described. A block starts when its last window has ended and the worker is free, and takes the sum of its windows' measured times. Styles with the CHECK line go one by one. Assumption: a smaller block costs the same per window as a block of 8 (not measured).
- *Reported:* per dataset and system, GPU seconds per video second, and on sessions the median, 95th-percentile and largest delay and the share of lines later than 60 s.
- *Validation* (`evaluation/gate_results/cost_val.md`): kitchen sessions, every window 0.70 GPU s per video s (median delay 37 s, 6% over 60 s), Mnemo 0.20 (23 s, 0%), one by one with CHECK 1.14 (93 s, 80%); homes, every window 0.82 (45 s, 41% over 60 s, because of upright videos), Mnemo 0.44 (32 s, 6%).

**A5.2 (2026-12-24, before any test run): how answers in words are judged (A3, TODO H5).** Code: `python -m evaluation.human.judge_answers`; tests `tests/test_judge_answers.py`.
- *Which answers:* exactly those the analysis cannot score itself (a people's yes/no or "when" question answered in words or in the wrong form), in both wordings where a system gave two, and every answer to a "where / what" question.
- *How:* two people judge each answer on its own card, next to the question and the writer's true answer, without the system's name, in a random order per person. Yes/no and "when": right, wrong, or "it says it cannot tell" (useful, unsafe, can't tell). Where / what: right, partly right, wrong, cannot tell (A0.2).
- *Disagreements:* the stricter verdict counts (wrong before can't tell before right). Cohen's kappa is reported for both scales.
- *Limit:* Mnemo's own wording can give it away; judges are told to judge the meaning only, and the paper says so.

**A6 (2026-12-25, before any test run): the team's questions and moment judgements are frozen.** Both files arrived
complete before any test run; no option of RUNBOOK step 6 was needed.
- *Questions (TODO H1):* 200 questions about all 20 ADL home recordings (10 per recording: 3 yes, 3 no, 2 when, 2 what,
  each in two wordings). Written by Sneha (`adl_P_01`–`adl_P_10`, saved `2026-12-23T17:21:27.653Z`) and Avinash
  (`adl_P_11`–`adl_P_20`, saved `2026-12-23T19:02:11.108Z`).
  - *Check:* `evaluation/human/kit.py` checks duplicate wordings within each recording rather than across the 20
    different people's videos (0 within-recording duplicates; `questions.html` did not forbid repeating common daily
    actions across different recordings). All checks pass (`no problems found`). Cross-check against ADL labels: 99 of
    100 yes/when times overlap an annotation (±15 s), 0 conflicts on "no" questions, and all 4 medicine questions align
    with ADL medicine labels (`adl_P_01`, `adl_P_02`, `adl_P_14`, `adl_P_15`).
  - *Authorship (confirmed by the project owner, 2026-12-25):* both writers watched the videos before seeing any Mnemo
    output and wrote/checked their own questions with no AI drafting.
- *Moment judgements (TODO H2):* all 365 test medicine, drinking and eating events judged independently by Sathwik
  (saved `2026-12-25T09:21:40.784Z`) and Akshitha (saved `2026-12-25T05:54:38.434Z`). Agreement: 300 of 365 the same
  (82.2%), Cohen's κ = 0.70. Merged (the less visible judgement counts, A0.5): 267 of 365 visible (`clear` 183,
  `hint` 84, `no` 30, `other` 68).
- *Frozen now:* `evaluation/sets/human_questions.json` (`f1c442cb88140ed7`), `evaluation/sets/human_moments.json`
  (`ea5993185eb515d7`) and `evaluation/jobs/test-typed.json` (`ee68c1b01fdfbc6a`), before any test run.

## Gate results (validation data only)

**G0, prompt (2026-12-03): lines-v3.** Sum of EPIC actions found + EPIC state actions found + intake events found: 275 for lines-v3 (129 + 48 + 98), 160 for lines-v6 (110 + 29 + 21). All 30 validation clips and 11 validation sessions were complete. Recalculated on 2026-12-04 from the same saved answers, after the diary-line parser was corrected and doubly labelled meals were merged (A0.4): 261 and 156, or 175 and 114 above the luck level. The choice is the same. On the kitchen actions alone the two prompts are not clearly different (+10 above luck, 95% range −8 to +25). Full table: `evaluation/gate_results/g0.md`.

**G2, choosing the moments (2026-12-05): τ = 0.55.** On the 30 validation EPIC clips, with the answers of the validation run, our model describes 30% of the windows and finds 44 kitchen actions above luck. With the same number of windows per clip: evenly spaced 40 (difference +5, 95% range −11 to +20), random 35 (+9, −5 to +24), picture change 41 (+4, −10 to +16), hand movement 39 (+5, −11 to +20), new scene 36 (+8, −5 to +22), the draft's old model 25 (+19, +4 to +38). Describing every window finds 76. No simple rule is clearly better, so the rule of section 8 allows the claim that the model is not worse than simple rules and clearly better than the draft's trigger, but not that it chooses better moments than simple rules. Full table: `evaluation/gate_results/g2.md`.

**G3, pictures for Qwen asked directly (2026-12-06): 96.** On the validation EPIC sessions 96 pictures fit on a T4 (12.1 GB at most). Upright Charades-Ego videos need twice as much per picture; there 48 fit (15.1 GB). Captions: 40,000 characters fit on every recording, 80,000 not on the longest. Every one of the 3 × 2 × 331 answers could be read automatically (A1). Report: `evaluation/gate_results/answers.md`.

**Speed of describing (V1, 2026-12-05).** On all validation recordings, Qwen3-VL-4B needs 0.78 GPU seconds per second of video when eight windows are described together without the CHECK line, against 1.14 one by one with it. Qwen3-VL-2B (0.34) and 4 frames per window (0.50) are faster but find clearly fewer actions (−328 and −137 above luck, both ranges below 0). Full table: `evaluation/gate_results/val.md`.

**Intake input (I1, 2026-12-07): pictures.** On the 11 Charades-Ego validation sessions (3,927 four-second windows), the detector on picture features, trained on all 1,307 training videos, reaches a window average precision of 0.067 ± 0.017 for medicine (chance 0.017), 0.206 ± 0.027 for drinking (0.075), 0.381 ± 0.014 for eating (0.117) and 0.404 ± 0.026 for any intake (0.190): mean ± SD over 5 seeds; three to four times chance for each kind, twice for any intake. Chance is the share of positive windows. The numbers are optimistic, because each seed's epoch was chosen on the same windows. Medicine is above chance but low. Full table: `evaluation/gate_results/intake_input.md`.

**Our own diary writer (D4, 2026-12-09): the original Qwen stays.** On all 44 validation recordings, with every window described (5,308 answers each, code ef855da), Qwen3-VL-4B with our adapter finds 7 fewer kitchen actions above luck than the original (455 against 462; 95% range −47 to +30), so condition 1 of A0.8 is not met. The other three are met: drinking and eating +29 above luck (71 against 43; 95% range +5 to +57), state memory refitted on its own reports 0.885 against 0.863 balanced accuracy, and 99.8% of its answers readable (the other 9 say only "PLACE: unknown"). It writes shorter answers (85 against 133 characters on average) and needs 0.42 GPU seconds per second of video against 0.78. It finds fewer of the labelled kitchen actions (514 against 567 of 1,793) and also far fewer by luck (59 against 105). As fixed in A0.8, this is reported as a negative finding: trained on the labels of 22 people's kitchens, the writer did not find clearly more kitchen actions in the kitchens of new people. Every system is therefore tested with the original Qwen only. Full table: `evaluation/gate_results/writer.md`.

**Answering with balanced questions (D4 step 5, 2026-12-09).** The validation questions of A0.11 (273 per condition, 14 recordings: 105 "it happened" and 105 "it did not happen" yes/no questions, 63 "when"), answered by all three systems from the original Qwen's diaries (code 1d91b90; every ENGRAM and captions answer readable, 542 of 546 for direct). Without camera-off time, useful answers: direct 59%, ENGRAM 53%, LLoVi-style 51%, "always yes / never" 42%; ENGRAM minus direct −6 points (95% range over recordings −15 to +3), minus LLoVi-style +2 (−1 to +5). Preview of PE1 (intake questions with camera-off time; ENGRAM-cov with the camera-off part of its rule only, no detector alarms yet): unsafe 14% for ENGRAM-cov against 26% for ENGRAM-binary, 33% for direct and 33% for LLoVi-style (all three differences with the whole 95% range below 0), but useful 38% against 51% for ENGRAM-binary: −13 points, one-sided lower end −28, where PE1 allows −10. The rule turns a "no" or a "last time" answer into CAN'T TELL whenever any part of the asked period was not filmed (48% of these answers); it never changes a "yes", so false "yes" answers to "it did not happen" questions stay at 26%. ENGRAM gives the same verdict to both wordings in 82% of questions (A0.2 asks for 90%). These are validation numbers; the rule is reconsidered on validation before the freeze (TODO A9). Direct had only 48 pictures everywhere in this run, so its numbers are too low (A0.19). Reports: `evaluation/gate_results/answers_balanced.md`, `evaluation/gate_results/endpoints_preview.md`.

**G1, the intake detector as evidence (2026-12-09): passes.** Counted as written in A0.12 (code dd934f9), with `models/small/intake_pictures_seed1.pt`, on the 11 validation Charades-Ego sessions: 3,510 four-second windows of session time and 201 medicine, drinking and eating events (I1 counted 3,927 windows because it counted a window across the border of two videos once for each video).
- *Window threshold 0.500:* it finds 181 of the 201 events (90%) and flags 1,655 windows, 47% of all.
- *Flags:* at 0.677 it finds 141 of 201 events (70%), and 368 of its 868 flagged windows (42.4%) lie on an event. Flagging blindly gives 21.1%. G1 passes, so ENGRAM-cov's flags use 0.677. How they enter the rule is TODO A9.
- *Per kind* (any-intake score): at 0.677 medicine 13 of 22, drinking 48 of 74, eating 80 of 105; at 0.500 18, 67 and 96. These say that an alarm went off near the event, not that the detector told medicine apart: the chosen run has the lowest medicine window AP of the five (0.044, chance 0.017; the others 0.058 to 0.083), because runs were chosen by the mean of the three kinds.
- These numbers are optimistic: the run, its epoch and both thresholds were chosen on these same sessions. The test people give the honest ones (SE2). Full table: `evaluation/gate_results/g1.md`.

**The "can't tell" rule (A9, 2026-12-12): at least 30% unfilmed, without the detector's alarms.** On the 113 validation drinking and eating questions with camera-off time (A0.13 to A0.15): ENGRAM-cov useful 61.9%, unsafe 27.4%, CAN'T TELL 10.6%; ENGRAM-binary 67.3% and 32.7%, direct 66.4% and 30.1%, LLoVi-style 56.6% and 38.1%.
- Useful, ENGRAM-cov minus ENGRAM-binary: −5.3 points (one-sided lower end −7.8, within PE1's −10).
- Unsafe, ENGRAM-cov minus ENGRAM-binary −5.3 (95% range −7.6 to +0.0), minus direct −2.7 (−19.2 to +9.4), minus LLoVi-style −10.6 (−20.9 to −4.8). On validation PE1 would therefore not be met: ENGRAM-cov is not clearly safer than Qwen asked directly, and only just safer than without the rule.
- Every candidate traded about one useful answer for one avoided mistake. Of ENGRAM-binary's 30 wrong NO and "last time" answers, 6 were about an act that happened while the camera was off; the other 24 were filmed, but the diary has no line about them, or gives the wrong time. With the detector's alarms the fewest answers were unsafe (8.0%), but 66% became CAN'T TELL.
- Before A0.15, with the model's own CAN'T TELL kept, the same rule chose 20% (useful 59.3%, unsafe 24.8%).
- PE3 preview (all questions except medicine, without camera-off time): ENGRAM-cov 60.1%, direct 60.1% (difference +0.0, 95% range −7.0 to +7.7), LLoVi-style 56.7% (+3.4, +0.5 to +6.5). Direct had too few pictures here; with the known 96-picture answers it is at 65.2% (A0.19).
- Medicine alone, reported only, with camera-off time: ENGRAM-cov useful 0.0%, unsafe 2.5%, CAN'T TELL 97.5% since A0.17 (before A0.15: 12.5%, 15.0%, 72.5%; between the two: 47.5%, 37.5%, 15.0%); ENGRAM-binary useful 55.0% and unsafe 45.0%, direct 47.5% and 40.0%.
- Optimistic, because the rule and the reading were chosen on these answers. Reports: `evaluation/gate_results/a9.md`, `evaluation/gate_results/endpoints_preview_12dec.md`.

**The rehearsal (E3b, 2026-12-13): the frozen code on the validation questions, with the pictures of A0.9.** Code 61a83d6, all 56 jobs, no error; no question had to be made smaller; 542 of 546 answers of direct and all 1,092 of ENGRAM-chosen are readable (the other 4 questions have no filmed picture). ENGRAM and LLoVi-style are those of 9 December, whose prompts have not changed. Where direct had the same number of pictures as on 9 December (210 questions), every answer is the same word for word.
- *PE3 preview* (233 questions, all except medicine, without camera-off time), useful: direct 65.7%, ENGRAM-cov 60.1%, ENGRAM-chosen 56.7%, LLoVi-style 56.7%. ENGRAM-cov minus direct −5.6 points (95% range −12.6 to +4.1): not better, and not clearly worse. Kitchen actions 49% against 57%, drinking 74% against 80%, eating 69% against 67%.
- *PE1 preview* (113 drinking and eating questions, with camera-off time), unsafe: ENGRAM-cov 27.4%, direct 29.2% (−1.8, −15.6 to +8.1), ENGRAM-chosen 30.1%; useful 61.9%, 67.3% and 59.3%. On validation PE1 would not be met.
- *With medicine* (273 questions) direct is clearly better: 63.7% against 51.6% (−12.1, −20.3 to −2.8), the price of A0.17.
- *The full diary is better than the chosen moments:* +3.4 points in PE3 (+1.1 to +6.8), with 49% of the windows described (on the 3 kitchen sessions chosen by the action model only). This supports the decision of A0.19.
- *Time on the T4:* about 2 seconds per answer for ENGRAM, once the diary exists, and about 20 for direct, which needs the video for every question.
- Nothing is changed because of these numbers. Report: `python -m evaluation.endpoints_preview <run of 9 December> <rehearsal>`, `evaluation/gate_results/endpoints_preview_rehearsal.md`.

**The same verdict in other words (A6, 2026-12-12): 91.9%.** Of the 273 validation questions asked in two wordings, without camera-off time, Mnemo gives both the same verdict in 251 (91.9%) since A0.15 and A0.17, against 223 (81.7%) as the model said it: drinking and eating 92.0%, kitchen actions 95.0%, medicine 82.5% (33 of 40). Part of the gain is that two verdicts became one: A0.15 reads CAN'T TELL as NO. Left: 12 YES against NO, 3 YES against CAN'T TELL, 3 a time against CAN'T TELL, and 4 with different times or a time against NO. Report: `evaluation/gate_results/a6.md`.

Seen while checking G0, on validation data: lines-v3 found 30 of 74 drinking events and 40 of 105 eating events, but only 1 of 22 medicine events. Shifting the true events in time drops drinking and eating to chance, so the timing is right. In most of the medicine clips looked at, the tablet cannot be seen. Any claim about medicine therefore depends on the intake detector (G1).
