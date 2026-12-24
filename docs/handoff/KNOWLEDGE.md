# KNOWLEDGE — how Mnemo / ENGRAM works, what was decided, and every validation number

All numbers below are from **validation** data unless marked otherwise; the final test has not been run. Each number
names the file it comes from. `docs/evaluation_plan.md` is the authority; this file summarises it.

## 1. Architecture (main mode, amendment A5)

```
video → HOI-TCN v2 (hands + objects, 5 frames/s) ┐
      → Intake-TCN (CLIP picture, 2 frames/s)    ┴→ gate per 4-s window → chosen windows only → Qwen3-VL-4B
        → PLACE / STATE / DID lines → diary (text; video deleted) → state memory (P(open) per object)
question → asked period from the words → search (keywords + MiniLM, rank fusion) → 60 lines → Qwen reads text
        → YES / NO / time / CAN'T TELL → safety rules (≥30% unfilmed → CAN'T TELL; medicine never a plain NO)
```

| Part | Details | Code |
|---|---|---|
| Hand + object features | 105 numbers per frame at 5 fps, 640 px: 2 hands × 45 (present, wrist x/y, 20 points relative to wrist / hand size, velocity), nearest object 13 (YOLOv8n, 80 COCO classes, conf ≥ 0.35), camera motion 2. MediaPipe Hand Landmarker, conf ≥ 0.5 | `modules/features.py`, `model/perception_store.py` |
| Picture features | CLIP ViT-B/32 (OpenAI weights, `ViT-B-32-quickgelu`), whole frame 224×224, 512 numbers, 2 per second | `intake/pictures.py` |
| HOI-TCN v2 (ours) | group encoders (hands 90→64, object 13→32, camera 2→8, GELU) → 1×1 conv 104→96 → 4 residual causal blocks (kernel 3, dilations 1-2-4-8, LayerNorm per step, GELU, dropout 0.2) → 1×1 conv → sigmoid heads pick/put and open/close/on/off. 240,058 parameters; sees 61 frames ≈ 12 s | `model/small_tcn.py`, `models/small/gate_seed0.pt` |
| Intake-TCN (ours) | same backbone, input CLIP 512→64; heads medicine, drink, eat. 262,851 parameters | `models/small/intake_pictures_seed1.pt` |
| Training (both) | BCE with positive weight √(neg/pos); AdamW lr 1e-3, weight decay 1e-3, cosine, grad clip 1.0; crops of 64 frames, batch 32, half with a positive; ≤ 40 epochs × 125 steps, early stop 10; group dropout 0.1; 5 seeds, best on validation kept | `model/small_tcn.py`, `model/train_small.py` |
| Gate (A5) | describe a 4-s window if HOI-TCN v2 ≥ 0.55 (G2) or Intake-TCN ≥ 0.49996 (G1, "0.500") or 20 s since the last described window | `evaluation/window_choice.py`, `evaluation/selectors.py` |
| Describer | Qwen3-VL-4B-Instruct (pinned revision in `config.py` MODEL_VERSIONS), 16-bit on T4, greedy, ≤ 300 new tokens, 8 frames at 448 px wide per 4 s, 8 windows per batch. Prompt `lines-v3` | `modules/vlm_logger.py`, `config.py` |
| Diary | parser turns PLACE / STATE / DID lines into rows (time, verb, object, where, place); empty lines dropped; a change in a STATE report adds a change row | `modules/vlm_logger.py` |
| State memory | two-state Markov: c = 1/mean open time, o = openings per hour/3600, usual u = o/(c+o); p(t) = u + (p − u)·e^{−(c+o)Δt}; each window multiplies the odds by a likelihood ratio of what it says; open if p ≥ threshold (doors 0.002, taps 0.045, appliances 0.769) | `modules/state_memory.py`, `modules/state_memory.json` |
| Answering | at most 60 lines (`MAX_ROWS`) found by keyword (IDF weights) + meaning search (all-MiniLM-L6-v2) fused by reciprocal rank (k = 60); same Qwen, text only, ≤ 60 tokens; its own CAN'T TELL read as NO (A0.15); CAN'T TELL if ≥ 30% of the checked period unfilmed (A0.14); medicine never a plain NO (A0.17) | `query/coverage_qa.py`, `query/ask.py`, `search/rank.py` |
| Typed questions | router: count / state / when / yes-no / where-what; times from words (`query/time_phrases.py`, A0.18); app and paper share `query/ask.py` (A0.16) | `query/ask.py` |
| Comparison systems | Qwen asked directly: 96 frames of the asked period (48 if upright) with clock labels (A0.9, A0.19). Captions (LLoVi-style): actions-only diary of every window, ≤ 40,000 characters | `evaluation/qa_baselines.py` |
| App | React + Vite → FastAPI → PostgreSQL (no video kept); small-model service on CPU; Qwen service on a Kaggle GPU with a token. **Its gate still uses the old `models/hoi_tcn.pt`** | repo `mnemo-software`, branch `shared-answers` |

Prompt texts: describer `python -c "from modules.vlm_logger import build_prompt; print(build_prompt(8,4.0,True,None,'lines-v3'))"`;
answering `_INTRO`, `_YESNO`, `_WHEN` in `query/coverage_qa.py`; direct `_DIRECT_*` in `evaluation/qa_baselines.py`;
free answers `PROMPT` in `query/llm_qa.py`. Their fingerprints are frozen in `evaluation/frozen.json`.

## 2. Data and splits (`evaluation/sets/*.json`, rebuilt identically by `tests/test_eval_sets.py`)

| Dataset | Training | Validation (all decisions) | Final test (once) |
|---|---|---|---|
| EPIC-KITCHENS-100 (head camera, kitchens; CC BY-NC 4.0) | 491 of the 521 pieces used (TODO M1), 22 people, ~8.7 h | 30 one-minute clips (5 people); 3 sessions, 8 videos, 1.5 h | 100 one-minute clips (5 people, 1.7 h); 8 sessions, 45 videos, 4 people, 3.9 h |
| Charades-Ego (first person, homes; non-commercial) | 1,307 videos (Intake-TCN) | 11 sessions, 468 videos, 11 people, 3.9 h | 27 sessions, 760 videos, 27 people, 6.1 h |
| ADL (chest-mounted GoPro, own homes; research use, no licence text) | none | none | 20 recordings, 20 people, 9.1 h (zero-shot) |
| Ego4D NLQ | none | none | 3 earlier runs of 20 clips each, reported as already run |

Sessions join a person's videos back to back; simulated camera-off blocks cover 15% of each session (stored in the set
files). Test questions: 827 by rule (320 kitchen actions, 198 drinking, 167 eating, 142 medicine), each with and without
camera-off time, each in two wordings, every yes/no with an opposite-answer twin (A0.11); plus 200 by people (H1).
365 intake moments (282 Charades-Ego: 135 drink, 117 eat, 30 medicine; 83 ADL: 56 drink, 16 eat, 11 medicine) for H2.
Annotation files live in `data/` (not in git): `data/demo/EPIC_100_*.csv`, `data/charades_ann/CharadesEgo/`; ADL labels
in `~/Documents/Engram/datasets/ADL/ADL_annotations/`.

## 3. Decisions and why (amendments in `docs/evaluation_plan.md`)

| Id | Decision | Why |
|---|---|---|
| A0 | sessions joined back to back | the earlier gaps were an artefact, not camera-off time |
| A0.1 | every "found" number shown with its luck level (same lines at 9 wrong times) | the draft's 17 → 30 gain was mostly luck (25 by chance) |
| A0.2 | answers scored by meaning, never wording; two wordings per question | fairness to all systems |
| A0.3–A0.5 | people's questions on ADL; one event per act; moments judged for visibility | chest camera; doubled Charades labels; invisible tablets |
| A0.6–A0.7 | sure-truth probes for open/closed; no CHECK line; probability memory | 113 of 605 fridge openings lack a closing; CHECK +19 not clear, +46% GPU |
| A0.8 | own LoRA diary writer kept only if it wins by a fixed rule | it did not win (see section 5) |
| A0.9, A0.19 | direct gets 96 / 48 pictures; captions 40,000 chars | largest that fit on a T4 (G3) |
| A0.10, A0.12 | Intake-TCN on pictures; how gate G1 is counted | hands visible in 13–19% of home frames |
| A0.11 | balanced yes/no twins | 81% of first questions were "yes" |
| A0.13 | medicine set aside (with the guide) | 1 of 22 medicine moments recognised |
| A0.14–A0.17 | CAN'T TELL from ≥ 30% unfilmed; model's CAN'T TELL = NO; medicine never NO | chosen on validation by fixed rules |
| A0.16, A0.18 | one answering module for app and paper; time phrases | the paper must test what the app does |
| A1 | system frozen 13 Dec | before any test run |
| A2 | final analysis rules: bootstrap over recordings within dataset, Holm, McNemar shown; PE1 needs lower unsafe than all three + useful ≥ −10 points | fixed before test answers |
| A3 | the people's questions asked as typed; free answers judged by people | fair to all systems |
| A4 | left-open alerts counted at 1, 2, 5 minutes | no labelled 5-minute stretch on validation |
| A5 | **Mnemo = gate chooses windows (ENGRAM-chosen)**; every window = ceiling | wearables are idle much of the day; our own models at the core (owner's decision, 18 Dec) |
| A5.1 | SE3 waiting line: blocks of ≤ 8 windows within 32 s, measured times | fixed before the test (24 Dec) |
| A5.2 | answers in words judged blind by two people; the stricter verdict wins | fixed before the test (24 Dec) |

## 4. Validation numbers (file of origin)

- Prompt G0: lines-v3 175 vs lines-v6 114 actions above luck (`evaluation/gate_results/g0.md`).
- Describing speed: 0.78 GPU s per video s on all validation (0.70 kitchen sessions), was 1.14 one by one with CHECK
  (`val.md`, plan "Speed of describing").
- State memory: balanced accuracy 0.86 vs 0.71 old vs 0.64 captions-line; doors 0.91, taps 0.90, appliances 0.75
  (`state_memory.md`). In the final analysis on validation: 0.864 vs 0.582 for the captions system; ranking 0.949
  (`final_analysis_val.md`).
- HOI-TCN v2: window AP pick/put 0.55 ± 0.01 (chance 0.40), state 0.37 ± 0.01 (chance 0.24) (TODO M1). G2 at 0.55:
  44 actions above luck vs evenly spaced 40 (+5, −11 to +20), old model 25 (+19, +4 to +38); every window 76 (`g2.md`).
- Intake-TCN: window AP medicine 0.067 ± 0.017 (0.017), drink 0.206 ± 0.027 (0.075), eat 0.381 ± 0.014 (0.117)
  (`intake_input.md`); G1: 141 of 201 events at 0.677 with 42.4% precision (blind 21.1%); 181 of 201 at 0.500 (`g1.md`).
- Choosing windows: kitchen clips 46 vs 76 above luck (67% described), sessions 139 vs 345 (29%), homes 39 vs 43 (56%);
  evenly spaced 52 / 150 / 38 (`chosen_moments.md`).
- Main endpoints with A5 (`final_analysis_val.md`): PE3 (233 questions, no medicine): Mnemo 56.7%, every window 60.1%,
  Qwen asked directly 65.7%, captions 56.7%; Mnemo − direct −9.0 (−16.1 to −1.4). PE1 (113 drink/eat, camera-off):
  unsafe Mnemo 30.1%, without rule 35.4%, direct 29.2%, captions 38.1%, every window 27.4%. On validation PE1 and PE3
  would not be met; PE2 would be.
- Same verdict for both wordings: 91.9% (`a6.md`). Medicine with every window: useful 0.0%, unsafe 2.5%, CAN'T TELL 97.5%.
- Alerts after 1 minute (3 sessions): memory 3 of 3 found, 2.0 false alarms/h; last-line rule 0 of 3, 8.0/h; captions
  0 of 3, 7.3/h (`alerts_val.md`).
- Time per answer on a T4: Mnemo ~2 s, captions ~6 s, direct ~17 s (rehearsal answer files; plan "The rehearsal").
- Storage: about 0.12 MB of diary text per hour against about 209 MB of video (measured on the 3.9 h of home validation).

## 5. Failed or rejected experiments (report them)

- Own diary writer (LoRA on Qwen3-VL-4B, D4): −7 kitchen actions (−47 to +30); better on drink/eat (+29) and faster
  (0.42 s/s) but not kept by the rule fixed before training (`writer.md`).
- CHECK line ("is it still open?"): +19 actions, not clear, 46% more GPU; removed (A0.7).
- SEEN line (prompts v4, v5): halved the STATE lines; rejected (`config.py` comment).
- Hand features for intake: at chance for medicine and eating (I1).
- Our gate is not better than evenly spaced windows on validation (G2, chosen_moments); kept as main mode for cost (A5).
- Detector alarms inside the CAN'T TELL rule: two thirds of answers became CAN'T TELL; dropped (A0.14).
- Qwen3-VL-2B and 4 frames per window: faster (0.34, 0.50 s/s) but far fewer actions (−328, −137) (`val.md`).
- The draft's "17 → 30 state actions" gain was mostly luck; corrected in the draft and website, but the submitted
  Phase 2 report and slides still show it (W1).

## 6. Known bugs and open problems

- **Upright video is slow** (V4): frames are made 448 px wide, so an upright frame has 3.2× the pixels (1,400 vs 448
  picture tokens per window); 1.16 vs 0.53 GPU s per video s. Frozen: fix only after the test.
- Long answers delay a batch of 8 windows (worst 65 s vs usual 20 s) in live use.
- The app still uses the old gate model and prompt v6 by default (APP1, APP2).
- The answers notebook reads only one diaries zip: merge accounts first (RUNBOOK step 8).
- `evaluation/window_choice.py` needs the test diaries, so the gate's windows on test are made after the diary run.
- A7: the app's picture search uses a slightly different CLIP activation than training; not compared yet.
- F2: parallel feature runs reached 33 frames/s on battery; the 35 target is to be re-measured plugged in.
- The local `ADL/videos/P_02.MP4` is an incomplete download (the Kaggle copy in `engram-adl` is the one used).
- The 17 Dec guide-update doc says "every window" is the main mode: outdated since A5.

## 7. People and places

- Owner Likhith (git user MrLR22). Team: Sathwik (H0, H2, M4), Akshitha (H2, APP3), Sneha (H1 P_01–P_10, W3),
  Avinash (H1 P_11–P_20, A5/H4 phrases: UNVERIFIED). Guide: the project guide at Amrita (review of 25 Nov 2026).
- Team kit: `evaluation/human/` (built copy in `~/Documents/Engram/team_kit/`); team guide PDF in
  `~/Documents/Engram/for_the_team/`. Kaggle datasets: `engram-epic-test`, `engram-adl` (private).
- Review of 25 Nov 2026 (summary): small-model claim too strong; tests too small; reuse of outputs; leading CHECK line;
  QA not statistically convincing; medicine and alerts untested; only kitchens and head cameras; "wearable" not shown;
  novelty unclear; retrieval untested; privacy. Suggested venues: Expert Systems with Applications, or JBHI with a user
  study. Where each point is handled: table at the end of `TODO.md`.
- Journal shortlist (18 Dec): Expert Systems with Applications (IF 9.4, Elsevier page), backup Engineering Applications
  of Artificial Intelligence (9.0); no open Q1 special issue fitted squarely.
