## Our own diary writer: kept or not (A0.8, validation people only)

Writer: Qwen3-VL-4B with our adapter 74c188d30c8c. Original: the same model as it comes, validation run of 5 Dec. Recordings: 44 of 44 for the writer, 44 of 44 for the original.

| Condition (fixed on 5 Dec, before any training) | writer | original | difference | met |
|---|---|---|---|---|
| 1. more kitchen actions above luck (low end of the range > 0) | 455 | 462 | -7 (95% range -47 to +30, 33 recordings) | no |
| 2. drinking and eating not clearly worse (high end of the range >= 0) | 71 | 43 | +29 (95% range +5 to +57, 11 recordings) | yes |
| 3. state memory loses at most 0.03 of balanced accuracy | 0.885 | 0.863 | +0.022 | yes |
| 4. at least 98% of its answers can be read | 5299 of 5308 (99.8%) | 5308 of 5308 (100.0%) | - | yes |

**Decision: the original Qwen stays (reported as a negative finding).**

Kitchen actions: the 33 EPIC recordings; drinking and eating: the 11 Charades-Ego sessions; numbers are found above luck, with the lines the state memory adds, as in the validation run. State memory: "probability memory", all objects, refitted on each writer's own diaries as in A0.7 (evaluation/fit_state_memory.py). Readable: the diary's parser finds a PLACE, DID or STATE line.

### Everything else, for the report (not part of the rule)

Found / labelled (luck level).

| Diary writer | actions | changes | medicine | drink | eat | lines per hour | VLM s per video s |
|---|---|---|---|---|---|---|---|
| writer | 514/1793 (59) | 172/399 (21) | 3/22 (2) | 51/74 (19) | 64/105 (25) | 1379 | 0.422 |
| original | 567/1793 (105) | 190/399 (38) | 1/22 (2) | 24/74 (5) | 36/105 (12) | 1736 | 0.784 |

Writer minus original, above luck: open/close/on/off -1 (95% range -34 to +36, 33 recordings); medicine +2 (95% range +0 to +6, 11 recordings).
