## I1: what the intake detector looks at (validation people only)

Average precision per 4-second window on the Charades-Ego validation people: 11 sessions, 468 stretches, 3,927
windows (68 with medicine, 294 with drinking, 460 with eating). A window counts as positive if any of its frames is.
Chance is what a score that knows nothing gets: the share of positive windows (`model.small_tcn.window_chance`, the
same windows as `window_ap`).

**Picture features** (CLIP ViT-B/32, OpenAI weights, twice a second, 512 numbers), all 1,307 training videos, 5 seeds,
40 epochs at most; each seed keeps its best epoch on these validation windows (code 3c0e227, 7 Dec 2026):

| Seed | best epoch | medicine | drinking | eating | any intake | mean |
|---|---|---|---|---|---|---|
| 0 | 4 | 0.083 | 0.194 | 0.386 | 0.409 | 0.221 |
| 1 **(chosen)** | 4 | 0.044 | 0.250 | 0.386 | 0.431 | 0.227 |
| 2 | 5 | 0.068 | 0.184 | 0.381 | 0.376 | 0.211 |
| 3 | 2 | 0.082 | 0.191 | 0.357 | 0.378 | 0.210 |
| 4 | 5 | 0.058 | 0.211 | 0.395 | 0.426 | 0.221 |
| **mean ± SD** | | 0.067 ± 0.017 | 0.206 ± 0.027 | 0.381 ± 0.014 | 0.404 ± 0.026 | 0.218 ± 0.007 |
| chance | | 0.017 | 0.075 | 0.117 | 0.190 | 0.070 |
| times chance | | 3.9 | 2.8 | 3.3 | 2.1 | 3.1 |

**Hand features against pictures, on the same videos** (4 Dec 2026): hand features exist only for 115 of the 1,307
training videos and 95 validation videos, so the two inputs were compared there, 3 seeds each (chance in brackets):

| Input | medicine | drinking | eating |
|---|---|---|---|
| hand features | 0.03 (0.03) | 0.14 (0.08) | 0.11 (0.09) |
| picture features | 0.07 (0.03) | 0.15 (0.08) | 0.19 (0.08) |

**Choice: picture features** (evaluation plan, amendment A0.10). Hands are found in only 13 to 19% of these frames, and
the hand features are at chance for medicine (0.03 against 0.03) and close to it for eating (0.11
against 0.09).

**Read with care:**
- The numbers are optimistic: every seed's epoch (2 to 5) was chosen on the same validation windows. The test people
  (SE2) give the honest number.
- Medicine is about four times chance but still low: 0.067 means most windows the detector ranks highest are not
  medicine.
- The Charades-Ego camera sits on the forehead and tips up when someone drinks; pictures may partly learn that tilt.
  Our camera sits on the chest. The zero-shot result on the chest-camera ADL recordings (SE2) shows whether it carries
  over.
