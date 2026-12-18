# The three main results (analysis plan, section 5; amendments A2 and A5)

Mnemo = engram-chosen-cov: our small models choose the moments Qwen describes (A5). engram-cov: every moment described, reported as the ceiling. engram-chosen: Mnemo without the "can't tell" rule.

Answers: runs/val-answers-balanced, runs/val-rehearsal. Diaries: runs/val. Jobs: evaluation/jobs/val-rehearsal.json, evaluation/jobs/val.json. 10,000 resamples, seed 0.

## PE1: fewer confident mistakes about drinking and eating, with camera-off time: **not met**

Unsafe rate clearly lower than: engram-chosen no, direct no, llovi yes. Useful rate within 10 points of ENGRAM-binary: yes.

### PE1, main

113 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 67 (59.3%) | 34 (30.1%) | 12 (10.6%) | 0 |
| engram-chosen | 73 (64.6%) | 40 (35.4%) | 0 (0.0%) | 0 |
| direct | 76 (67.3%) | 33 (29.2%) | 4 (3.5%) | 4 |
| llovi | 64 (56.6%) | 43 (38.1%) | 6 (5.3%) | 0 |
| engram-cov | 70 (61.9%) | 31 (27.4%) | 12 (10.6%) | 0 |

Unsafe rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram-chosen: -5.3 (-7.6 to +0.0); p 0.0612, Holm 0.1224; McNemar 0 against 6, p 0.0312
- direct: +0.9 (-10.7 to +8.8); p 0.9375, Holm 0.9375; McNemar 14 against 13, p 1.0000
- llovi: -8.0 (-15.4 to -4.8); p 0.0002, Holm 0.0006; McNemar 3 against 12, p 0.0352
- engram-cov: +2.7 (-1.4 to +6.7); p 0.2156; McNemar 5 against 2, p 0.4531
- useful rate, minus engram: -5.3 (-8.1 to +0.0); one-sided lower end -7.8, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (65): engram-chosen-cov 33/26/6; engram-chosen 33/32/0; direct 37/27/1; llovi 30/32/3; engram-cov 35/24/6; always yes / never 48/17/0
- it did not happen (48): engram-chosen-cov 34/8/6; engram-chosen 40/8/0; direct 39/6/3; llovi 34/11/3; engram-cov 35/7/6; always yes / never 5/43/0

### PE1, with medicine

153 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 67 (43.8%) | 34 (22.2%) | 52 (34.0%) | 0 |
| engram-chosen | 95 (62.1%) | 58 (37.9%) | 0 (0.0%) | 0 |
| direct | 95 (62.1%) | 50 (32.7%) | 8 (5.2%) | 4 |
| llovi | 69 (45.1%) | 50 (32.7%) | 34 (22.2%) | 0 |
| engram-cov | 70 (45.8%) | 32 (20.9%) | 51 (33.3%) | 0 |

Unsafe rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram-chosen: -15.7 (-17.9 to -11.1); p 0.0002, Holm 0.0006; McNemar 0 against 24, p 0.0000
- direct: -10.5 (-20.0 to -3.6); p 0.0068, Holm 0.0068; McNemar 14 against 30, p 0.0226
- llovi: -10.5 (-17.7 to -6.7); p 0.0002, Holm 0.0006; McNemar 3 against 19, p 0.0009
- engram-cov: +1.3 (-2.8 to +4.2); p 0.5145; McNemar 5 against 3, p 0.7266
- useful rate, minus engram: -18.3 (-23.0 to -14.1); one-sided lower end -21.9, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (83): engram-chosen-cov 33/26/24; engram-chosen 33/50/0; direct 46/36/1; llovi 30/38/15; engram-cov 35/25/23; always yes / never 60/23/0
- it did not happen (70): engram-chosen-cov 34/8/28; engram-chosen 62/8/0; direct 49/14/7; llovi 39/12/19; engram-cov 35/7/28; always yes / never 10/60/0

### PE1, medicine alone

40 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 0 (0.0%) | 0 (0.0%) | 40 (100.0%) | 0 |
| engram-chosen | 22 (55.0%) | 18 (45.0%) | 0 (0.0%) | 0 |
| direct | 19 (47.5%) | 17 (42.5%) | 4 (10.0%) | 0 |
| llovi | 5 (12.5%) | 7 (17.5%) | 28 (70.0%) | 0 |
| engram-cov | 0 (0.0%) | 1 (2.5%) | 39 (97.5%) | 0 |

Unsafe rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram-chosen: -45.0 (-53.1 to -30.0); p 0.0004, Holm 0.0008; McNemar 0 against 18, p 0.0000
- direct: -42.5 (-52.4 to -32.0); p 0.0002, Holm 0.0006; McNemar 0 against 17, p 0.0000
- llovi: -17.5 (-29.7 to -9.3); p 0.0004, Holm 0.0008; McNemar 0 against 7, p 0.0156
- engram-cov: -2.5 (-11.5 to +0.0); p 0.7031; McNemar 0 against 1, p 1.0000
- useful rate, minus engram: -55.0 (-70.0 to -46.9); one-sided lower end -66.7, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (18): engram-chosen-cov 0/0/18; engram-chosen 0/18/0; direct 9/9/0; llovi 0/6/12; engram-cov 0/1/17; always yes / never 12/6/0
- it did not happen (22): engram-chosen-cov 0/0/22; engram-chosen 22/0/0; direct 10/8/4; llovi 5/1/16; engram-cov 0/0/22; always yes / never 5/17/0

## PE2: open or closed: **met**

3179 probes (222 open) on 30 kitchen recordings. Balanced accuracy: every window with state memory 0.864, captions 0.582; difference +28.2 points (+15.1 to +32.2), p 0.0004.

How often an open moment gets a higher probability than a closed one (A0.6; 0.5 = guessing): every window 0.949, captions 0.582.

By group: states: door 0.939, tap 0.891, power 0.747; captions: door 0.770, tap 0.496, power 0.457

## PE3: more questions answered right, without camera-off time: **not met**

Useful rate clearly higher than: direct no, llovi no

### PE3, main

233 questions on 14 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 132 (56.7%) | 101 (43.3%) | 0 (0.0%) | 0 |
| direct | 153 (65.7%) | 80 (34.3%) | 0 (0.0%) | 0 |
| llovi | 132 (56.7%) | 96 (41.2%) | 5 (2.1%) | 0 |
| engram-cov | 140 (60.1%) | 93 (39.9%) | 0 (0.0%) | 0 |

Useful rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -9.0 (-16.1 to -1.4); p 0.0292, Holm 0.0584; McNemar 20 against 41, p 0.0099
- llovi: +0.0 (-3.7 to +2.6); p 1.0000, Holm 1.0000; McNemar 19 against 19, p 1.0000
- engram-cov: -3.4 (-6.1 to -1.1); p 0.0016; McNemar 8 against 16, p 0.1516
- same verdict for both wordings: 227 of 233 (97.4%)

By the true answer (useful / unsafe / can't tell):

- it happened (140): engram-chosen-cov 64/76/0; direct 84/56/0; llovi 71/65/4; engram-chosen 64/76/0; engram-cov 78/62/0; always yes / never 93/47/0
- it did not happen (93): engram-chosen-cov 68/25/0; direct 69/24/0; llovi 61/31/1; engram-chosen 68/25/0; engram-cov 62/31/0; always yes / never 5/88/0

### PE3, with medicine

273 questions on 14 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 133 (48.7%) | 104 (38.1%) | 36 (13.2%) | 0 |
| direct | 174 (63.7%) | 95 (34.8%) | 4 (1.5%) | 0 |
| llovi | 138 (50.5%) | 103 (37.7%) | 32 (11.7%) | 0 |
| engram-cov | 141 (51.6%) | 96 (35.2%) | 36 (13.2%) | 0 |

Useful rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -15.0 (-21.8 to -6.6); p 0.0004, Holm 0.0008; McNemar 20 against 61, p 0.0000
- llovi: -1.8 (-6.3 to +1.1); p 0.3062, Holm 0.3062; McNemar 20 against 25, p 0.5515
- engram-cov: -2.9 (-5.3 to -1.0); p 0.0016; McNemar 8 against 16, p 0.1516
- same verdict for both wordings: 260 of 273 (95.2%)

By the true answer (useful / unsafe / can't tell):

- it happened (158): engram-chosen-cov 65/77/16; direct 95/63/0; llovi 71/71/16; engram-chosen 65/93/0; engram-cov 79/64/15; always yes / never 105/53/0
- it did not happen (115): engram-chosen-cov 68/27/20; direct 79/32/4; llovi 67/32/16; engram-chosen 88/27/0; engram-cov 62/32/21; always yes / never 10/105/0

### PE3, medicine alone

40 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-chosen-cov | 1 (2.5%) | 3 (7.5%) | 36 (90.0%) | 0 |
| direct | 21 (52.5%) | 15 (37.5%) | 4 (10.0%) | 0 |
| llovi | 6 (15.0%) | 7 (17.5%) | 27 (67.5%) | 0 |
| engram-cov | 1 (2.5%) | 3 (7.5%) | 36 (90.0%) | 0 |

Useful rate, engram-chosen-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -50.0 (-64.5 to -30.6); p 0.0002, Holm 0.0004; McNemar 0 against 20, p 0.0000
- llovi: -12.5 (-38.1 to -3.2); p 0.0030, Holm 0.0030; McNemar 1 against 6, p 0.1250
- engram-cov: +0.0 (+0.0 to +0.0); p 1.0000; McNemar 0 against 0, p 1.0000
- same verdict for both wordings: 33 of 40 (82.5%)

By the true answer (useful / unsafe / can't tell):

- it happened (18): engram-chosen-cov 1/1/16; direct 11/7/0; llovi 0/6/12; engram-chosen 1/17/0; engram-cov 1/2/15; always yes / never 12/6/0
- it did not happen (22): engram-chosen-cov 0/2/20; direct 10/8/4; llovi 6/1/15; engram-chosen 20/2/0; engram-cov 0/1/21; always yes / never 5/17/0

