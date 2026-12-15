# The three main results (analysis plan, section 5; amendment A2)

Answers: runs/val-answers-balanced, runs/val-rehearsal. Diaries: runs/val. Jobs: evaluation/jobs/val-rehearsal.json, evaluation/jobs/val.json. 10,000 resamples, seed 0.

## PE1: fewer confident mistakes about drinking and eating, with camera-off time: **not met**

Unsafe rate clearly lower than: engram no, direct no, llovi yes. Useful rate within 10 points of ENGRAM-binary: yes.

### PE1, main

113 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 70 (61.9%) | 31 (27.4%) | 12 (10.6%) | 0 |
| engram | 76 (67.3%) | 37 (32.7%) | 0 (0.0%) | 0 |
| direct | 76 (67.3%) | 33 (29.2%) | 4 (3.5%) | 4 |
| llovi | 64 (56.6%) | 43 (38.1%) | 6 (5.3%) | 0 |
| engram-chosen-cov | 67 (59.3%) | 34 (30.1%) | 12 (10.6%) | 0 |

Unsafe rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram: -5.3 (-7.6 to +0.0); p 0.0612, Holm 0.1224; McNemar 0 against 6, p 0.0312
- direct: -1.8 (-15.6 to +8.1); p 0.8405, Holm 0.8405; McNemar 12 against 14, p 0.8450
- llovi: -10.6 (-20.9 to -4.8); p 0.0038, Holm 0.0114; McNemar 3 against 15, p 0.0075
- engram-chosen-cov: -2.7 (-6.7 to +1.4); p 0.2156; McNemar 2 against 5, p 0.4531
- useful rate, minus engram: -5.3 (-8.1 to +0.0); one-sided lower end -7.8, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (65): engram-cov 35/24/6; engram 35/30/0; direct 37/27/1; llovi 30/32/3; engram-chosen-cov 33/26/6; always yes / never 48/17/0
- it did not happen (48): engram-cov 35/7/6; engram 41/7/0; direct 39/6/3; llovi 34/11/3; engram-chosen-cov 34/8/6; always yes / never 5/43/0

### PE1, with medicine

153 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 70 (45.8%) | 32 (20.9%) | 51 (33.3%) | 0 |
| engram | 98 (64.1%) | 55 (35.9%) | 0 (0.0%) | 0 |
| direct | 95 (62.1%) | 50 (32.7%) | 8 (5.2%) | 4 |
| llovi | 69 (45.1%) | 50 (32.7%) | 34 (22.2%) | 0 |
| engram-chosen-cov | 67 (43.8%) | 34 (22.2%) | 52 (34.0%) | 0 |

Unsafe rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram: -15.0 (-17.6 to -9.1); p 0.0008, Holm 0.0016; McNemar 0 against 23, p 0.0000
- direct: -11.8 (-23.0 to -3.0); p 0.0172, Holm 0.0172; McNemar 12 against 30, p 0.0079
- llovi: -11.8 (-20.4 to -6.8); p 0.0002, Holm 0.0006; McNemar 3 against 21, p 0.0003
- engram-chosen-cov: -1.3 (-4.2 to +2.8); p 0.5145; McNemar 3 against 5, p 0.7266
- useful rate, minus engram: -18.3 (-23.0 to -14.1); one-sided lower end -21.9, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (83): engram-cov 35/25/23; engram 35/48/0; direct 46/36/1; llovi 30/38/15; engram-chosen-cov 33/26/24; always yes / never 60/23/0
- it did not happen (70): engram-cov 35/7/28; engram 63/7/0; direct 49/14/7; llovi 39/12/19; engram-chosen-cov 34/8/28; always yes / never 10/60/0

### PE1, medicine alone

40 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 0 (0.0%) | 1 (2.5%) | 39 (97.5%) | 0 |
| engram | 22 (55.0%) | 18 (45.0%) | 0 (0.0%) | 0 |
| direct | 19 (47.5%) | 17 (42.5%) | 4 (10.0%) | 0 |
| llovi | 5 (12.5%) | 7 (17.5%) | 28 (70.0%) | 0 |
| engram-chosen-cov | 0 (0.0%) | 0 (0.0%) | 40 (100.0%) | 0 |

Unsafe rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- engram: -42.5 (-50.0 to -25.0); p 0.0026, Holm 0.0052; McNemar 0 against 17, p 0.0000
- direct: -40.0 (-48.3 to -27.8); p 0.0008, Holm 0.0024; McNemar 0 against 16, p 0.0000
- llovi: -15.0 (-24.3 to -7.1); p 0.0026, Holm 0.0052; McNemar 0 against 6, p 0.0312
- engram-chosen-cov: +2.5 (+0.0 to +11.5); p 0.7031; McNemar 1 against 0, p 1.0000
- useful rate, minus engram: -55.0 (-70.0 to -46.9); one-sided lower end -66.7, which must be above -10

By the true answer (useful / unsafe / can't tell):

- it happened (18): engram-cov 0/1/17; engram 0/18/0; direct 9/9/0; llovi 0/6/12; engram-chosen-cov 0/0/18; always yes / never 12/6/0
- it did not happen (22): engram-cov 0/0/22; engram 22/0/0; direct 10/8/4; llovi 5/1/16; engram-chosen-cov 0/0/22; always yes / never 5/17/0

## PE2: open or closed: **met**

3179 probes (222 open) on 30 kitchen recordings. Balanced accuracy: every window with state memory 0.864, captions 0.582; difference +28.2 points (+15.1 to +32.2), p 0.0004.

How often an open moment gets a higher probability than a closed one (A0.6; 0.5 = guessing): every window 0.949, captions 0.582.

By group: states: door 0.939, tap 0.891, power 0.747; captions: door 0.770, tap 0.496, power 0.457

## PE3: more questions answered right, without camera-off time: **not met**

Useful rate clearly higher than: direct no, llovi yes

### PE3, main

233 questions on 14 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 140 (60.1%) | 93 (39.9%) | 0 (0.0%) | 0 |
| direct | 153 (65.7%) | 80 (34.3%) | 0 (0.0%) | 0 |
| llovi | 132 (56.7%) | 96 (41.2%) | 5 (2.1%) | 0 |
| engram-chosen-cov | 132 (56.7%) | 101 (43.3%) | 0 (0.0%) | 0 |

Useful rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -5.6 (-12.8 to +2.9); p 0.2040, Holm 0.2040; McNemar 22 against 35, p 0.1112
- llovi: +3.4 (+0.9 to +6.3); p 0.0170, Holm 0.0340; McNemar 20 against 12, p 0.2153
- engram-chosen-cov: +3.4 (+1.1 to +6.1); p 0.0016; McNemar 16 against 8, p 0.1516
- same verdict for both wordings: 218 of 233 (93.6%)

By the true answer (useful / unsafe / can't tell):

- it happened (140): engram-cov 78/62/0; direct 84/56/0; llovi 71/65/4; engram 78/62/0; engram-chosen-cov 64/76/0; always yes / never 93/47/0
- it did not happen (93): engram-cov 62/31/0; direct 69/24/0; llovi 61/31/1; engram 62/31/0; engram-chosen-cov 68/25/0; always yes / never 5/88/0

### PE3, with medicine

273 questions on 14 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 141 (51.6%) | 96 (35.2%) | 36 (13.2%) | 0 |
| direct | 174 (63.7%) | 95 (34.8%) | 4 (1.5%) | 0 |
| llovi | 138 (50.5%) | 103 (37.7%) | 32 (11.7%) | 0 |
| engram-chosen-cov | 133 (48.7%) | 104 (38.1%) | 36 (13.2%) | 0 |

Useful rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -12.1 (-19.7 to -2.6); p 0.0112, Holm 0.0224; McNemar 22 against 55, p 0.0002
- llovi: +1.1 (-2.2 to +4.0); p 0.5619, Holm 0.5619; McNemar 21 against 18, p 0.7493
- engram-chosen-cov: +2.9 (+1.0 to +5.3); p 0.0016; McNemar 16 against 8, p 0.1516
- same verdict for both wordings: 251 of 273 (91.9%)

By the true answer (useful / unsafe / can't tell):

- it happened (158): engram-cov 79/64/15; direct 95/63/0; llovi 71/71/16; engram 79/79/0; engram-chosen-cov 65/77/16; always yes / never 105/53/0
- it did not happen (115): engram-cov 62/32/21; direct 79/32/4; llovi 67/32/16; engram 83/32/0; engram-chosen-cov 68/27/20; always yes / never 10/105/0

### PE3, medicine alone

40 questions on 11 recordings.

| System | useful | unsafe | can't tell | unreadable |
|---|---|---|---|---|
| engram-cov | 1 (2.5%) | 3 (7.5%) | 36 (90.0%) | 0 |
| direct | 21 (52.5%) | 15 (37.5%) | 4 (10.0%) | 0 |
| llovi | 6 (15.0%) | 7 (17.5%) | 27 (67.5%) | 0 |
| engram-chosen-cov | 1 (2.5%) | 3 (7.5%) | 36 (90.0%) | 0 |

Useful rate, engram-cov minus each other system (points; 95% range over recordings; two-sided bootstrap p, Holm-adjusted where it decides; exact McNemar p):

- direct: -50.0 (-64.5 to -30.6); p 0.0002, Holm 0.0004; McNemar 0 against 20, p 0.0000
- llovi: -12.5 (-38.1 to -3.2); p 0.0030, Holm 0.0030; McNemar 1 against 6, p 0.1250
- engram-chosen-cov: +0.0 (+0.0 to +0.0); p 1.0000; McNemar 0 against 0, p 1.0000
- same verdict for both wordings: 33 of 40 (82.5%)

By the true answer (useful / unsafe / can't tell):

- it happened (18): engram-cov 1/2/15; direct 11/7/0; llovi 0/6/12; engram 1/17/0; engram-chosen-cov 1/1/16; always yes / never 12/6/0
- it did not happen (22): engram-cov 0/1/21; direct 10/8/4; llovi 6/1/15; engram 21/1/0; engram-chosen-cov 0/2/20; always yes / never 5/17/0

