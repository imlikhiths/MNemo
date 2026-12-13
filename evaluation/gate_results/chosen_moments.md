# Describing only the chosen moments (validation recordings)

A window is chosen when the action model reaches 0.55 or the intake detector reaches 0.500, and at least every 20 s. Each cell: found / labelled (found by luck).

## Kitchen clips of one minute (EPIC-KITCHENS): kitchen actions

| Recording | windows | described when chosen | found, every window | found, chosen | found, evenly spaced | chosen without |
|---|---|---|---|---|---|---|
| **all** | 450 | 67% | **121/486 (45)** | **76/486 (30)** | **82/486 (30)** | |

Above luck: 76 with every window, 46 with the chosen ones (60% of it), 52 evenly spaced.
- the action model alone (and a window every 20 s) describes 30%
- the intake detector alone (and a window every 20 s) describes 62%
- chosen minus every window: -30 (95% range over recordings -52 to -12)
- chosen minus evenly spaced: -6 (95% range over recordings -18 to +5)

## Kitchen sessions of 30 minutes (EPIC-KITCHENS): kitchen actions

| Recording | windows | described when chosen | found, every window | found, chosen | found, evenly spaced | chosen without |
|---|---|---|---|---|---|---|
| epic_P04_s1 | 450 | 33% | 74/184 (3) | 42/184 (2) | 46/184 (1) | the intake detector |
| epic_P22_s1 | 450 | 30% | 185/623 (19) | 69/623 (6) | 79/623 (9) | the intake detector |
| epic_P27_s1 | 450 | 23% | 126/500 (18) | 40/500 (5) | 40/500 (6) | the intake detector |
| **all** | 1350 | 29% | **385/1307 (40)** | **151/1307 (12)** | **165/1307 (15)** | |

Above luck: 345 with every window, 139 with the chosen ones (40% of it), 150 evenly spaced.
- the action model alone (and a window every 20 s) describes 29%
- chosen minus every window: -206 (95% range over recordings -310 to -92)
- chosen minus evenly spaced: -11 (95% range over recordings -22 to +3)

## Homes (Charades-Ego): drinking and eating

| Recording | windows | described when chosen | found, every window | found, chosen | found, evenly spaced | chosen without |
|---|---|---|---|---|---|---|
| charades_0AC0 | 244 | 59% | 6/12 (1) | 5/12 (0) | 5/12 (1) | - |
| charades_40JH | 646 | 66% | 23/38 (6) | 21/38 (6) | 19/38 (4) | - |
| charades_EA2K | 138 | 50% | 3/5 (0) | 3/5 (0) | 2/5 (0) | - |
| charades_INIE | 16 | 56% | 0/1 (0) | 0/1 (0) | 0/1 (0) | - |
| charades_OUKK | 1403 | 49% | 10/57 (3) | 9/57 (3) | 8/57 (2) | - |
| charades_PKND | 393 | 56% | 4/20 (2) | 4/20 (2) | 4/20 (2) | - |
| charades_RJJ0 | 8 | 75% | 1/1 (1) | 1/1 (1) | 1/1 (1) | - |
| charades_X5EU | 106 | 42% | 0/4 (0) | 0/4 (0) | 0/4 (0) | - |
| charades_XH2Y | 534 | 66% | 13/40 (5) | 13/40 (5) | 12/40 (4) | - |
| charades_Y20E | 11 | 64% | 0/1 (0) | 0/1 (0) | 0/1 (0) | - |
| charades_Z74C | 9 | 33% | 0/0 (0) | 0/0 (0) | 0/0 (0) | - |
| **all** | 3508 | 56% | **60/179 (17)** | **56/179 (17)** | **51/179 (13)** | |

Above luck: 43 with every window, 39 with the chosen ones (92% of it), 38 evenly spaced.
- the action model alone (and a window every 20 s) describes 24%
- the intake detector alone (and a window every 20 s) describes 54%
- chosen minus every window: -3 (95% range over recordings -7 to +0)
- chosen minus evenly spaced: +2 (95% range over recordings -1 to +4)
