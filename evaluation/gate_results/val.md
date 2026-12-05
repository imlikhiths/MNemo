## Validation run: ways of describing

Found / labelled (luck level). Found means the same action on the same thing at most 2 s away.

| Diary writer | recordings | actions | changes | medicine | drink | eat | lines per hour | VLM s per video s |
|---|---|---|---|---|---|---|---|---|
| states | 44 of 44 | 567/1793 (105) | 190/399 (38) | 1/22 (2) | 24/74 (5) | 36/105 (12) | 1736 | 0.784 |
| states, without the old state memory's lines | 44 of 44 | 506/1793 (85) | 129/399 (19) | 1/22 (2) | 24/74 (5) | 36/105 (12) | 1445 | 0.784 |
| captions | 44 of 44 | 434/1793 (69) | 110/399 (15) | 1/22 (2) | 24/74 (5) | 24/105 (9) | 1192 | 0.563 |
| states-2b | 44 of 44 | 168/1793 (34) | 111/399 (25) | 4/22 (1) | 9/74 (2) | 6/105 (2) | 945 | 0.341 |
| states-2b, without the old state memory's lines | 44 of 44 | 150/1793 (31) | 93/399 (22) | 4/22 (1) | 9/74 (2) | 6/105 (2) | 825 | 0.341 |
| states-4-frames | 44 of 44 | 412/1793 (87) | 151/399 (29) | 0/22 (0) | 20/74 (5) | 28/105 (10) | 1440 | 0.495 |
| states-4-frames, without the old state memory's lines | 44 of 44 | 347/1793 (69) | 86/399 (10) | 0/22 (0) | 20/74 (5) | 28/105 (10) | 1145 | 0.495 |
| states-check | 3 of 44 | 449/1307 (50) | 157/293 (24) | 0/0 (0) | 0/0 (0) | 0/0 (0) | 2355 | 1.144 |
| states-check, without the old state memory's lines | 3 of 44 | 397/1307 (36) | 105/293 (9) | 0/0 (0) | 0/0 (0) | 0/0 (0) | 1945 | 1.144 |

### Found above luck, compared with "states" on the same recordings (95% range)

| Diary writer | kitchen actions | open/close/on/off | medicine, drinking, eating |
|---|---|---|---|
| states | 462 | 152 | 42 |
| states, without the old state memory's lines | 421: -41 (-90 to -6) | 110: -41 (-90 to -6) | 42: +0 (+0 to +0) |
| captions | 365: -97 (-206 to -20) | 95: -57 (-129 to -8) | 33: -8 (-19 to +0) |
| states-2b | 134: -328 (-686 to -59) | 86: -66 (-137 to -13) | 14: -28 (-52 to -8) |
| states-2b, without the old state memory's lines | 119: -343 (-711 to -64) | 71: -81 (-164 to -18) | 14: -28 (-52 to -8) |
| states-4-frames | 325: -137 (-279 to -28) | 122: -30 (-62 to -4) | 33: -9 (-21 to +3) |
| states-4-frames, without the old state memory's lines | 278: -184 (-373 to -41) | 76: -76 (-159 to -17) | 33: -9 (-21 to +3) |
| states-check | 399: +19 (-16 to +48) | 133: +16 (-6 to +30) | - |
| states-check, without the old state memory's lines | 361: -18 (-40 to +4) | 96: -21 (-58 to +3) | - |
