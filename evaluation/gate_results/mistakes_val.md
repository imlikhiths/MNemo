# Typical mistakes breakdown (S4)

Matched using `evaluation/found.py` rules (±2 s; EPIC verb+noun class or intake words). Note: raw recall without luck subtraction — use `val.md` / `final_analysis` for luck-corrected comparisons.

## engram-chosen

### Intake kinds

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| eat | 34 | 105 | 32.4% | 71 |
| drink | 22 | 74 | 29.7% | 52 |
| medicine | 0 | 22 | 0.0% | 22 |

### Kitchen verbs (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| take | 33 | 279 | 11.8% | 246 |
| put | 28 | 267 | 10.5% | 239 |
| wash | 29 | 142 | 20.4% | 113 |
| open | 30 | 134 | 22.4% | 104 |
| close | 7 | 82 | 8.5% | 75 |
| cut | 11 | 61 | 18.0% | 50 |
| turn-on | 10 | 49 | 20.4% | 39 |
| move | 0 | 39 | 0.0% | 39 |
| insert | 0 | 37 | 0.0% | 37 |
| pour | 6 | 30 | 20.0% | 24 |
| dry | 0 | 28 | 0.0% | 28 |
| mix | 4 | 28 | 14.3% | 24 |
| turn-off | 5 | 28 | 17.9% | 23 |
| throw | 0 | 14 | 0.0% | 14 |
| peel | 0 | 12 | 0.0% | 12 |

### Kitchen nouns (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| glass | 9 | 63 | 14.3% | 54 |
| tap | 15 | 61 | 24.6% | 46 |
| drawer | 13 | 55 | 23.6% | 42 |
| knife | 2 | 50 | 4.0% | 48 |
| cupboard | 10 | 49 | 20.4% | 39 |
| hob | 1 | 47 | 2.1% | 46 |
| lid | 1 | 44 | 2.3% | 43 |
| onion | 7 | 42 | 16.7% | 35 |
| courgette | 0 | 40 | 0.0% | 40 |
| bag | 2 | 38 | 5.3% | 36 |
| spoon | 4 | 38 | 10.5% | 34 |
| sponge | 5 | 37 | 13.5% | 32 |
| plate | 4 | 31 | 12.9% | 27 |
| bin | 0 | 30 | 0.0% | 30 |
| hand | 2 | 30 | 6.7% | 28 |

### Example missed moments

| Recording | Start (s) | True action | Diary wrote |
|---|---|---|---|
| epic_P04_s1 | 0.1 | take lid | picks up butter; puts down butter |
| epic_P04_s1 | 2.0 | put lid | picks up butter; puts down butter; opens fridge |
| epic_P04_s1 | 6.0 | put butter | opens fridge; picks up paper towel; puts down paper towel |
| epic_P04_s1 | 9.7 | take box | opens fridge; picks up paper towel; puts down paper towel |
| epic_P04_s1 | 15.2 | open box | picks up container; puts down container; stirs food in pan |
| epic_P04_s1 | 86.9 | close box | picks up container; puts down container |
| epic_P04_s1 | 91.8 | insert fridge | (nothing recorded) |
| epic_P04_s1 | 99.0 | open bin | picks up orange bottle; puts down orange bottle |
| epic_P04_s1 | 99.7 | insert bin | picks up orange bottle; puts down orange bottle |
| epic_P04_s1 | 101.9 | take spice | picks up orange bottle; puts down orange bottle |

## states

### Intake kinds

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| eat | 36 | 105 | 34.3% | 69 |
| drink | 24 | 74 | 32.4% | 50 |
| medicine | 1 | 22 | 4.5% | 21 |

### Kitchen verbs (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| take | 119 | 388 | 30.7% | 269 |
| put | 115 | 364 | 31.6% | 249 |
| open | 96 | 191 | 50.3% | 95 |
| wash | 77 | 185 | 41.6% | 108 |
| close | 39 | 115 | 33.9% | 76 |
| cut | 39 | 65 | 60.0% | 26 |
| turn-on | 32 | 57 | 56.1% | 25 |
| move | 0 | 54 | 0.0% | 54 |
| insert | 0 | 52 | 0.0% | 52 |
| pour | 18 | 39 | 46.2% | 21 |
| mix | 8 | 36 | 22.2% | 28 |
| turn-off | 23 | 36 | 63.9% | 13 |
| dry | 0 | 34 | 0.0% | 34 |
| remove | 0 | 17 | 0.0% | 17 |
| throw | 0 | 17 | 0.0% | 17 |

### Kitchen nouns (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| cupboard | 32 | 82 | 39.0% | 50 |
| drawer | 52 | 80 | 65.0% | 28 |
| glass | 24 | 76 | 31.6% | 52 |
| tap | 53 | 75 | 70.7% | 22 |
| spoon | 20 | 71 | 28.2% | 51 |
| lid | 12 | 69 | 17.4% | 57 |
| knife | 19 | 57 | 33.3% | 38 |
| onion | 21 | 49 | 42.9% | 28 |
| hob | 4 | 48 | 8.3% | 44 |
| container | 21 | 45 | 46.7% | 24 |
| courgette | 0 | 44 | 0.0% | 44 |
| bag | 8 | 43 | 18.6% | 35 |
| sponge | 15 | 42 | 35.7% | 27 |
| pan | 23 | 40 | 57.5% | 17 |
| plate | 20 | 38 | 52.6% | 18 |

### Example missed moments

| Recording | Start (s) | True action | Diary wrote |
|---|---|---|---|
| epic_P04_116_w403 | 0.0 | let-go spatula | picks up blue bowl; puts down blue bowl; picks up white bowl |
| epic_P04_116_w403 | 0.4 | take yoghurt | picks up blue bowl; puts down blue bowl; picks up white bowl |
| epic_P04_116_w403 | 1.1 | remove yoghurt | picks up blue bowl; puts down blue bowl; picks up white bowl |
| epic_P04_116_w403 | 3.0 | put lid | picks up blue bowl; puts down blue bowl; picks up white bowl |
| epic_P04_116_w403 | 3.6 | open drawer | picks up blue bowl; puts down blue bowl; picks up white bowl |
| epic_P04_116_w403 | 6.1 | take spoon | picks up bowl; puts down bowl; pours milk |
| epic_P04_116_w403 | 7.0 | close drawer | picks up bowl; puts down bowl; pours milk |
| epic_P04_116_w403 | 8.5 | scoop yoghurt | picks up bowl; puts down bowl; pours milk |
| epic_P04_116_w403 | 9.9 | insert yoghurt | picks up bowl; puts down bowl; pours milk |
| epic_P04_116_w403 | 11.5 | scoop yoghurt | pours milk; pours yogurt; stirs pot |

## captions

### Intake kinds

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| eat | 24 | 105 | 22.9% | 81 |
| drink | 24 | 74 | 32.4% | 50 |
| medicine | 1 | 22 | 4.5% | 21 |

### Kitchen verbs (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| take | 117 | 388 | 30.2% | 271 |
| put | 71 | 364 | 19.5% | 293 |
| open | 97 | 191 | 50.8% | 94 |
| wash | 71 | 185 | 38.4% | 114 |
| close | 9 | 115 | 7.8% | 106 |
| cut | 37 | 65 | 56.9% | 28 |
| turn-on | 4 | 57 | 7.0% | 53 |
| move | 0 | 54 | 0.0% | 54 |
| insert | 0 | 52 | 0.0% | 52 |
| pour | 18 | 39 | 46.2% | 21 |
| mix | 7 | 36 | 19.4% | 29 |
| turn-off | 0 | 36 | 0.0% | 36 |
| dry | 0 | 34 | 0.0% | 34 |
| remove | 0 | 17 | 0.0% | 17 |
| throw | 0 | 17 | 0.0% | 17 |

### Kitchen nouns (top 15 by frequency)

| Item | found | labelled | recall | missed |
|---|---|---|---|---|
| cupboard | 31 | 82 | 37.8% | 51 |
| drawer | 33 | 80 | 41.2% | 47 |
| glass | 20 | 76 | 26.3% | 56 |
| tap | 1 | 75 | 1.3% | 74 |
| spoon | 17 | 71 | 23.9% | 54 |
| lid | 7 | 69 | 10.1% | 62 |
| knife | 18 | 57 | 31.6% | 39 |
| onion | 17 | 49 | 34.7% | 32 |
| hob | 5 | 48 | 10.4% | 43 |
| container | 18 | 45 | 40.0% | 27 |
| courgette | 0 | 44 | 0.0% | 44 |
| bag | 10 | 43 | 23.3% | 33 |
| sponge | 7 | 42 | 16.7% | 35 |
| pan | 19 | 40 | 47.5% | 21 |
| plate | 15 | 38 | 39.5% | 23 |

### Example missed moments

| Recording | Start (s) | True action | Diary wrote |
|---|---|---|---|
| epic_P04_116_w403 | 0.0 | let-go spatula | picks up bowl; puts down bowl; picks up cup |
| epic_P04_116_w403 | 0.4 | take yoghurt | picks up bowl; puts down bowl; picks up cup |
| epic_P04_116_w403 | 1.1 | remove yoghurt | picks up bowl; puts down bowl; picks up cup |
| epic_P04_116_w403 | 3.0 | put lid | picks up bowl; puts down bowl; picks up cup |
| epic_P04_116_w403 | 3.6 | open drawer | picks up bowl; puts down bowl; picks up cup |
| epic_P04_116_w403 | 6.1 | take spoon | picks up bowl; pours can |
| epic_P04_116_w403 | 7.0 | close drawer | picks up bowl; pours can |
| epic_P04_116_w403 | 8.5 | scoop yoghurt | picks up bowl; pours can |
| epic_P04_116_w403 | 9.9 | insert yoghurt | picks up bowl; pours can; pours yogurt |
| epic_P04_116_w403 | 11.5 | scoop yoghurt | pours can; pours yogurt |
