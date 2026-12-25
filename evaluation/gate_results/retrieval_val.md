# Diary retrieval recall (SE4)

Positive questions (`truth == 'yes'` with annotated events, no camera-off gaps). Hit@K = at least one of the top-K retrieved lines in the asked period overlaps a true event (±2 s).

| Recordings | System | Search | questions | R@5 | R@10 | R@20 | R@40 |
|---|---|---|---|--- | --- | --- | ---|
| homes (Charades-Ego) | captions | hybrid | 83 | 60/83 (72.3%) | 72/83 (86.7%) | 74/83 (89.2%) | 79/83 (95.2%) |
| homes (Charades-Ego) | captions | keyword | 83 | 34/83 (41.0%) | 41/83 (49.4%) | 43/83 (51.8%) | 44/83 (53.0%) |
| homes (Charades-Ego) | engram-chosen | hybrid | 83 | 65/83 (78.3%) | 71/83 (85.5%) | 78/83 (94.0%) | 79/83 (95.2%) |
| homes (Charades-Ego) | engram-chosen | keyword | 83 | 40/83 (48.2%) | 42/83 (50.6%) | 45/83 (54.2%) | 45/83 (54.2%) |
| homes (Charades-Ego) | states | hybrid | 83 | 63/83 (75.9%) | 70/83 (84.3%) | 75/83 (90.4%) | 81/83 (97.6%) |
| homes (Charades-Ego) | states | keyword | 83 | 38/83 (45.8%) | 44/83 (53.0%) | 46/83 (55.4%) | 47/83 (56.6%) |
| kitchen sessions | captions | hybrid | 75 | 31/75 (41.3%) | 38/75 (50.7%) | 45/75 (60.0%) | 58/75 (77.3%) |
| kitchen sessions | captions | keyword | 75 | 25/75 (33.3%) | 33/75 (44.0%) | 39/75 (52.0%) | 44/75 (58.7%) |
| kitchen sessions | engram-chosen | hybrid | 75 | 17/75 (22.7%) | 31/75 (41.3%) | 37/75 (49.3%) | 45/75 (60.0%) |
| kitchen sessions | engram-chosen | keyword | 75 | 18/75 (24.0%) | 23/75 (30.7%) | 28/75 (37.3%) | 31/75 (41.3%) |
| kitchen sessions | states | hybrid | 75 | 29/75 (38.7%) | 34/75 (45.3%) | 43/75 (57.3%) | 55/75 (73.3%) |
| kitchen sessions | states | keyword | 75 | 27/75 (36.0%) | 28/75 (37.3%) | 36/75 (48.0%) | 41/75 (54.7%) |

Note: answer accuracy with 10/20/40/60/all retrieved rows requires GPU answering runs and is not computed here.
