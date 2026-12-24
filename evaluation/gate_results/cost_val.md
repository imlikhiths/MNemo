# Cost and waiting time (SE3)

GPU seconds per second of video on a T4, and the delay of each diary line if the video arrived live (one GPU, blocks of up to 8 windows; see evaluation/cost.py for the assumptions).

| Recordings | System | recordings | GPU s per video s | median delay | 95% delay | largest | over 60 s |
|---|---|---|---|---|---|---|---|
| homes (Charades-Ego) | captions | 11 | 0.59 | 33 s | 58 s | 81 s | 3% |
| homes (Charades-Ego) | engram-chosen | 11 | 0.44 | 32 s | 61 s | 98 s | 6% |
| homes (Charades-Ego) | states | 11 | 0.82 | 45 s | 751 s | 895 s | 41% |
| homes (Charades-Ego) | states-2b | 11 | 0.37 | 26 s | 47 s | 89 s | 2% |
| homes (Charades-Ego) | states-4-frames | 11 | 0.48 | 29 s | 47 s | 79 s | 0% |
| kitchen clips | captions | 30 | 0.54 | - | - | - | - |
| kitchen clips | states | 30 | 0.77 | - | - | - | - |
| kitchen clips | states-2b | 30 | 0.25 | - | - | - | - |
| kitchen clips | states-4-frames | 30 | 0.54 | - | - | - | - |
| kitchen sessions | captions | 3 | 0.50 | 29 s | 45 s | 53 s | 0% |
| kitchen sessions | engram-chosen | 3 | 0.20 | 23 s | 40 s | 59 s | 0% |
| kitchen sessions | states | 3 | 0.70 | 37 s | 61 s | 93 s | 6% |
| kitchen sessions | states-2b | 3 | 0.29 | 22 s | 42 s | 60 s | 0% |
| kitchen sessions | states-4-frames | 3 | 0.52 | 30 s | 50 s | 79 s | 2% |
| kitchen sessions | states-check | 3 | 1.14 | 93 s | 383 s | 503 s | 80% |
