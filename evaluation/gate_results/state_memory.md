## State memory on the validation run (each person left out in turn)

python -m evaluation.fit_state_memory --diaries <validation run> --system states, 2026-12-05. Balanced accuracy at each memory's threshold; ranking: how often an open moment gets a higher probability than a closed one (0.5 = guessing).

```
thresholds chosen on these probes: {'door': 0.002, 'tap': 0.045, 'power': 0.769}
probability memory                     door   {'open': 43, 'closed': 1759, 'balanced': 0.91, 'open_found': 0.93, 'closed_found': 0.89, 'ranking': 0.96}
probability memory                     tap    {'open': 113, 'closed': 766, 'balanced': 0.9, 'open_found': 0.96, 'closed_found': 0.85, 'ranking': 0.95}
probability memory                     power  {'open': 66, 'closed': 432, 'balanced': 0.75, 'open_found': 0.59, 'closed_found': 0.9, 'ranking': 0.74}
probability memory                     all    {'open': 222, 'closed': 2957, 'balanced': 0.86, 'open_found': 0.84, 'closed_found': 0.88, 'ranking': 0.93}
last report counts (the old memory)    door   {'open': 43, 'closed': 1759, 'balanced': 0.71, 'open_found': 0.51, 'closed_found': 0.92, 'ranking': 0.71}
last report counts (the old memory)    tap    {'open': 113, 'closed': 766, 'balanced': 0.7, 'open_found': 0.63, 'closed_found': 0.77, 'ranking': 0.7}
last report counts (the old memory)    power  {'open': 66, 'closed': 432, 'balanced': 0.49, 'open_found': 0.68, 'closed_found': 0.3, 'ranking': 0.49}
last report counts (the old memory)    all    {'open': 222, 'closed': 2957, 'balanced': 0.71, 'open_found': 0.62, 'closed_found': 0.79, 'ranking': 0.71}
last action line (captions)            door   {'open': 43, 'closed': 1759, 'balanced': 0.67, 'open_found': 0.44, 'closed_found': 0.9, 'ranking': 0.67}
last action line (captions)            tap    {'open': 113, 'closed': 766, 'balanced': 0.53, 'open_found': 0.48, 'closed_found': 0.59, 'ranking': 0.53}
last action line (captions)            power  {'open': 66, 'closed': 432, 'balanced': 0.56, 'open_found': 0.59, 'closed_found': 0.53, 'ranking': 0.56}
last action line (captions)            all    {'open': 222, 'closed': 2957, 'balanced': 0.64, 'open_found': 0.5, 'closed_found': 0.77, 'ranking': 0.64}
```
