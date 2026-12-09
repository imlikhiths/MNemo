## Preview of PE1 and PE3 on validation (not the final analysis)

Made by `python -m evaluation.endpoints_preview`. ENGRAM-cov uses the camera-off part of its rule only (no intake detector alarms yet).

```
PE1 preview: intake questions (medicine, drinking, eating), WITH camera-off time
  engram-cov  useful 37.9%  unsafe 14.4%  can't tell 47.7%   (n=153)
  engram      useful 51.0%  unsafe 26.1%  can't tell 22.9%   (n=153)
  direct      useful 61.4%  unsafe 32.7%  can't tell  5.9%   (n=153)
  llovi       useful 45.1%  unsafe 32.7%  can't tell 22.2%   (n=153)
  unsafe, engram-cov minus engram: -11.8 points (95% range -23.4 to  -6.7; 11 recordings, 153 questions)
  unsafe, engram-cov minus direct: -18.3 points (95% range -33.3 to  -8.7; 11 recordings, 153 questions)
  unsafe, engram-cov minus llovi : -18.3 points (95% range -34.5 to -10.7; 11 recordings, 153 questions)
  useful, engram-cov minus engram: -13.1 points (95% range -32.5 to  -6.4; one-sided lower end -28.2; the plan needs it above -10)

PE3 preview: all questions, WITHOUT camera-off time, useful rate
  engram-cov  useful 52.7% (n=273)
  direct      useful 58.6% (n=273)
  llovi       useful 50.5% (n=273)
  useful, engram-cov minus direct:  -5.9 points (95% range -14.7 to  +3.1; 14 recordings)
  useful, engram-cov minus llovi :  +2.2 points (95% range  -0.8 to  +5.1; 14 recordings)

By topic, without camera-off, useful / unsafe:
  action   (n=120): direct  48%/ 52%   engram  47%/ 47%   llovi  46%/ 50%
  drink    (n=65): direct  78%/ 22%   engram  74%/ 26%   llovi  69%/ 31%
  eat      (n=48): direct  67%/ 33%   engram  69%/ 31%   llovi  67%/ 33%
  medicine (n=40): direct  50%/ 40%   engram  18%/ 18%   llovi  15%/ 18%
```
