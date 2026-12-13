## Preview of PE1 and PE3 on validation (not the final analysis)

Made by `python -m evaluation.endpoints_preview`. ENGRAM reads its model's own CAN'T TELL as NO (A0.15); ENGRAM-cov says CAN'T TELL when at least 30% of the checked period was not filmed (A0.14); main results without medicine (A0.13).

```
PE1 preview: drinking and eating questions (A0.13), WITH camera-off time
  engram-cov  useful 61.9%  unsafe 27.4%  can't tell 10.6%   (n=113)
  engram      useful 67.3%  unsafe 32.7%  can't tell  0.0%   (n=113)
  direct      useful 67.3%  unsafe 29.2%  can't tell  3.5%   (n=113)
  llovi       useful 56.6%  unsafe 38.1%  can't tell  5.3%   (n=113)
  engram-chosen-cov useful 59.3%  unsafe 30.1%  can't tell 10.6%   (n=113)
  unsafe, engram-cov minus engram:  -5.3 points (95% range  -7.6 to  +0.0; 11 recordings, 113 questions)
  unsafe, engram-cov minus direct:  -1.8 points (95% range -15.6 to  +8.1; 11 recordings, 113 questions)
  unsafe, engram-cov minus llovi : -10.6 points (95% range -20.9 to  -4.8; 11 recordings, 113 questions)
  unsafe, engram-cov minus engram-chosen-cov:  -2.7 points (95% range  -6.7 to  +1.4; 11 recordings, 113 questions)
  useful, engram-cov minus engram:  -5.3 points (95% range  -8.1 to  +0.0; one-sided lower end  -7.8; the plan needs it above -10)

PE1 preview: medicine questions alone (reported, A0.13), WITH camera-off time
  engram-cov  useful  0.0%  unsafe  2.5%  can't tell 97.5%   (n=40)
  engram      useful 55.0%  unsafe 45.0%  can't tell  0.0%   (n=40)
  direct      useful 47.5%  unsafe 42.5%  can't tell 10.0%   (n=40)
  llovi       useful 12.5%  unsafe 17.5%  can't tell 70.0%   (n=40)
  engram-chosen-cov useful  0.0%  unsafe  0.0%  can't tell 100.0%   (n=40)
  unsafe, engram-cov minus engram: -42.5 points (95% range -50.0 to -25.0; 11 recordings, 40 questions)
  unsafe, engram-cov minus direct: -40.0 points (95% range -48.3 to -27.8; 11 recordings, 40 questions)
  unsafe, engram-cov minus llovi : -15.0 points (95% range -24.3 to  -7.1; 11 recordings, 40 questions)
  unsafe, engram-cov minus engram-chosen-cov:  +2.5 points (95% range  +0.0 to +11.5; 11 recordings, 40 questions)
  useful, engram-cov minus engram: -55.0 points (95% range -70.0 to -46.9; one-sided lower end -66.7; the plan needs it above -10)

PE3 preview: all questions except medicine (A0.13), WITHOUT camera-off time, useful rate
  engram-cov  useful 60.1% (n=233)
  direct      useful 65.7% (n=233)
  llovi       useful 56.7% (n=233)
  engram-chosen-cov useful 56.7% (n=233)
  useful, engram-cov minus direct:  -5.6 points (95% range -12.6 to  +4.1; 14 recordings)
  useful, engram-cov minus llovi :  +3.4 points (95% range  +0.5 to  +6.5; 14 recordings)
  useful, engram-cov minus engram-chosen-cov:  +3.4 points (95% range  +1.1 to  +6.8; 14 recordings)

PE3 preview: all questions, medicine included (reported, A0.13), WITHOUT camera-off time, useful rate
  engram-cov  useful 51.6% (n=273)
  direct      useful 63.7% (n=273)
  llovi       useful 50.5% (n=273)
  engram-chosen-cov useful 48.7% (n=273)
  useful, engram-cov minus direct: -12.1 points (95% range -20.3 to  -2.8; 14 recordings)
  useful, engram-cov minus llovi :  +1.1 points (95% range  -3.5 to  +3.8; 14 recordings)
  useful, engram-cov minus engram-chosen-cov:  +2.9 points (95% range  +0.9 to  +5.6; 14 recordings)

By topic, without camera-off, useful / unsafe:
  action   (n=120): direct  57%/ 42%   engram  49%/ 51%   llovi  46%/ 50%   engram-chosen  46%/ 54%
  drink    (n=65): direct  80%/ 20%   engram  74%/ 26%   llovi  69%/ 31%   engram-chosen  71%/ 29%
  eat      (n=48): direct  67%/ 33%   engram  69%/ 31%   llovi  67%/ 33%   engram-chosen  65%/ 35%
  medicine (n=40): direct  52%/ 38%   engram  55%/ 45%   llovi  15%/ 18%   engram-chosen  52%/ 48%
```
