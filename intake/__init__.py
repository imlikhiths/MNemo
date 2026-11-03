# intake/: ENGRAM's box — WHEN does the wearer drink or eat?
#
#   chest camera → hands (MediaPipe) + objects (YOLOv8n, COCO)          small pretrained helpers
#               → features.py: the HOI-TCN features + what is near the hand (container / food / utensil)
#               → model.py: our HOI-TCN, trained by us, per frame P(drink), P(eat)
#               → events.py: drinking / eating moments with start and end times
#               → the intake log + alerts ("no drink for 3 hours")
#
# Inside the box: one person wearing the camera; drinking from a cup / glass / bottle; eating.
# Outside the box: how much was drunk or eaten, what the drink or food is, other people, other actions.
# Training data: Charades-Ego first-person home videos (charades.py), people split so the test people are unseen.
