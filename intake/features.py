# intake/features.py
# Per-frame features for the intake model: the 105 HOI-TCN features (modules/features.py: hands, the object
# nearest a hand, camera motion) + 5 numbers saying WHAT KIND of thing is there, from the COCO class names:
#   [105] the object nearest a hand is a drink container (cup, bottle, wine glass)
#   [106] ... is food
#   [107] ... is a utensil or bowl
#   [108] a drink container is anywhere in view
#   [109] food is anywhere in view
# The object's identity matters here (unlike pick-up / put-down): a cup at the mouth is drinking, a sandwich is
# eating. A NEW cup or snack still works: the classes are generic (COCO), nothing is trained per brand.

import numpy as np

import config as C
from modules.features import FEATURE_DIM as BASE_DIM, GROUPS as BASE_GROUPS, FeatureExtractor
from modules.types import FrameObs

KIND_DIM = 5
FEATURE_DIM = BASE_DIM + KIND_DIM                       # 110
GROUPS = {"hands": BASE_GROUPS["hands"],
          "object": slice(BASE_GROUPS["object"].start, BASE_GROUPS["object"].stop),
          "ego": BASE_GROUPS["ego"],
          "kind": slice(BASE_DIM, FEATURE_DIM)}


def kind_of(name: str | None) -> str | None:
    if name in C.INTAKE_CONTAINERS:
        return "container"
    if name in C.INTAKE_FOOD:
        return "food"
    if name in C.INTAKE_UTENSILS:
        return "utensil"
    return None


class IntakeFeatures:
    """Stateful like FeatureExtractor (velocities): call reset() between videos."""

    def __init__(self):
        self.base = FeatureExtractor()

    def reset(self):
        self.base.reset()

    def __call__(self, obs: FrameObs) -> np.ndarray:
        f = np.zeros(FEATURE_DIM, np.float32)
        f[:BASE_DIM] = self.base(obs)
        near = kind_of(self.base.focus_obj) if obs.detections else None
        f[BASE_DIM + 0] = near == "container"
        f[BASE_DIM + 1] = near == "food"
        f[BASE_DIM + 2] = near == "utensil"
        kinds = {kind_of(d.obj) for d in obs.detections}
        f[BASE_DIM + 3] = "container" in kinds
        f[BASE_DIM + 4] = "food" in kinds
        return f
