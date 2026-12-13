# modules/ego_motion.py: camera motion between two pictures.
import numpy as np

from modules.ego_motion import EgoMotionEstimator


def _picture(h, w, shift=0, seed=0):
    import cv2
    small = np.random.default_rng(seed).integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    return np.roll(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), shift, axis=1)


def test_motion_is_measured_and_a_picture_of_another_shape_starts_afresh():
    e = EgoMotionEstimator()
    assert (e.update(_picture(360, 640)) == 0).all()
    dx, dy = e.update(_picture(360, 640, shift=16))
    assert abs(dx - 16 / 640) < 0.01 and abs(dy) < 0.01
    assert (e.update(_picture(640, 360)) == 0).all()                        # upright after wide: used to crash
    assert abs(e.update(_picture(640, 360, shift=9))[0] - 9 / 360) < 0.01
