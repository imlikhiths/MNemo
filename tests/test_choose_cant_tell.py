# evaluation/choose_cant_tell.py: the A9 choice (amendment A0.14).
from evaluation.choose_cant_tell import choose


def _r(share, unsafe, lowest):
    return {"share": share, "unsafe": unsafe, "useful_vs_binary": {"low_one_sided": lowest}}


def test_fewest_unsafe_among_those_within_10_points():
    rows = [_r(0.0, 0.18, -27.0), _r(0.2, 0.25, -9.2), _r(0.3, 0.27, -4.4), _r(None, 0.08, -50.0)]
    assert choose(rows)["share"] == 0.2                     # 0.0 and the alarms are safer but cost too much


def test_border_and_ties():
    assert choose([_r(0.1, 0.2, -10.0)]) is None            # exactly -10 is not above -10
    assert choose([_r(0.3, 0.25, -2.0), _r(0.4, 0.25, -1.0)])["share"] == 0.4   # tie: fewer CAN'T TELL
    assert choose([]) is None
