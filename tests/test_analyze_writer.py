# The A0.8 rule (evaluation/analyze.py, stage "writer"): our own diary writer replaces the original Qwen only if all four
# conditions hold, with the borders exactly as the plan words them.
from evaluation.analyze import keep_rule, readable

g = lambda low, high: {"gain": (low + high) / 2, "low": low, "high": high, "recordings": 3}
GOOD = dict(kitchen=g(1, 30), intake=g(-5, 5), state_loss=0.0, readable_share=1.0)


def met(**change):
    return list(keep_rule(**(GOOD | change)).values())


def test_all_four_met():
    assert met() == [True, True, True, True]


def test_kitchen_needs_the_low_end_above_zero():
    assert met(kitchen=g(0, 30))[0] is False                        # "above 0": exactly 0 is not enough
    assert met(kitchen=g(0.5, 30))[0] is True
    assert met(kitchen=None)[0] is False                            # nothing to compare is not a gain


def test_drinking_and_eating_need_the_high_end_not_below_zero():
    assert met(intake=g(-9, 0))[1] is True                          # "not below 0": exactly 0 is fine
    assert met(intake=g(-9, -0.5))[1] is False
    assert met(intake=None)[1] is False


def test_state_memory_may_lose_at_most_three_hundredths():
    assert met(state_loss=0.863 - 0.833)[2] is True                 # exactly 0.03, despite float rounding
    assert met(state_loss=0.031)[2] is False
    assert met(state_loss=-0.05)[2] is True                         # better is fine
    assert met(state_loss=None)[2] is False


def test_at_least_98_percent_readable():
    assert met(readable_share=0.98)[3] is True
    assert met(readable_share=0.9799)[3] is False


def test_readable_is_the_teacher_pass_test():
    assert readable("PLACE: kitchen\nSTATE: fridge = open\nDID: opens | fridge | ->")
    assert readable("DID: takes | cup | counter")
    assert readable("STATE: tap = on")
    assert not readable("")
    assert not readable(None)
    assert not readable("I see a kitchen with a fridge.")            # no line of the diary's format
