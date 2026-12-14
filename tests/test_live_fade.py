from fip.live import step_alpha


def test_step_alpha_ramps_smoothly_and_clamps():
    a = 0.0
    for _ in range(4):
        a = step_alpha(a, True, 0.02, fade_in=0.08, fade_out=0.25)
    assert abs(a - 1.0) < 1e-6
    assert step_alpha(a, True, 0.05) == 1.0

    # Brief dropout fades softly rather than snapping to 0
    a = step_alpha(1.0, False, 0.05, fade_in=0.08, fade_out=0.25)
    assert 0.75 < a < 0.85

    # Long dropout reaches 0 cleanly
    for _ in range(20):
        a = step_alpha(a, False, 0.02, fade_in=0.08, fade_out=0.25)
    assert a == 0.0
