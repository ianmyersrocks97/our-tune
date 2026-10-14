import numpy as np
from demo import synth, measure, SR
from ourtune import tune, scale_pcs


def test_hard_tune_within_10_cents():
    pcs = scale_pcs("C", "major")
    x, _ = synth([(60.35, .6), (63.7, .6), (67.25, .6), (68.6, .6)])
    y, notes, _, _ = tune(x, SR, "C", "major", speed=0, vibrato=0)
    before, after = measure(x, pcs), measure(y, pcs)
    assert len(notes) >= 4
    assert np.percentile(after, 90) <= 10, (np.percentile(after, 90), after.mean())  # p90 skips glide frames
    assert np.median(after) <= 5 and after.mean() < before.mean()
