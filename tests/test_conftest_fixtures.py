def test_raw_full_shape(raw_full):
    assert raw_full.shape == (27828, 50)


def test_wildfire_sample_size_and_positives(wildfire_sample):
    X, y = wildfire_sample
    assert len(X) == len(y) == 3000
    assert int(y.sum()) == 100
