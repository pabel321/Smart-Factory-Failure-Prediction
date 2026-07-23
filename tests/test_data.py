from predictive_maintenance.data import derive_failure_type, make_demo_dataset


def test_demo_dataset_has_targets():
    frame = make_demo_dataset(300, random_state=1)
    labels = derive_failure_type(frame)
    assert len(labels) == 300
    assert "No Failure" in set(labels)
    assert set(["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]).issubset(frame.columns)
