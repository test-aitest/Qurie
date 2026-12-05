from qurie.learn import cloud


def test_the_cloud_box_asks_pypi_for_the_public_version_of_each_package(monkeypatch):
    versions = {"torch": "2.15.0+cpu", "numpy": "2.4.1"}
    monkeypatch.setattr(cloud.importlib.metadata, "version", versions.__getitem__)
    assert cloud._pinned("torch") == "torch==2.15.0"
    assert cloud._pinned("numpy") == "numpy==2.4.1"
