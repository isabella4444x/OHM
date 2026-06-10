def test_core_packages_import() -> None:
    import distill
    import retarget
    import rl

    assert distill is not None
    assert retarget is not None
    assert rl is not None

