import dim_tests

for _name in dir(dim_tests):
    if _name.startswith("test_") and callable(getattr(dim_tests, _name)):
        globals()[_name] = getattr(dim_tests, _name)
