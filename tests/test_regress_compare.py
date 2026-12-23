"""Unit tests for the masking and comparison functions of regress.py (no server)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import regress as R


def case(text="", data=None, **tables):
    return {"text": text, "data": data, **tables}


def test_ids_masked_in_text():
    a = "vector:123 lora:12 stack:7 artifact 214 CLT 192 (layers 5-6) stack #3 shared buffer #99 active LoRAs: [95] graph 193:"
    b = "vector:4 lora:1 stack:70 artifact 9 CLT 7 (layers 5-6) stack #31 shared buffer #5 active LoRAs: [73] graph 2:"
    assert R.mask_text(a) == R.mask_text(b)
    assert "layers 5-6" in R.mask_text(a)


def test_ids_masked_in_data():
    a = {"artifact": 5, "run_id": 1, "stack": [{"id": 6, "params": {"sae": 3, "buf": "shared buffer #12"}}],
         "artifacts": [1, 2], "diff": {"lora:31": 1.0}, "dir": "vector:5"}
    b = {"artifact": 50, "run_id": 10, "stack": [{"id": 60, "params": {"sae": 30, "buf": "shared buffer #3"}}],
         "artifacts": [10, 20], "diff": {"lora:73": 1.0}, "dir": "vector:50"}
    assert R.mask(a) == R.mask(b)
    assert R.compare_case(case(data=a), case(data=b)) == []
    assert R.mask({"layer": 14})["layer"] == 14


def test_one_percent_passes_ten_percent_fails():
    assert R.compare_case(case("KL = 2.00", {"kl": 2.0}), case("KL = 2.02", {"kl": 2.02})) == []
    d = R.compare_case(case("KL = 2.00", {"kl": 2.0}), case("KL = 2.20", {"kl": 2.2}))
    assert [x[0] for x in d] == ["text", "data.kl"]
    assert d[1][1:] == (2.0, 2.2)


def test_missing_key_fails_also_in_shape_mode():
    for mode in ("strict", "shape", "columns"):
        assert R.compare_case(case(data={"a": 1, "b": 2}), case(data={"a": 1}), mode)


def test_shape_modes():
    a = case("acc 0.1", {"x": 0.1, "f": {"12": [1.0]}}, table={"columns": ["f12"], "rows": 3})
    b = case("acc 0.9", {"x": 0.9, "f": {"987": [5.0]}}, table={"columns": ["f40"], "rows": 3})
    assert R.compare_case(a, b, "shape") == []
    assert R.compare_case(a, b, "strict")
    more = dict(b, table={"columns": ["f40"], "rows": 4})
    assert R.compare_case(a, more, "shape")
    assert R.compare_case(a, more, "columns") == []
    assert R.compare_case(a, dict(b, table={"columns": ["other"], "rows": 3}), "columns")


def test_missing_and_extra_case_noticed():
    keys = R.case_keys([("a", {}), ("__clear__", {}), ("a", {}), ("b", {})])
    assert keys == ["a#1", None, "a#2", "b#1"]
    diffs, missing, extra = R.compare_suites({"a#1": case(), "b#1": case()}, {"a#1": case(), "c#1": case()})
    assert (diffs, missing, extra) == ({}, ["b#1"], ["c#1"])


def test_changed_word_fails():
    d = R.compare_case(case("argmax ' Paris' at L14, f1472"), case("argmax ' Rome' at L14, f1472"))
    assert d and "Paris" in d[0][1] and "Rome" in d[0][2]
    assert R.compare_case(case("feature f1472"), case("feature f1475"))


def test_timings_ignored():
    assert R.compare_case(case("done in 3.2 s", {"collect_sec": 300.0}), case("done in 9 s", {"collect_sec": 200.0})) == []


def test_overrides_name_real_cases():
    assert set(R.OVERRIDES) <= set(R.case_keys(R.CASES))


def test_report_hides_harmful_strings():
    out = R.report("refusal_check#1", [("data.x", "secret a", "secret b")], hide=True)
    assert "secret" not in out
