import csv
import json

from src.utils import load_numbers, normalize_numbers, write_csv, write_json


def test_normalize_numbers():
    assert normalize_numbers("4 9 10 13") == [4, 9, 10, 13]
    assert normalize_numbers({"n1": 4, "n2": 9, "n3": 10, "n4": 13}) == [4, 9, 10, 13]


def test_load_json_and_csv(tmp_path):
    json_path = tmp_path / "problems.json"
    write_json(json_path, [{"numbers": [4, 9, 10, 13]}])
    assert load_numbers(json_path) == [[4, 9, 10, 13]]

    csv_path = tmp_path / "problems.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["n1", "n2", "n3", "n4"])
        writer.writeheader()
        writer.writerow({"n1": 4, "n2": 9, "n3": 10, "n4": 13})
    assert load_numbers(csv_path) == [[4, 9, 10, 13]]


def test_invalid_benchmark_shape():
    try:
        normalize_numbers([1, 2, 3])
    except ValueError as error:
        assert "four numbers" in str(error)
    else:
        raise AssertionError("Expected ValueError")
