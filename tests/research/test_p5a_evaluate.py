import csv

from src.research.evaluation.p5a_evaluate import _write_csv


def test_result_csv_writer_keeps_fields_added_to_primary_rows(tmp_path):
    output = tmp_path / "results.csv"
    _write_csv(output, [{"candidate_id": "a", "lift": 0.1},
                        {"candidate_id": "b", "lift": 0.2, "p_holm": 0.03}])

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0] == {"candidate_id": "a", "lift": "0.1", "p_holm": ""}
    assert rows[1] == {"candidate_id": "b", "lift": "0.2", "p_holm": "0.03"}
