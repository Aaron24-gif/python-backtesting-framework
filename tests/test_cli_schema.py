from madp_engine import cli, schema


def test_validate_synthetic_passes():
    assert cli.main(["validate-synthetic"]) == 0


def test_decision_schema():
    sch = schema.load("decision_row")
    row = dict(variant_id="X", parent_id="P", family="f", source="s", original_decision="KILL",
               decisive_gate="g", defects_on_path="D2", replayed="yes", original_rejection="Stands",
               cause="Hypothesis", next_action="Close", evidence="e")
    assert schema.errors(row, sch) == []
    bad = dict(row, original_rejection="maybe", cause=None)
    errs = schema.errors(bad, sch)
    assert any("original_rejection" in e for e in errs)
