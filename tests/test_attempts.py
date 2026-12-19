import pytest

from opo.predict.attempts import rate_for, read_log, submission_rates

ROSTER = ["acme-atlas-3", "nova-2", "other"]


def write(tmp_path, body):
    path = tmp_path / "attempts.csv"
    path.write_text(body, encoding="utf-8")
    return path


def test_missing_log_is_empty(tmp_path):
    log = read_log(tmp_path / "none.csv")
    assert log.empty and submission_rates(log, ROSTER) == {} and rate_for({}, "nova-2") is None


def test_log_is_read_and_checked(tmp_path):
    path = write(
        tmp_path,
        "# my attempts\nnode,system,started,outcome\n"
        "A.a, Atlas-3 ,2026-12-01, Nothing\nB.b,atlas 3,,solved\n,atlas 3,,nothing\n",
    )
    log = read_log(path)
    assert log.to_dict("records") == [
        {"node": "A.a", "system": "Atlas-3", "started": "2026-12-01", "outcome": "nothing"},
        {"node": "B.b", "system": "atlas 3", "started": "", "outcome": "solved"},
    ]
    with pytest.raises(ValueError, match="unknown outcome"):
        read_log(write(tmp_path, "node,system,outcome\nA.a,atlas,gave up\n"))
    with pytest.raises(ValueError, match="lacks the column"):
        read_log(write(tmp_path, "node,outcome\nA.a,nothing\n"))


def test_submission_rates_with_intervals(tmp_path):
    lines = ["node,system,started,outcome"]
    lines += [f"p{i},Atlas-3,,nothing" for i in range(8)]
    lines += [f"q{i},atlas 3,,submitted" for i in range(3)]
    lines += ["r0,Atlas-3,,solved", "s0,nova-2,,solved", "s1,nova-2,,nothing"]
    rates = submission_rates(read_log(write(tmp_path, "\n".join(lines) + "\n")), ROSTER)
    whole = rates["all"]
    assert (whole["attempts"], whole["submitted"], whole["solved"]) == (14, 5, 2)
    assert abs(whole["rate"] - 5.5 / 15) < 1e-9 and whole["low"] < whole["rate"] < whole["high"]
    # Twelve attempts by one system earn it its own rate; two by another do not.
    assert list(rates["systems"]) == ["acme-atlas-3"]
    own = rates["systems"]["acme-atlas-3"]
    assert (own["attempts"], own["submitted"], own["solved"]) == (12, 4, 1)
    assert rate_for(rates, "acme-atlas-3") == own["rate"]
    assert rate_for(rates, "nova-2") == whole["rate"] == rate_for(rates, "never-seen")


def test_a_short_log_cannot_say_never(tmp_path):
    rates = submission_rates(
        read_log(write(tmp_path, "node,system,outcome\na,x,nothing\nb,x,nothing\n")), ROSTER
    )
    assert 0 < rates["all"]["rate"] < 0.25 and rates["all"]["high"] > 0.4
