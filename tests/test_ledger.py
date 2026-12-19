from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from opo.predict.ledger import Ledger, reliability, score


def day(d):
    return datetime(2026, 12, d, tzinfo=UTC)


def forecasts(n=300, seed=0):
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0.01, 0.4, n)
    return pd.DataFrame(
        {
            "id": [f"n{i}" for i in range(n)],
            "raw_1d": p1,
            "p_1d": p1,
            "p_3d": 1 - (1 - p1) ** 3,
            "p_7d": 1 - (1 - p1) ** 7,
        }
    )


def test_append_and_reload(tmp_path):
    ledger = Ledger(tmp_path / "ledger")
    entry = ledger.append(forecasts(), day(5), made_at=day(5), note="first run")
    assert entry.rows == 300 and entry.prev == "0" * 64 and entry.note == "first run"
    ledger.append(forecasts(seed=1), day(6), made_at=day(6))
    assert [e.landmark[:10] for e in ledger.entries()] == ["2026-12-05", "2026-12-06"]
    assert ledger.entries()[1].prev == ledger.entries()[0].digest()
    loaded = ledger.load()
    assert len(loaded) == 600 and set(loaded["landmark"].dt.day) == {5, 6}
    assert ledger.latest()["landmark"].iloc[0].day == 6
    assert ledger.verify() == []


def test_a_day_is_forecast_once(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.append(forecasts(), day(5))
    with pytest.raises(ValueError):
        ledger.append(forecasts(seed=9), day(5))


def test_changing_a_recorded_forecast_is_detected(tmp_path):
    ledger = Ledger(tmp_path)
    first = ledger.append(forecasts(), day(5))
    ledger.append(forecasts(seed=1), day(6))
    altered = pd.read_parquet(tmp_path / first.file)
    altered["p_1d"] = 0.99
    altered.to_parquet(tmp_path / first.file, index=False)
    assert ledger.verify() == ["entry 0 (2026-12-05T00:00:00+00:00): file changed"]


def test_rewriting_the_chain_is_detected(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.append(forecasts(), day(5))
    ledger.append(forecasts(seed=1), day(6))
    chain = tmp_path / "chain.jsonl"
    lines = chain.read_text(encoding="utf-8").splitlines()
    chain.write_text(
        lines[0].replace('"rows": 300', '"rows": 299') + "\n" + lines[1] + "\n", encoding="utf-8"
    )
    assert any("broken link" in p for p in ledger.verify())


def test_score_only_counts_finished_windows(tmp_path):
    ledger = Ledger(tmp_path)
    made = forecasts(n=2000)
    ledger.append(made, day(5))
    rng = np.random.default_rng(4)
    # Each node falls within a day with its stated chance.
    falls = rng.random(len(made)) < made["p_1d"].to_numpy()
    solved_at = pd.Series(
        [pd.Timestamp(day(5)) + pd.Timedelta(hours=6) if f else pd.NaT for f in falls], index=made["id"]
    )
    table = score(ledger.load(), solved_at, known_until=day(6))
    # Only the one-day window has passed.
    assert table["horizon_days"].tolist() == [1]
    row = table.iloc[0]
    assert row["n"] == 2000 and abs(row["solved"] - row["forecast"]) < 0.03
    assert row["auc"] > 0.6 and row["calibration_error"] < 0.05
    assert score(ledger.load(), solved_at, known_until=day(9))["horizon_days"].tolist() == [1, 3]
    assert score(ledger.load(), solved_at, known_until=day(12))["horizon_days"].tolist() == [1, 3, 7]
    rel = reliability(ledger.load(), solved_at, day(6), 1)
    assert len(rel) == 10 and rel["n"].sum() == 2000
    assert reliability(ledger.load(), solved_at, day(6), 7).empty


def test_solves_before_the_forecast_do_not_count(tmp_path):
    ledger = Ledger(tmp_path)
    made = forecasts(n=200)
    ledger.append(made, day(5))
    solved_at = pd.Series(pd.Timestamp(day(4)), index=made["id"])
    table = score(ledger.load(), solved_at, known_until=day(7))
    assert table["solved"].max() == 0.0
