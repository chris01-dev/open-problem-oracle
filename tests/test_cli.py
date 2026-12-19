from typer.testing import CliRunner

from opo import cli

runner = CliRunner()


def test_refresh_runs_every_step_in_order(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run_step", lambda args: seen.append(args) or 0)
    result = runner.invoke(cli.app, ["refresh"])
    assert result.exit_code == 0
    assert seen == list(cli.REFRESH_STEPS)
    assert seen[-1] == ("forecast",) and seen.index(("quality",)) < seen.index(("forecast",))


def test_refresh_stops_before_forecasting_on_bad_data(monkeypatch):
    seen = []

    def step(args):
        seen.append(args)
        return 1 if args == ("quality",) else 0

    monkeypatch.setattr(cli, "_run_step", step)
    result = runner.invoke(cli.app, ["refresh"])
    assert result.exit_code == 1
    assert ("forecast",) not in seen and "stopped: `quality` exited with 1" in result.output


def test_a_step_runs_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("OPO_DATA_DIR", str(tmp_path))
    from opo.config import get_settings

    get_settings.cache_clear()
    try:
        assert cli._run_step(("info",)) == 0
    finally:
        get_settings.cache_clear()


def test_refresh_can_index_before_forecasting(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run_step", lambda args: seen.append(args) or 0)
    assert runner.invoke(cli.app, ["refresh", "--index"]).exit_code == 0
    assert seen[-3:] == [("index",), ("neighbours",), ("forecast",)]
    assert seen.index(("quality",)) < seen.index(("index",))
