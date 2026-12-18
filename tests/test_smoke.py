from fastapi.testclient import TestClient
from typer.testing import CliRunner

from opo import __version__
from opo.api.app import app
from opo.cli import app as cli
from opo.config import Settings


def test_settings_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("OPO_DATA_DIR", str(tmp_path / "state"))
    s = Settings()
    s.ensure_dirs()
    assert s.snapshots_dir.is_dir()
    assert s.warehouse_path.parent == tmp_path / "state"


def test_health():
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200
    assert r.json()["version"] == __version__


def test_cli_info():
    r = CliRunner().invoke(cli, ["info"])
    assert r.exit_code == 0
    assert __version__ in r.stdout
