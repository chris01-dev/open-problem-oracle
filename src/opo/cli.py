import json
import logging

import typer

from opo import __version__
from opo.config import get_settings

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Open-problem triage: data, retrieval, forecasts.",
)
snapshot_app = typer.Typer(no_args_is_help=True, help="Fetch and inspect snapshots of the public sources.")
app.add_typer(snapshot_app, name="snapshot")


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Log progress details.")) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def info() -> None:
    """Show the resolved settings and where local state lives."""
    s = get_settings()
    typer.echo(json.dumps({"version": __version__, **s.model_dump(mode="json")}, indent=2))


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind address."),
    port: int | None = typer.Option(None, help="Port."),
    reload: bool = typer.Option(False, help="Restart on code changes."),
) -> None:
    """Run the API."""
    import uvicorn

    s = get_settings()
    uvicorn.run("opo.api.app:app", host=host or s.api_host, port=port or s.api_port, reload=reload)


@snapshot_app.command("site")
def snapshot_site_cmd() -> None:
    """Take a snapshot of the catalogue, the credited results and the reported returns."""
    from opo.ingest.http import Fetcher
    from opo.ingest.site import snapshot_site
    from opo.ingest.snapshots import SnapshotStore

    s = get_settings()
    s.ensure_dirs()
    with (
        Fetcher(s.user_agent, spacing=s.request_spacing) as fetcher,
        typer.progressbar(length=1, label="catalogue") as bar,
    ):

        def progress(done: int, total: int) -> None:
            bar.length = total
            bar.update(done - bar.pos)

        snap = snapshot_site(s, fetcher, SnapshotStore(s.snapshots_dir), progress=progress)
    typer.echo(f"{snap.path}  {json.dumps(snap.manifest['meta'])}")


@snapshot_app.command("list")
def snapshot_list() -> None:
    """List stored snapshots."""
    from opo.ingest.snapshots import SnapshotStore

    store = SnapshotStore(get_settings().snapshots_dir)
    for source in store.sources():
        for snap in store.history(source):
            size = sum(e.bytes for e in snap.files.values())
            typer.echo(
                f"{source:10s} {snap.created_at.isoformat()}  {len(snap.files)} files  {size / 1e6:8.1f} MB"
            )


@snapshot_app.command("verify")
def snapshot_verify() -> None:
    """Check every stored file against its manifest."""
    from opo.ingest.snapshots import SnapshotStore

    store = SnapshotStore(get_settings().snapshots_dir)
    failed = 0
    for source in store.sources():
        for snap in store.history(source):
            bad = snap.verify()
            failed += len(bad)
            typer.echo(f"{'FAIL' if bad else 'ok  '} {snap.path} {' '.join(bad)}")
    raise typer.Exit(1 if failed else 0)


if __name__ == "__main__":
    app()
