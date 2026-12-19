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


@snapshot_app.command("reviews")
def snapshot_reviews_cmd() -> None:
    """Take a snapshot of the review verdicts."""
    from opo.ingest.github import GitHub
    from opo.ingest.http import Fetcher
    from opo.ingest.reviews import snapshot_reviews
    from opo.ingest.snapshots import SnapshotStore

    s = get_settings()
    s.ensure_dirs()
    with Fetcher(s.user_agent, spacing=s.github_spacing) as fetcher:
        snap = snapshot_reviews(s, GitHub(fetcher, s.github_token), SnapshotStore(s.snapshots_dir))
    typer.echo(f"{snap.path}  {json.dumps(snap.manifest['meta'])}")


@snapshot_app.command("library")
def snapshot_library_cmd() -> None:
    """Take a snapshot of the library declaration index."""
    from opo.ingest.http import Fetcher
    from opo.ingest.library import snapshot_library
    from opo.ingest.snapshots import SnapshotStore

    s = get_settings()
    s.ensure_dirs()
    with Fetcher(s.user_agent, spacing=s.request_spacing, timeout=300.0) as fetcher:
        snap = snapshot_library(s, fetcher, SnapshotStore(s.snapshots_dir))
    typer.echo(f"{snap.path}  {json.dumps(snap.manifest['meta'])}")


@snapshot_app.command("erdos")
def snapshot_erdos_cmd() -> None:
    """Take a snapshot of the Erdős problem status file."""
    from opo.ingest.erdos import snapshot_erdos
    from opo.ingest.github import GitHub
    from opo.ingest.http import Fetcher
    from opo.ingest.snapshots import SnapshotStore

    s = get_settings()
    s.ensure_dirs()
    with Fetcher(s.user_agent, spacing=s.github_spacing) as fetcher:
        snap = snapshot_erdos(s, GitHub(fetcher, s.github_token), SnapshotStore(s.snapshots_dir))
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


@app.command()
def pulls(
    max_pages: int | None = typer.Option(None, help="Stop after this many pages; the next run resumes."),
) -> None:
    """Bring the pull-request log up to date (first run walks the whole history)."""
    from opo.ingest.github import GitHub
    from opo.ingest.http import Fetcher
    from opo.ingest.pulls import PullLog

    s = get_settings()
    s.ensure_dirs()
    if not s.github_token:
        typer.echo(
            "OPO_GITHUB_TOKEN is not set; GitHub allows only 60 requests an hour without it.", err=True
        )

    def progress(phase: str, page: int, mark: int) -> None:
        if page % 25 == 0:
            typer.echo(f"{phase}: page {page} ({mark})")

    with Fetcher(s.user_agent, spacing=s.github_spacing) as fetcher:
        state = PullLog(s.pulls_dir).sync(
            GitHub(fetcher, s.github_token), s.source_repo, max_pages=max_pages, progress=progress
        )
    typer.echo(json.dumps(state))


@app.command()
def mirror(
    history: bool = typer.Option(True, help="Update the commit log."),
    content: bool = typer.Option(True, help="Update the mirrored files."),
) -> None:
    """Bring the local mirror of the source repository up to date."""
    from opo.ingest.mirror import Mirror

    s = get_settings()
    s.ensure_dirs()
    m = Mirror(s.mirror_dir, s.source_repo)
    if history:
        typer.echo(f"history at {m.sync_history()}")
    if content:
        typer.echo(json.dumps(m.sync_content(s.mirror_paths)))


@app.command()
def build(
    proofs: bool = typer.Option(True, help="Parse proof files (slow the first time)."),
    history: bool = typer.Option(True, help="Read the catalogue files of past days (one fetch per new day)."),
    lookups: int = typer.Option(
        0, help="Look up the first commit of up to this many files no merge explains."
    ),
) -> None:
    """Load snapshots, pull requests and the mirror into the warehouse, then derive the timeline."""
    from opo.ingest.mirror import Mirror
    from opo.ingest.pulls import PullLog
    from opo.ingest.snapshots import SnapshotStore
    from opo.store.derive import derive
    from opo.store.warehouse import Warehouse

    s = get_settings()
    s.ensure_dirs()
    store = SnapshotStore(s.snapshots_dir)
    site, reviews = store.latest("site"), store.latest("reviews")
    if site is None:
        typer.echo("No site snapshot yet: run `opo snapshot site` first.", err=True)
        raise typer.Exit(1)
    mirror_ = Mirror(s.mirror_dir, s.source_repo)
    with Warehouse(s.warehouse_path) as w:
        report: dict[str, object] = {"site": w.load_site(site)}
        if reviews is not None:
            report["reviews"] = w.load_reviews(reviews)
        report["pulls"] = w.load_pulls(PullLog(s.pulls_dir))
        if mirror_.history.exists():
            report["history"] = w.load_commits(mirror_)
        if mirror_.content.exists():
            report["files"] = w.load_files(mirror_, parse_proofs=proofs)
            if history:
                from opo.ingest.github import GitHub
                from opo.ingest.http import Fetcher
                from opo.store.warehouse import CATALOGUE_FILES

                with Fetcher(s.user_agent, spacing=s.github_spacing) as fetcher:
                    gh = GitHub(fetcher, s.github_token)
                    changed = set().union(*(gh.commit_days(s.source_repo, p) for p in CATALOGUE_FILES))
                report["catalogue_history"] = w.load_catalogue_history(mirror_, changed_days=changed)
        library = store.latest("library")
        if library is not None and w.meta("library_snapshot") != library.created_at.isoformat():
            report["library"] = w.load_library(library)
        erdos = store.latest("erdos")
        if erdos is not None and w.meta("erdos_snapshot") != erdos.created_at.isoformat():
            report["erdos"] = w.load_erdos(erdos)
        report["derived"] = derive(w)
        if lookups:
            from opo.ingest.github import GitHub
            from opo.ingest.http import Fetcher

            with Fetcher(s.user_agent, spacing=s.github_spacing) as fetcher:
                report["lookups"] = w.load_file_dates(GitHub(fetcher, s.github_token), s.source_repo, lookups)
            report["derived"] = derive(w)
    typer.echo(json.dumps(report, indent=2))


@app.command()
def quality() -> None:
    """Report how complete and consistent the warehouse is; exit 1 if a limit is exceeded."""
    from opo.store.quality import report
    from opo.store.warehouse import Warehouse

    with Warehouse(get_settings().warehouse_path) as w:
        result = report(w)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    raise typer.Exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    app()
