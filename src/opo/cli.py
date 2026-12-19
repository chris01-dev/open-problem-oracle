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
    reparse: bool = typer.Option(False, help="Read every commit message again (after a parser change)."),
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
            report["history"] = w.load_commits(mirror_, reset=reparse)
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


@app.command()
def index(
    kinds: str = typer.Option(
        "claim,problem,strategy,review,proof", help="Chunk kinds to index, in this order."
    ),
    embedder: str | None = typer.Option(None, help="Embedding model; 'hash' needs no GPU."),
    limit: int | None = typer.Option(None, help="Index at most this many chunks of each kind."),
) -> None:
    """Bring the search index in line with the warehouse, embedding only new or changed chunks."""
    from opo.models.factory import make_embedder
    from opo.retrieval.chunks import build_chunks
    from opo.retrieval.index import ChunkIndex
    from opo.store.warehouse import Warehouse

    s = get_settings()
    s.ensure_dirs()
    wanted = [k.strip() for k in kinds.split(",") if k.strip()]
    with Warehouse(s.warehouse_path, read_only=True) as w:
        chunks = [c for c in build_chunks(w) if c.kind in wanted]
    if limit:
        seen: dict[str, int] = {}
        kept = []
        for c in chunks:
            seen[c.kind] = seen.get(c.kind, 0) + 1
            if seen[c.kind] <= limit:
                kept.append(c)
        chunks = kept
    chunks.sort(key=lambda c: wanted.index(c.kind))
    model = make_embedder(s, embedder)
    ix = ChunkIndex(s.index_dir, model)

    def progress(done: int, total: int) -> None:
        if done == total or done % 2560 == 0:
            typer.echo(f"embedded {done} of {total}")

    typer.echo(json.dumps({"model": model.name, **ix.sync(chunks, progress=progress, kinds=wanted)}))


@app.command()
def evaluate(
    relations: str = typer.Option("formalises,reduces_to", help="Question sets to run."),
    n: int = typer.Option(300, help="Questions per set."),
    cutoff: str = typer.Option(
        "2026-12-10", help="Questions whose answer appeared on or after this day are scored."
    ),
    rerank: bool = typer.Option(False, help="Rerank the fused candidates."),
    embedder: str | None = typer.Option(None, help="Embedding model the index was built with."),
    reranker: str | None = typer.Option(None, help="Reranking model."),
    seed: int = typer.Option(0, help="Which questions are sampled."),
    maps: bool = typer.Option(True, help="Use the fitted query maps if they predate the cut-off."),
) -> None:
    """Score search on questions whose answers are known from the warehouse."""
    from datetime import UTC, datetime

    from opo.models.factory import make_embedder, make_reranker
    from opo.retrieval.adapter import QueryAdapter
    from opo.retrieval.evalsets import BUILDERS, run, sample, split
    from opo.retrieval.index import ChunkIndex
    from opo.retrieval.search import Searcher
    from opo.store.warehouse import Warehouse

    s = get_settings()
    if s.embedder_adapter:
        from opo.retrieval.tune import read_notes

        trained_to = read_notes(s.embedder_adapter).get("cutoff")
        if not trained_to or trained_to > cutoff:
            typer.echo(
                f"the embedder's adapter was trained on questions up to {trained_to}; "
                f"it cannot be scored at {cutoff}"
            )
            raise typer.Exit(1)
    model = make_embedder(s, embedder)
    ix = ChunkIndex(s.index_dir, model)
    day = datetime.fromisoformat(cutoff).replace(tzinfo=UTC)
    adapter = QueryAdapter.load(ix.path) if maps else None
    # Maps fitted on questions from after the cut-off would have seen the answers being scored.
    if adapter is not None and (adapter.notes.get("cutoff") or "9999") > cutoff:
        typer.echo(
            f"query maps were fitted up to {adapter.notes.get('cutoff')}; not used for cut-off {cutoff}"
        )
        adapter = None
    searcher = Searcher(ix, model, make_reranker(s, reranker) if rerank else None, adapter=adapter)
    report: dict[str, object] = {
        "embedder": model.name,
        "rerank": rerank,
        "cutoff": cutoff,
        "query_maps": sorted(adapter.maps) if adapter else [],
    }
    with Warehouse(s.warehouse_path, read_only=True) as w:
        sets = {name: BUILDERS[name](w) for name in relations.split(",")}
    for name, questions in sets.items():
        _, later = split(questions, day)
        later = sample(later, n, seed)
        result = run(searcher, later, rerank=rerank)
        report[name] = {
            "questions": len(later),
            "seconds_per_query": round(result.seconds_per_query, 3),
            **{metric: str(est) for metric, est in result.scores().items()},
        }
    typer.echo(json.dumps(report, indent=2))


@app.command()
def adapt(
    cutoff: str | None = typer.Option(None, help="Fit on questions answered before this day; default: all."),
    n: int = typer.Option(6000, help="Questions per relation."),
    ridge: float = typer.Option(0.01, help="Pull toward leaving queries unchanged."),
    embedder: str | None = typer.Option(None, help="Embedding model the index was built with."),
) -> None:
    """Fit the query maps: a learned correction to query embeddings, from questions with known answers."""
    from datetime import UTC, datetime

    from opo.models.factory import make_embedder
    from opo.retrieval.adapter import train
    from opo.retrieval.evalsets import BUILDERS, sample, split
    from opo.retrieval.index import ChunkIndex
    from opo.store.warehouse import Warehouse

    s = get_settings()
    model = make_embedder(s, embedder)
    ix = ChunkIndex(s.index_dir, model)
    with Warehouse(s.warehouse_path, read_only=True) as w:
        sets = {name: build(w) for name, build in BUILDERS.items()}
    if cutoff:
        day = datetime.fromisoformat(cutoff).replace(tzinfo=UTC)
        sets = {name: split(questions, day)[0] for name, questions in sets.items()}
    sets = {name: sample(questions, n, 1) for name, questions in sets.items()}
    adapter = train(model.encode_queries, ix.vectors, sets, ridge)
    adapter.notes.update({"cutoff": cutoff, "ridge": ridge, "embedder": model.name})
    adapter.save(ix.path)
    typer.echo(json.dumps({"maps": sorted(adapter.maps), **adapter.notes}))


@app.command()
def tune(
    cutoff: str | None = typer.Option(
        None, help="Train on questions answered before this day; default: all."
    ),
    pairs: int = typer.Option(8000, help="Question-answer pairs to train on."),
    name: str = typer.Option("embedder-adapter", help="Folder name of the adapter under the models folder."),
) -> None:
    """Fit the embedding model to this corpus with a small adapter, from questions with known answers.

    Afterwards set OPO_EMBEDDER_ADAPTER to the printed folder and run `opo index`: the tuned model gets
    its own index beside the untuned one.
    """
    import os
    from datetime import UTC, datetime

    # Training otherwise asks the Hub for a compiled kernel; the built-in path gives the same numbers.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    from opo.models.tasks import RELATIONS
    from opo.retrieval import tune as tuning
    from opo.retrieval.evalsets import BUILDERS, sample, split
    from opo.retrieval.index import ChunkIndex
    from opo.store.warehouse import Warehouse

    s = get_settings()
    reader = ChunkIndex.reader(s.index_dir, s.embedder_model)
    if reader is None:
        typer.echo("No index of the untuned model to take answer texts from: run `opo index` first.")
        raise typer.Exit(1)
    with Warehouse(s.warehouse_path, read_only=True) as w:
        sets = {relation: build(w) for relation, build in BUILDERS.items()}
    if cutoff:
        day = datetime.fromisoformat(cutoff).replace(tzinfo=UTC)
        sets = {relation: split(questions, day)[0] for relation, questions in sets.items()}
    sets = {relation: sample(questions, pairs, 1) for relation, questions in sets.items()}
    texts = reader.texts(sorted({r for questions in sets.values() for q in questions for r in q.relevant}))
    prompts = {r: s.embedder_query_template.format(instruction=RELATIONS[r].instruction) for r in sets}
    made = tuning.training_pairs(sets, texts, prompts, limit=pairs)

    def progress(done: int, total: int, loss: float) -> None:
        if done == total or done % 100 == 0:
            typer.echo(f"step {done} of {total}, loss {loss:.3f}")

    notes = {"cutoff": cutoff, "model": s.embedder_model}
    out = tuning.tune(s.embedder_model, made, s.models_dir / name, notes, progress=progress)
    typer.echo(json.dumps({"adapter": str(out), **tuning.read_notes(out)}))


@app.command("neighbours")
def neighbours_cmd(
    embedder: str | None = typer.Option(None, help="Embedding model the index was built with."),
    k: int = typer.Option(32, help="Neighbours kept per claim."),
) -> None:
    """Link every formal claim to its most similar claims, for use as evidence in forecasts."""
    from opo.predict.neighbours import build_graph
    from opo.predict.pipeline import GRAPH
    from opo.retrieval.index import index_folder

    s = get_settings()
    s.forecasts_dir.mkdir(parents=True, exist_ok=True)
    folder = index_folder(s.index_dir, embedder or s.embedder_model)
    if not folder.exists():
        typer.echo(f"No index at {folder}: run `opo index` first.")
        raise typer.Exit(1)
    graph = build_graph(folder, k)
    graph.save(s.forecasts_dir / GRAPH)
    typer.echo(json.dumps({"claims": len(graph.nodes), "neighbours": int(graph.index.shape[1])}))


@app.command()
def forecast(
    refresh: bool = typer.Option(False, help="Rebuild the point-in-time rows even if they are cached."),
) -> None:
    """Replay every past day, record today's forecast in the ledger and score what has closed."""
    from opo.predict.pipeline import run
    from opo.store.warehouse import Warehouse

    s = get_settings()
    s.forecasts_dir.mkdir(parents=True, exist_ok=True)

    def progress(done: int, total: int) -> None:
        typer.echo(f"day {done} of {total}")

    with Warehouse(s.warehouse_path, read_only=True) as w:
        board = run(
            w, s.forecasts_dir, refresh=refresh, progress=progress, focus=s.focus, attempt_log=s.attempts_path
        )
    brief = {
        "latest": board.get("latest"),
        "live_days": board.get("live_days"),
        "replayed_days": board.get("replayed_days"),
        "ledger_problems": board.get("ledger_problems"),
        "focus": {
            "names": (board.get("focus") or {}).get("names"),
            **{
                h: {k: round(v, 4) for k, v in row.items() if isinstance(v, int | float)}
                for h, row in ((board.get("focus") or {}).get("horizons") or {}).items()
            },
        },
        "horizons": {
            h: {k: round(v, 4) for k, v in row.items() if isinstance(v, int | float)}
            for h, row in board.get("horizons", {}).items()
        },
    }
    typer.echo(json.dumps(brief, indent=2))


REFRESH_STEPS: tuple[tuple[str, ...], ...] = (
    ("snapshot", "site"),
    ("snapshot", "reviews"),
    ("pulls",),
    ("mirror",),
    ("build",),
    ("quality",),
    ("forecast",),
)


# With --index: embed what is new and relink similar claims, so today's forecast sees today's claims.
INDEX_STEPS: tuple[tuple[str, ...], ...] = (("index",), ("neighbours",))


def _run_step(args: tuple[str, ...]) -> int:
    """Run one command of this program in-process and return its exit code."""
    code = typer.main.get_command(app).main(args=list(args), standalone_mode=False)
    return int(code or 0)


@app.command()
def refresh(
    index: bool = typer.Option(False, help="Also embed new text and relink similar claims (needs a GPU)."),
) -> None:
    """The daily run: fetch what changed, rebuild the warehouse, check it, forecast and score.

    Stops at the first step that fails, so a forecast is never recorded on top of data that did not
    pass its checks.
    """
    steps = list(REFRESH_STEPS)
    if index:
        steps[-1:-1] = INDEX_STEPS
    for args in steps:
        typer.echo("== " + " ".join(args))
        code = _run_step(args)
        if code:
            typer.echo(f"stopped: `{' '.join(args)}` exited with {code}")
            raise typer.Exit(code)


if __name__ == "__main__":
    app()
