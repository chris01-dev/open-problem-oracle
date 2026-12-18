import json

import typer

from opo import __version__
from opo.config import get_settings

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Open-problem triage: data, retrieval, forecasts.",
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


if __name__ == "__main__":
    app()
