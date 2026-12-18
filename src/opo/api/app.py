from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from opo import __version__
from opo.config import get_settings

app = FastAPI(title="Open-problem oracle", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "warehouse": s.warehouse_path.exists(),
        "index": s.index_dir.exists() and any(s.index_dir.iterdir()),
    }
