"""Serve the local research workspace from the application wheel."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


def install_workspace(app: FastAPI) -> None:
    """Register the page and its bundled, same-origin assets."""
    directory = Path(__file__).with_name("web")
    app.mount("/assets", StaticFiles(directory=directory), name="workspace_assets")

    @app.get("/", include_in_schema=False)
    async def workspace() -> FileResponse:
        return FileResponse(directory / "index.html", headers={"Cache-Control": "no-cache"})
