"""Validate that the bundled page and its assets are reachable at public paths."""

import re

from fastapi.testclient import TestClient

from config import Configuration
from main import create_app


def test_workspace_serves_bundled_assets_and_keeps_api_docs():
    with TestClient(create_app(Configuration())) as client:
        page = client.get("/")
        assert page.status_code == 200 and 'lang="zh-CN"' in page.text
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
        assert {url.rsplit(".", 1)[-1] for url in assets} == {"css", "js"}
        for url in assets:
            response = client.get(url)
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(("text/css", "text/javascript", "application/javascript"))
        assert "/research/stream" in client.get("/openapi.json").json()["paths"]
