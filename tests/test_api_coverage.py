"""Keeps api-coverage.json honest: what it says the loader sends is what it sends."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import respx

from langchain_transcriptfetch import TranscriptFetchLoader

BASE = "https://api.test"
COVERS = json.loads((Path(__file__).parents[1] / "api-coverage.json").read_text())["covers"]


def _ok(data: dict) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "data": data})


def _api(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    body = json.loads(request.content) if request.content else {}
    if path == "/api/v2/transcripts/batch":
        return _ok({"results": [{"video_id": "a", "outcome": "processing", "job_id": "job_1"}]})
    if path == "/api/v2/transcripts/jobs/job_1":
        return _ok({"text": "words"})
    if path.startswith("/api/v2/transcripts/"):
        page = {"videos": [{"videoId": "a"}]}
        return _ok(page if "cursor" in body else {**page, "next_cursor": "p2"})
    if request.method == "POST":
        return httpx.Response(202, json={"ok": True, "data": {"id": "cjob_1"}})
    if request.method == "DELETE":
        return _ok({"id": "cjob_1", "status": "cancelled"})
    if request.url.params.get("limit") == "1":
        return _ok({"id": "cjob_1", "status": "running"})
    last = "cursor" in request.url.params
    return _ok({"id": "cjob_1", "results": [{"video_id": "a", "outcome": "ok", "text": "words"}],
                "next_cursor": None if last else "25"})


def _operation(request: httpx.Request) -> str:
    path = request.url.path
    path = re.sub(r"(/transcripts/jobs/)[^/]+$", r"\1{jobId}", path)
    path = re.sub(r"(/v2/jobs/channel/)[^/]+$", r"\1{channelJobId}", path)
    return f"{request.method} {path}"


@respx.mock
def test_coverage_file_matches_what_is_sent() -> None:
    respx.route(url__startswith=BASE).mock(side_effect=_api)
    every = {"api_key": "tf_test", "base_url": BASE, "max_videos": 2}
    listing = {"channel": "@a", "tab": "videos", "sort": "newest", "since_video_id": "z",
               "language": "en", "chunks": True}
    loads = [
        listing,
        {"channel": "@a", "query": "q"},
        {"playlist": "PL1"},
        {"search": "q", "search_platform": "youtube", "upload_date": "week", "duration": "long",
         "sort": "views", "captions": True},
        # job_timeout=0: still running at the first look, so it is cancelled.
        {**listing, "use_channel_job": True, "job_timeout": 0},
    ]
    for load in loads:
        TranscriptFetchLoader(**load, **every).load()

    sent: dict[str, set[str]] = {}
    for call in respx.calls:
        request = call.request
        fields = sent.setdefault(_operation(request), set())
        fields.update(request.url.params.keys())
        if request.content:
            fields.update(json.loads(request.content))
    assert sent == {operation: set(fields) for operation, fields in COVERS.items()}
