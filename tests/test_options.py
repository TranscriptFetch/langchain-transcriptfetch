from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx
from transcriptfetch.errors import TranscriptFetchError

from langchain_transcriptfetch import TranscriptFetchLoader

BASE = "https://api.test"
JOBS = f"{BASE}/api/v2/jobs/channel"


def _loader(**kw) -> TranscriptFetchLoader:
    loader = TranscriptFetchLoader(api_key="tf_test", base_url=BASE, **kw)
    loader.options.poll_interval = 0
    return loader


def _ok(data: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"ok": True, "data": data})


def _result(vid: str, outcome: str = "ok") -> dict:
    row = {"video_id": vid, "outcome": outcome,
           "url": f"https://www.youtube.com/watch?v={vid}"}
    if outcome == "ok":
        row["text"] = f"text of {vid}"
    if outcome == "error":
        row["error"] = {"code": "no_captions", "message": "No captions"}
    return row


def _job(status: str = "completed", results=(), cursor=None, **extra) -> httpx.Response:
    return _ok({"id": "cjob_1", "status": status, "platform": "youtube",
                "results": list(results), "next_cursor": cursor, **extra})


@respx.mock
def test_channel_job_waits_then_reads_every_page() -> None:
    start = respx.post(JOBS).mock(return_value=_ok({"id": "cjob_1"}, 202))
    reads = respx.get(f"{JOBS}/cjob_1").mock(side_effect=[
        _job("queued"),
        httpx.Response(503, headers={"retry-after": "0"}, json={"ok": False}),
        _job("running"),
        _job(),
        _job(results=[_result("a"), _result("b", "error")], cursor="25"),
        _job(results=[_result("c"), _result("d", "pending")]),
    ])
    docs = _loader(channel="@x", use_channel_job=True, max_videos=500, language="es").load()
    assert [d.id for d in docs] == [
        "https://www.youtube.com/watch?v=a", "https://www.youtube.com/watch?v=c",
    ]
    assert docs[0].metadata["platform"] == "youtube"
    assert json.loads(start.calls.last.request.content) == {
        "channel": "@x", "max_videos": 500,
        "transcripts": {"mode": "auto", "timestamps": False, "language": "es"},
    }
    assert reads.calls.last.request.url.params["cursor"] == "25"


@respx.mock
def test_channel_job_without_waiting_for_audio_reads_captions_only() -> None:
    start = respx.post(JOBS).mock(return_value=_ok({"id": "cjob_1"}, 202))
    respx.get(f"{JOBS}/cjob_1").mock(return_value=_job(results=[_result("a")]))
    _loader(channel="@x", use_channel_job=True, wait_for_audio=False).load()
    assert json.loads(start.calls.last.request.content)["transcripts"] == {
        "mode": "captions", "timestamps": False,
    }


@respx.mock
def test_channel_job_timeout_cancels_and_loads_what_it_has() -> None:
    respx.post(JOBS).mock(return_value=_ok({"id": "cjob_1"}, 202))
    respx.get(f"{JOBS}/cjob_1").mock(return_value=_job("running", [_result("a")]))
    cancel = respx.delete(f"{JOBS}/cjob_1").mock(return_value=_ok({"id": "cjob_1", "status": "cancelled"}))
    loader = _loader(channel="@x", use_channel_job=True, job_timeout=0)
    assert [d.page_content for d in loader.load()] == ["text of a"]
    assert cancel.call_count == 1
    loader.options.continue_on_failure = False
    with pytest.raises(TranscriptFetchError, match="cjob_1"):
        loader.load()


@respx.mock
def test_failed_channel_job_keeps_results_and_raises_when_empty() -> None:
    respx.post(JOBS).mock(return_value=_ok({"id": "cjob_1"}, 202))
    error = {"code": "insufficient_credits", "message": "Out of credits"}
    respx.get(f"{JOBS}/cjob_1").mock(
        return_value=_job("failed", [_result("a")], error=error)
    )
    docs = _loader(channel="@x", use_channel_job=True).load()
    assert [d.page_content for d in docs] == ["text of a"]
    respx.get(f"{JOBS}/cjob_1").mock(return_value=_job("failed", error=error))
    with pytest.raises(TranscriptFetchError, match="insufficient_credits"):
        _loader(channel="@x", use_channel_job=True).load()


@respx.mock
def test_since_video_id_and_language_on_the_default_path() -> None:
    listing = respx.post(f"{BASE}/api/v2/transcripts/channel").mock(
        return_value=_ok({"videos": [{"videoId": "a"}]})
    )
    batch = respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=_ok({"results": [_result("a")]})
    )
    _loader(channel="@x", since_video_id="z", language="original").load()
    assert json.loads(listing.calls.last.request.content) == {
        "channel": "@x", "since_video_id": "z", "limit": 25,
    }
    assert json.loads(batch.calls.last.request.content)["language"] == "original"


@respx.mock
def test_async_loading() -> None:
    respx.post(f"{BASE}/api/v2/transcripts/batch").mock(
        return_value=_ok({"results": [_result("a")]})
    )
    docs = asyncio.run(_loader(videos="a").aload())
    assert [d.page_content for d in docs] == ["text of a"]


@pytest.mark.parametrize("kw", [
    {"videos": "a", "tab": "shorts"},
    {"videos": "a", "sort": "newest"},
    {"playlist": "p", "since_video_id": "z"},
    {"search": "q", "use_channel_job": True},
    {"playlist": "p", "query": "q"},
    {"channel": "@x", "query": "q", "use_channel_job": True},
    {"channel": "@x", "tab": "playlists"},
    {"channel": "@x", "captions": True},
    {"search": "q", "search_platform": "instagram", "language": "en"},
])
def test_options_that_do_not_fit_the_source(kw: dict) -> None:
    with pytest.raises(ValueError):
        _loader(**kw)


@respx.mock
def test_timeout_with_nothing_finished_loads_nothing() -> None:
    respx.post(JOBS).mock(return_value=_ok({"id": "cjob_1"}, 202))
    respx.get(f"{JOBS}/cjob_1").mock(return_value=_job("running"))
    respx.delete(f"{JOBS}/cjob_1").mock(
        return_value=_ok({"id": "cjob_1", "status": "cancelled"})
    )
    assert _loader(channel="@x", use_channel_job=True, job_timeout=0).load() == []
