"""Shared fetching logic for the TranscriptFetch document loaders.

Both the LangChain loader and the LlamaIndex reader vendor this module
unchanged: it turns "these videos / this channel / this playlist / this
search" into a stream of :class:`Record` (one per video, or one per chunk),
and the framework wrapper only maps a record onto its own ``Document`` type.

Transcripts are fetched with the batch endpoint, 50 at a time, or, for a channel
with ``use_channel_job``, by one channel job that does the listing and fetching on
the API's side. Videos without
captions are transcribed from their audio when ``mode`` allows it; the API
answers those with a job, which is polled here until it finishes, so the
caller always gets text or a logged skip, never a half-done item.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Literal
from urllib.parse import quote, urlencode

from transcriptfetch import TranscriptFetch
from transcriptfetch.errors import APIConnectionError, APIError, TranscriptFetchError
from transcriptfetch.models import BatchResponse, BatchResult, VideoList

logger = logging.getLogger(__name__)

Mode = Literal["auto", "captions"]
BATCH_SIZE = 50
PAGE_SIZE = 50
CHANNEL_TABS = ("videos", "shorts", "live")
_LIST_PATH = "/api/v2/transcripts/{}"
_BATCH_PATH = "/api/v2/transcripts/batch"
_CHANNEL_JOBS_PATH = "/api/v2/jobs/channel"
_JOB_ENDED = ("completed", "failed", "cancelled")


@dataclass
class Record:
    """One unit of text plus the metadata a framework Document carries."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class FetchOptions:
    videos: Sequence[str] = ()
    channel: str | None = None
    playlist: str | None = None
    search: str | None = None
    search_platform: str | None = None
    max_videos: int = 25
    mode: Mode = "auto"
    chunks: bool = False
    chunk_tokens: int = 500
    chunk_overlap: int = 50
    wait_for_audio: bool = True
    audio_timeout: float = 900.0
    poll_interval: float = 5.0
    continue_on_failure: bool = True
    language: str | None = None
    tab: str | None = None
    sort: str | None = None
    since_video_id: str | None = None
    upload_date: str | None = None
    duration: str | None = None
    captions: bool = False
    use_channel_job: bool = False
    job_timeout: float = 3600.0


def normalize_videos(videos: str | Iterable[str] | None) -> list[str]:
    if videos is None:
        return []
    if isinstance(videos, str):
        return [videos]
    return [v for v in videos if v]


def validate(opts: FetchOptions) -> None:
    sources = sum(bool(x) for x in (opts.videos, opts.channel, opts.playlist, opts.search))
    if sources != 1:
        raise ValueError("Pass exactly one of: videos, channel, playlist, search.")
    if opts.mode not in ("auto", "captions"):
        raise ValueError('mode must be "auto" or "captions".')
    if opts.max_videos < 1:
        raise ValueError("max_videos must be at least 1.")
    if opts.chunks and not 100 <= opts.chunk_tokens <= 2000:
        raise ValueError("chunk_tokens must be between 100 and 2000.")
    if opts.chunks and not 0 <= opts.chunk_overlap < min(opts.chunk_tokens, 201):
        raise ValueError("chunk_overlap must be 0 to 200 and smaller than chunk_tokens.")
    if not opts.channel and (opts.tab or opts.since_video_id or opts.use_channel_job):
        raise ValueError("tab, since_video_id and use_channel_job work with channel only.")
    if opts.tab and opts.tab not in CHANNEL_TABS:
        raise ValueError('tab must be "videos", "shorts" or "live".')
    if opts.sort and not (opts.channel or opts.search):
        raise ValueError("sort works with channel or search only.")
    if not opts.search and (opts.upload_date or opts.duration or opts.captions):
        raise ValueError("upload_date, duration and captions work with search only.")
    if opts.language and opts.search and opts.search_platform == "instagram":
        raise ValueError("language works with YouTube and TikTok only.")


def _list_rows(client: TranscriptFetch, opts: FetchOptions) -> Iterator[Any]:
    """Every row of the channel, playlist or search, page by page.

    Sent through the SDK's transport rather than its ``channel`` and ``search``
    methods, which do not take the listing options.
    """
    if opts.channel:
        kind = "channel"
        body: dict[str, Any] = {"channel": opts.channel}
        extra = {"tab": opts.tab, "sort": opts.sort, "since_video_id": opts.since_video_id}
    elif opts.playlist:
        kind, body, extra = "playlist", {"playlist": opts.playlist}, {}
    else:
        kind = "search"
        body = {"query": opts.search}
        extra = {
            "platform": opts.search_platform,
            "upload_date": opts.upload_date,
            "duration": opts.duration,
            "sort": opts.sort,
            "captions": opts.captions or None,
        }
    body.update({k: v for k, v in extra.items() if v is not None})
    body["limit"] = min(PAGE_SIZE, opts.max_videos)
    while True:
        env = client._request("POST", _LIST_PATH.format(kind), body=body, idempotent=True)
        page = VideoList.model_validate(env.get("data") or {})
        yield from page.videos
        if not page.next_cursor:
            return
        body = {**body, "cursor": page.next_cursor}


def _targets(client: TranscriptFetch, opts: FetchOptions) -> list[str]:
    """The video URLs (or IDs) to fetch, capped at max_videos for listings."""
    if opts.videos:
        return list(opts.videos)
    rows = _list_rows(client, opts)
    return [row.url or row.video_id for row in islice(rows, opts.max_videos)]


def _chunk_sizes(opts: FetchOptions) -> dict[str, int] | None:
    if not opts.chunks:
        return None
    return {"max_tokens": opts.chunk_tokens, "overlap_tokens": opts.chunk_overlap}


def _batch(client: TranscriptFetch, opts: FetchOptions, videos: list[str]) -> BatchResponse:
    body: dict[str, Any] = {"video_ids": videos, "mode": opts.mode}
    if opts.language:
        body["language"] = opts.language
    if opts.chunks:
        body["chunks"] = _chunk_sizes(opts)
    env = client._request("POST", _BATCH_PATH, body=body, idempotent=True)
    return BatchResponse.model_validate(env.get("data") or {})


def _platform(url: str) -> str | None:
    """Batch results carry no platform field, so read it off the URL."""
    host = url.split("://", 1)[-1].split("/", 1)[0].lower()
    for needle, name in (("youtu", "youtube"), ("tiktok", "tiktok"), ("instagram", "instagram")):
        if needle in host:
            return name
    return None


def _base_metadata(item: Any, requested: str) -> dict[str, Any]:
    url = item.url or requested
    meta = {
        "source": url,
        "video_id": item.video_id or None,
        "platform": getattr(item, "platform", None) or _platform(url),
        "title": item.title,
        "channel": item.channel,
        "duration": item.duration,
        "language": item.language,
        "transcript_source": item.source,
    }
    return {k: v for k, v in meta.items() if v is not None}


def _records(item: Any, requested: str, chunked: bool) -> Iterator[Record]:
    meta = _base_metadata(item, requested)
    vid = meta.get("video_id") or requested
    chunks = getattr(item, "chunks", None) or []
    if chunked and chunks:
        video_url = meta.get("source")
        for c in chunks:
            m = dict(meta)
            m.update({"video_url": video_url, "chunk_index": c.index, "tokens": c.tokens})
            if c.start is not None:
                m["start"] = c.start
            if c.end is not None:
                m["end"] = c.end
            if c.url:
                m["source"] = c.url  # a link to the moment this chunk starts
            yield Record(text=c.text, metadata=m, id=f"{vid}:{c.index}")
        return
    if item.text:
        yield Record(text=item.text, metadata=meta, id=str(vid))


def _fail(opts: FetchOptions, video: str, why: str) -> None:
    if not opts.continue_on_failure:
        raise TranscriptFetchError(f"{video}: {why}")
    logger.warning("TranscriptFetch: skipped %s (%s)", video, why)


def _await_job(client: TranscriptFetch, opts: FetchOptions, video: str, job_id: str) -> Any:
    """Poll an audio-transcription job until it finishes or times out."""
    deadline = time.monotonic() + opts.audio_timeout
    while True:
        t = client.transcripts.job(job_id)
        if t.status != "processing":
            return t
        if time.monotonic() >= deadline:
            _fail(opts, video, f"audio transcription still running after {opts.audio_timeout:.0f}s")
            return None
        time.sleep(opts.poll_interval)


def _start_channel_job(client: TranscriptFetch, opts: FetchOptions) -> str:
    # Without waiting for audio, a captionless video is skipped, so do not pay for it.
    transcripts: dict[str, Any] = {"mode": opts.mode if opts.wait_for_audio else "captions"}
    if opts.language:
        transcripts["language"] = opts.language
    if opts.chunks:
        transcripts["chunks"] = _chunk_sizes(opts)
    body: dict[str, Any] = {
        "channel": opts.channel,
        "max_videos": opts.max_videos,
        "transcripts": transcripts,
    }
    extra = {"tab": opts.tab, "sort": opts.sort, "since_video_id": opts.since_video_id}
    body.update({k: v for k, v in extra.items() if v is not None})
    env = client._request("POST", _CHANNEL_JOBS_PATH, body=body, idempotent=True)
    return env["data"]["id"]


def _job_page(client: TranscriptFetch, job_id: str, **query: Any) -> dict[str, Any]:
    path = f"{_CHANNEL_JOBS_PATH}/{quote(job_id, safe='')}?{urlencode(query)}"
    return client._request("GET", path)["data"]


def _cancel_channel_job(client: TranscriptFetch, job_id: str) -> None:
    try:
        client._request("DELETE", f"{_CHANNEL_JOBS_PATH}/{quote(job_id, safe='')}")
    except TranscriptFetchError as e:
        logger.warning("TranscriptFetch: could not cancel channel job %s (%s)", job_id, e)


def _await_channel_job(
    client: TranscriptFetch, opts: FetchOptions, job_id: str
) -> dict[str, Any] | None:
    """Poll until the job ends. None if it is still running after ``job_timeout``."""
    deadline = time.monotonic() + opts.job_timeout
    while True:
        try:
            job = _job_page(client, job_id, limit=1)
        except (APIConnectionError, APIError) as e:
            # A passing failure to read the job says nothing about the job.
            transient = not isinstance(e, APIError) or e.status == 429 or e.status >= 500
            if not transient or time.monotonic() >= deadline:
                raise
        else:
            if job["status"] in _JOB_ENDED:
                return job
            if time.monotonic() >= deadline:
                return None
        time.sleep(opts.poll_interval)


def _channel_job_records(client: TranscriptFetch, opts: FetchOptions) -> Iterator[Record]:
    job_id = _start_channel_job(client, opts)
    logger.info("TranscriptFetch: started channel job %s", job_id)
    try:
        job = _await_channel_job(client, opts, job_id)
    except KeyboardInterrupt:
        _cancel_channel_job(client, job_id)
        raise

    problem = None
    if job is None:
        _cancel_channel_job(client, job_id)
        problem = f"still running after {opts.job_timeout:.0f}s, so it was cancelled"
    elif job["status"] != "completed":
        err = job.get("error") or {}
        problem = f"{job['status']} {err.get('code', '')} {err.get('message', '')}".strip()
    if problem:
        problem = f"channel job {job_id}: {problem}"
        if not opts.continue_on_failure:
            raise TranscriptFetchError(problem)
        logger.warning("TranscriptFetch: %s; loading what it fetched", problem)

    loaded = False
    query: dict[str, Any] = {"limit": PAGE_SIZE}
    while True:
        page = _job_page(client, job_id, **query)
        for raw in page.get("results") or []:
            # "pending" and "processing" are left over from a job that stopped early.
            if raw.get("outcome") == "ok":
                result = BatchResult.model_validate({**raw, "platform": page.get("platform")})
                for record in _records(result, result.url or result.video_id, opts.chunks):
                    loaded = True
                    yield record
            elif raw.get("outcome") == "error":
                result = BatchResult.model_validate(raw)
                err = result.error
                why = f"{err.code}: {err.message}" if err else "no transcript"
                _fail(opts, result.url or result.video_id, why)
        if not page.get("next_cursor"):
            break
        query["cursor"] = page["next_cursor"]
    # A job that got nothing is an error, as a channel that cannot be listed is.
    if problem and not loaded:
        raise TranscriptFetchError(problem)


def iter_records(client: TranscriptFetch, opts: FetchOptions) -> Iterator[Record]:
    validate(opts)
    if opts.use_channel_job:
        yield from _channel_job_records(client, opts)
        return
    targets = _targets(client, opts)
    pending: list[tuple] = []  # (video, job_id) for audio jobs
    for start in range(0, len(targets), BATCH_SIZE):
        group = targets[start : start + BATCH_SIZE]
        try:
            resp = _batch(client, opts, group)
        except TranscriptFetchError as e:
            if not opts.continue_on_failure:
                raise
            for video in group:
                _fail(opts, video, str(e))
            continue
        for video, result in zip(group, resp.results):
            if result.outcome == "ok":
                yield from _records(result, video, opts.chunks)
            elif result.outcome == "processing" and result.job_id:
                if opts.wait_for_audio:
                    pending.append((video, result.job_id))
                else:
                    _fail(opts, video, "needs audio transcription (wait_for_audio=False)")
            else:
                err = result.error
                _fail(opts, video, f"{err.code}: {err.message}" if err else "no transcript")
    for video, job_id in pending:
        try:
            t = _await_job(client, opts, video, job_id)
        except TranscriptFetchError as e:
            _fail(opts, video, str(e))
            continue
        if t is not None and t.text:
            yield from _records(t, video, opts.chunks)
        elif t is not None:
            _fail(opts, video, "audio transcription returned no text")
