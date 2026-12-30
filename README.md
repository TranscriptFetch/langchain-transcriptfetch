# langchain-transcriptfetch

A LangChain document loader for [TranscriptFetch](https://transcriptfetch.com/?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch): transcripts of YouTube, TikTok and Instagram videos, from a single link to whole channels, playlists and searches, split server-side into embedding-sized chunks with a link to the moment each one starts.

```bash
pip install -U langchain-transcriptfetch
export TRANSCRIPTFETCH_API_KEY="tf_live_..."   # free key: https://transcriptfetch.com
```

## Load a few videos

```python
from langchain_transcriptfetch import TranscriptFetchLoader

docs = TranscriptFetchLoader([
    "https://www.youtube.com/watch?v=aircAruvnKk",
    "https://www.tiktok.com/@user/video/7428000000000000000",
]).load()
```

One Document per video. `metadata` holds `source` (the video URL), `title`, `channel`, `platform`, `duration`, `language` and `transcript_source` (`captions` or `audio`).

## A whole channel, chunked for RAG

```python
docs = TranscriptFetchLoader(channel="@3blue1brown", max_videos=20, chunks=True).load()

docs[0].metadata
# {'source': 'https://www.youtube.com/watch?v=aircAruvnKk&t=4s',
#  'video_url': 'https://www.youtube.com/watch?v=aircAruvnKk',
#  'chunk_index': 0, 'start': 4.22, 'end': 114.23, 'tokens': 400,
#  'title': 'But what is a neural network? | Deep learning chapter 1', ...}
```

With `chunks=True` the transcript is split by the API between caption lines (never mid-word), with a small overlap, so you can skip the text splitter. `source` links to the exact moment, which makes citations in answers clickable. Tune the size with `chunk_tokens` (100 to 2000, default 500) and `chunk_overlap` (0 to 200, default 50).

```python
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

store = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings())
hits = store.similarity_search("what does a neuron hold?", k=3)
for h in hits:
    print(h.metadata["source"], h.page_content[:80])
```

## Languages, tabs and filters

```python
TranscriptFetchLoader("https://youtu.be/aircAruvnKk", language="es")
TranscriptFetchLoader(channel="@3blue1brown", tab="shorts", sort="popular")
TranscriptFetchLoader(search="linear algebra", upload_date="year", duration="medium", captions=True)
```

- `language` is a caption language code such as `"es"`, or `"original"` for the spoken one. YouTube and TikTok only, so keep Instagram and file URLs out of a load that sets it. A video without that language is skipped and costs nothing.
- For a channel: `tab` (`"videos"`, `"shorts"`, `"live"`) and `sort` (`"newest"`, `"popular"`, `"oldest"`) are YouTube only.
- `query` searches inside a YouTube channel and loads the videos that match. Leave `tab` and `sort` unset with it.
- `since_video_id` loads only the channel's videos newer than that one, so a later run picks up new uploads. It needs newest-first order.
- For a YouTube search: `sort` (`"relevance"`, `"views"`), `upload_date`, `duration` and `captions=True`.

## Large channels: channel jobs (beta)

```python
docs = TranscriptFetchLoader(
    channel="@3blue1brown", max_videos=500, chunks=True,
    use_channel_job=True, job_timeout=7200,
).load()
```

With `use_channel_job=True` the API lists and fetches the channel as one [channel job](https://transcriptfetch.com/docs/channel-jobs?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch). The loader waits for it to end, then yields every result, so no Documents arrive before then. It is off by default.

- `max_videos` still caps the load (default 25). A job takes up to 1,000 videos on Free, Basic and Pro (one job at a time), and 25,000 on Mega and Scale (two).
- It costs what the default way costs: 1 credit per listing page and 1 per caption transcript. With `mode="auto"` (the default) a channel job can use AI transcription credits, as loading does today: 1 per started 5 minutes of audio for a video without captions. `mode="captions"` never does, and neither does `wait_for_audio=False`.
- `job_timeout` is in seconds (default 3600). A job still running then is cancelled, and what it finished is loaded with a warning. With `continue_on_failure=False` it raises instead.
- A job that fails also loads what it finished; one that failed with nothing raises.
- A video gets the same Document `id` and metadata as when the channel is loaded the default way.
- `query` cannot be used with a channel job.

## Sources

Pass exactly one:

| Argument | What it loads |
|---|---|
| `videos` | A URL or ID, or a list: YouTube, TikTok, Instagram, or a direct audio or video file URL |
| `channel` | A YouTube channel (`@handle`, URL or ID), or a TikTok or Instagram profile URL |
| `playlist` | A YouTube or TikTok playlist |
| `search` | A keyword search; YouTube unless `search_platform="tiktok"` or `"instagram"` |

Listings are capped at `max_videos` (default 25).

## Options

- `mode="auto"` (default) reads captions and transcribes the audio when a video has none, which most TikToks and Reels need. `mode="captions"` never transcribes, so captionless videos are skipped and cost nothing.
- `wait_for_audio=True` (default) waits for audio transcriptions to finish (`audio_timeout`, default 900 seconds each).
- `continue_on_failure=True` (default) logs and skips a video that fails instead of raising.
- `api_key` and `base_url` override the environment.

`lazy_load()` streams Documents as they arrive, and `alazy_load()` / `aload()` work too. Transcripts are fetched 50 at a time.

## Billing

A transcript or a listing page costs 1 credit, audio transcription 1 credit per started 5 minutes of audio, and failed requests are free. Every new account gets 50 free credits, no card needed. See [pricing](https://transcriptfetch.com/pricing?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch).

## More

The API behind the loader: [YouTube transcript API](https://transcriptfetch.com/youtube-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch), [TikTok transcript API](https://transcriptfetch.com/tiktok-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch) and [Instagram transcript API](https://transcriptfetch.com/instagram-transcript-api?utm_source=github&utm_medium=integration&utm_campaign=langchain-transcriptfetch).

## License

MIT
