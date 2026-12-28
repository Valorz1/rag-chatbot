# The Archive — The Encyclopedia of AI

A local-first retrieval-augmented chatbot presented as a growing encyclopedia
article instead of a chat thread. Ask a question and it opens (or extends) an
article: a title, a live infobox, an auto-built table of contents, numbered
inline citations, and a References section at the bottom — answered from your
own documents first, and from Wikipedia when your archive doesn't know.

Everything runs on your machine — your model, your embeddings, your data.

![The Archive — retrieval console](https://img.shields.io/badge/local-first-d4a35a?style=flat-square) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![LlamaIndex](https://img.shields.io/badge/LlamaIndex-blue?style=flat-square) ![ChromaDB](https://img.shields.io/badge/ChromaDB-purple?style=flat-square) ![Ollama](https://img.shields.io/badge/Ollama-black?style=flat-square)

## Features

- **Encyclopedia-style reading**, not a chat log. Each question you ask becomes a numbered *section* of a growing *article* — the article title, byline, and infobox live at the top; sections and their citations accumulate below.
- **Live infobox** — voice, origin (local corpus / Wikipedia / mixed), section count, sources cited, best match score, and topic-anchor state, recomputed after every answer.
- **Auto table of contents** once an article has two or more sections, linking down to each one.
- **Numbered inline citations** — the model is prompted to cite `[1]`, `[2]`… against the retrieved chunks (or the single Wikipedia excerpt). Citations are deduplicated and renumbered globally across the whole article and link down to a **References** section with click-to-expand snippets.
- **Search-first homepage** — a Wikipedia-style search bar, topic chips, a **Random topic** button, and a rotating **Did you know?** panel of AI history facts.
- **New chat + History** — starting a new chat never destroys the old one: every article is auto-saved (in your browser's `localStorage`) as soon as it has an answer, and the nav's **History** list lets you jump back into any past article and keep extending it.
- **Notebook** — pin any individual section (☆ Pin, next to Copy) into a personal, cross-article **Notebook** — a curated save-list independent of History, with a link back to the section's original article.
- **Streaming end-to-end** — tokens render live via Server-Sent Events.
- **Three personas** — *The Archivist*, *The Curator*, *The Analyst*. Switch from the nav; each changes voice and the framing of fallback answers.
- **Topic awareness** — the article's topic is tracked and (optionally) enforced. Pronouns in follow-ups get resolved before retrieval, so "where did he die" actually pulls chunks about the *he* you were just discussing.
- **Score-gated retrieval** — chunks below `SIMILARITY_CUTOFF` are dropped. If nothing survives, we go straight to Wikipedia instead of asking the LLM to hallucinate.
- **`NOT_FOUND` sniffing** — the prompt asks the LLM to reply with a sentinel when the context isn't enough; we detect it mid-stream and silently switch to the Wikipedia fallback, never leaking the token.
- **Markdown rendering** — proper headings, lists, code blocks, blockquotes, links — sanitized via DOMPurify.
- **Copy + pin** on any section, **regenerate** on the latest one. **Export** the whole article as Markdown, or **Print** it as a clean paper-styled page.
- **Keyboard-first**: `Enter` send · `Shift+Enter` newline · `Esc` clear input · `Ctrl/⌘+K` new chat.
- **Env-var overrides** for every knob in `src/config.py`.
- **No mocks, no cloud, no telemetry** — History and Notebook stay in your browser too; nothing is sent anywhere.

## Setup

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull llama3.2:3b
   ```
2. Install Python deps (Python 3.10+):
   ```
   pip install -r requirements.txt
   ```
3. Drop your documents into `data/` — `.txt`, `.md`, `.pdf`, `.docx` all work.
4. Run the server:
   ```
   uvicorn api:app --reload
   ```
5. Open <http://localhost:8000>.

First run downloads the embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB) into
the HuggingFace cache. The server auto-loads any existing index on startup;
click **Rebuild** under Settings to (re)index from `data/`.

### Tests

Offline (no Ollama needed); the frontend checks need Node and are skipped without it:
```
python -m unittest discover -s tests -v
```

Against the real model (needs Ollama and network; uses a temporary index):
```
RUN_OLLAMA_TESTS=1 python -m unittest tests.test_integration_ollama -v
```

## How it works

```
question
   │
   ▼
┌──────────────────────────┐
│ Query rewriter (LLM)     │ ◀──── triggered only when the question is short
│  (resolves "he", "more") │       OR contains anaphoric pronouns; otherwise
└─────────────┬────────────┘       passes through untouched
              ▼
┌──────────────────────────┐
│ Chroma retrieval (top-K) │
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ Similarity postprocess   │ ◀──── drops chunks below SIMILARITY_CUTOFF
└─────────────┬────────────┘
              ▼
       ┌──────┴──────┐
   chunks?            no chunks
       │                  │
       ▼                  ▼
┌──────────────┐   ┌──────────────────────┐
│ LLM answers  │   │ Wikipedia fallback    │
│ over context │   │ (topic extracted by   │
│ + history    │   │  LLM from rewritten q)│
└──────┬───────┘   └─────────────┬────────┘
       │                          │
   NOT_FOUND? ─── yes ────────────┘
       │
       no
       │
       ▼
   stream tokens
```

The query rewriter is the part most people forget. Without it, a follow-up like
*"where did he die"* gets embedded as four context-free words and you end up
retrieving whatever chunk happens to mention death. The rewriter prepends the
topic + recent turns and asks the LLM to produce a standalone question
*before* anything touches the vector store.

A lightweight pronoun/length heuristic short-circuits the rewriter when the
question is obviously standalone — so switching topics ("tell me about
Napoleon") doesn't accidentally get rewritten into the *old* topic.

## Configuration

Every value in [`src/config.py`](src/config.py) is overridable via environment variable:

| Var | Default | Notes |
| --- | --- | --- |
| `OLLAMA_MODEL` | `llama3.2:3b` | Any Ollama-served model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | |
| `OLLAMA_TEMPERATURE` | `0.1` | |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | HuggingFace ID |
| `EMBED_DEVICE` | `cpu` | `cuda`, `mps`, etc. |
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `50` | |
| `SIMILARITY_TOP_K` | `5` | Chunks retrieved per query |
| `SIMILARITY_CUTOFF` | `0.6` | Score floor (`exp(-distance)`) before falling back to Wikipedia |
| `LEXICAL_MATCH_FLOOR` | `0.5` | Lower floor for chunks containing every meaningful word of the question |
| `MAX_HISTORY_TURNS` | `6` | Past turns shown to the LLM |
| `CHROMA_PERSIST_DIR` | `./chromadb_data` | Root for isolated index-generation stores |
| `WIKI_SUMMARY_CHARS` | `800` | Truncation for fallback summaries |

## API

| Method | Path | Body / notes |
| --- | --- | --- |
| `GET` | `/` | Serves the UI |
| `GET` | `/status` | `{status, index_loaded, model, documents, chunks}` |
| `GET` | `/personas` | List of available personas + the default |
| `POST` | `/load-index` | Load the persisted index from disk |
| `POST` | `/build-index` | Rebuild from `data/`; the old index stays if the rebuild fails |
| `POST` | `/chat` | `{question, history?, stream?, persona?, topic?, stay_on_topic?}` |

With `stream: true`, `/chat` returns SSE events:
- `{type: "delta", text: "..."}` — token deltas
- `{type: "done", sources: [...], used_wikipedia: bool}` — the answer is complete; the UI unlocks here. Each source is `{text, score, file, url}` — `url` is set for Wikipedia-derived sources and empty for local document chunks. Sources are numbered in the order they were given to the LLM, and the system prompt asks the model to cite them inline as `[1]`, `[2]`, etc.
- `{type: "suggestions", suggestions: [...]}` — up to 2 follow-up questions, sent after `done` (empty when nothing was found, or when a newer question arrived first)
- `{type: "error", message: "..."}` — surfaced over the stream so the UI can show it

## Project layout

```
api.py              FastAPI server, lifespan, SSE streaming
src/
  config.py         Env-overridable settings
  indexer.py        Build / load isolated Chroma generations (activate only after validation)
  chatbot.py        Personas, query rewriter, retrieval, score gating, inline citations, Wikipedia fallback, streaming
  wikipedia_tool.py Wikipedia API wrapper
static/index.html   The Archive — encyclopedia-style UI: search-first home, live infobox,
                     auto TOC, numbered citations, References, print stylesheet
static/css/styles.css
                     Page styles (Fraunces + JetBrains Mono)
static/js/app.js     Chat, history, notebook, streaming, and citation behavior
                     (markdown via marked.js + DOMPurify)
data/               Drop documents here
chromadb_data/      Persisted vectors (auto-created, gitignored)
```

## License

MIT. Do what you want with it.
