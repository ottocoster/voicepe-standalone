# voicepe-standalone

Turn a [Home Assistant Voice PE](https://www.home-assistant.io/voice-pe/) puck into a fully local
voice assistant — **no Home Assistant server, no cloud**. One Python script connects directly
to the device over the ESPHome native API, transcribes your speech, sends it to a local LLM,
and streams the spoken reply back through the puck's speaker.

## Why

The Voice PE is a great piece of hardware, but the stock setup pipes everything through Home
Assistant (and often through cloud services for STT/TTS/LLM). This repo skips the middleman:

- **Local-only.** Whisper for STT, Piper for TTS, your own LLM endpoint (Ollama by default).
  Audio never leaves your network.
- **Low latency.** Sentence-chunked TTS streaming — the device starts speaking as soon as the
  first sentence of the LLM reply is synthesized, while the rest is still being generated.
- **Tiny.** A single ~500-line script with PEP 723 inline dependencies — `uv run` and you're
  off; no virtualenv to manage.
- **Hackable.** Wake-word handling stays on the device; everything after that is plain Python
  you can swap out (different LLM, different voice, route intents to your smart-home setup,
  whatever).

## Pipeline

```
Voice PE puck                  this script                       you
─────────────                  ───────────                       ───
wake word ────────────────►   capture start
mic audio ────────────────►   silero-vad → end-of-utterance
                               faster-whisper → text
                               OpenAI-compatible chat (streaming)
                               Piper TTS, sentence by sentence
                              ◄──────────────── chunked WAV URL
speaker  ◄────────────────    (device fetches & plays)
```

## Requirements

- A Home Assistant Voice PE on your LAN, with its **Noise PSK** (the base64 key shown in
  ESPHome / the device's API encryption settings).
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv` or see the uv docs).
- An OpenAI-compatible chat endpoint. The default config points at a local
  [Ollama](https://ollama.com) running `llama3.2`, but anything that speaks the OpenAI
  `/v1/chat/completions` streaming protocol works.
- macOS or Linux. CPU-only is fine; the defaults (Whisper `small` int8, Piper medium voice)
  run comfortably on a laptop.

## Setup

```sh
git clone <this repo>
cd voicepe-standalone
cp .env.example .env
$EDITOR .env       # set VOICE_HOST and VOICE_PSK
```

Download a Piper voice into `models/` (the script defaults to `en_US-lessac-medium`):

```sh
mkdir -p models && cd models
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

(Other voices: browse <https://huggingface.co/rhasspy/piper-voices> and point `PIPER_MODEL`
at the `.onnx` file.)

If you're using Ollama, pull the model once:

```sh
ollama pull llama3.2
```

## Run

```sh
uv run voice_listen.py
```

First run downloads the Whisper and silero-vad models (~500 MB total, cached afterwards). When
you see `👂 Listening.`, say the wake word (**"Okay Nabu"** by default — configured on the
device, not in this script) followed by your command. Ctrl+C to exit.

## Configuration

All knobs live in `.env` (see [`.env.example`](.env.example)). Shell env vars override the file.

| Variable | Default | Notes |
|---|---|---|
| `VOICE_HOST` | — | Required. IP or hostname of the puck. |
| `VOICE_PSK` | — | Required. Base64 Noise PSK from the device. |
| `WHISPER_MODEL` | `small` | Any faster-whisper model name (`tiny`, `base`, `small`, `medium`, `large-v3`…). |
| `PIPER_MODEL` | `models/en_US-lessac-medium.onnx` | Absolute path to a Piper `.onnx` voice. |
| `TTS_PORT` | `8765` | Local port the script serves the chunked WAV from. |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible endpoint. |
| `LLM_MODEL` | `llama3.2` | Model name passed in the chat request. |
| `LLM_API_KEY` | *(empty)* | Sent as `Authorization: Bearer …` if set. |
| `LLM_SYSTEM_PROMPT` | concise-voice-assistant prompt | Steers the LLM toward TTS-friendly replies. |
| `LLM_TIMEOUT_S` | `30` | Total HTTP timeout for the LLM call. |

The script also has two timing constants near the top of [`voice_listen.py`](voice_listen.py):
`MAX_CAPTURE_SECONDS` (hard cap on a single utterance) and `SILENCE_MS` (trailing silence
that ends capture).

## How it works

1. Connects to the puck with `aioesphomeapi` and subscribes to its voice-assistant events.
   Wake-word detection runs on the device.
2. On wake, the puck streams 16 kHz PCM. Each frame is fed to `silero-vad`; 1 s of trailing
   silence (or a 15 s hard cap) ends capture.
3. The buffered PCM goes to `faster-whisper` (in a thread-pool executor so the asyncio loop
   stays responsive).
4. The transcript is sent to the LLM with `stream=true`. As content deltas arrive, the script
   accumulates until it sees sentence-ending punctuation, hands that sentence to Piper, and
   pushes the synthesized PCM into a queue.
5. A small aiohttp server serves the queue as a single chunked WAV. Its URL is handed to the
   device via `VOICE_ASSISTANT_TTS_END` — the device fetches and starts playing while the
   rest of the reply is still streaming in.

## Limitations

- English only as configured (Whisper and the system prompt are pinned to English; change
  `language="en"` in `_transcribe` and the prompt to switch).
- One device per script instance.
- No intent handling — every utterance goes to the LLM verbatim. If you want it to actually
  control lights/etc., wire that into the LLM's tool calling or pre-filter in `on_stop`.
