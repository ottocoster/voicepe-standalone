# voicepe-standalone

Turn a [Home Assistant Voice PE](https://www.home-assistant.io/voice-pe/) puck into a
[GPT-Live](https://developers.openai.com/api/docs/guides/live) voice assistant — **no Home
Assistant server**. One Python script connects directly to the device over the ESPHome native
API, forwards the microphone to GPT-Live, and streams the spoken reply back through the puck's
speaker. Reasoning and web search are delegated to a backend model (GPT-5.6 Sol by default).

## Why

The Voice PE is a great piece of hardware, but the stock setup pipes everything through Home
Assistant and a chained STT → LLM → TTS pipeline. This repo skips the middleman and the chain:

- **One model for the conversation.** GPT-Live listens, decides when you're done talking, and
  speaks — no separate Whisper/Piper stages, no local VAD tuning.
- **Full duplex.** The puck keeps listening while it talks, so you can cut the assistant off
  mid-sentence and it stops and listens, like on a phone call.
- **A real model behind it.** The backend is any Responses model; the default is GPT-5.6 Sol
  with web search on, so "what's the weather" actually works.
- **Low latency.** The mic stream goes straight to GPT-Live while you speak; the reply is
  streamed to the puck as a chunked WAV, so playback starts on the first audible chunk.
- **Tiny.** A single script with PEP 723 inline dependencies — `uv run` and you're off.
- **Hackable.** Wake-word handling stays on the device; everything after that is plain Python
  (different voice, different backend model, extra tools, etc.).

## Pipeline

```
Voice PE puck                  this script                         OpenAI
─────────────                  ───────────                         ──────
wake word ────────────────►   open Live session ────────────────►  gpt-live-1
mic audio (16 kHz PCM) ───►   forwarded as-is, for the ─────────►    │ turn taking, speech,
  (echo-cancelled,            whole conversation                     │ interruptions
   keeps streaming)                                                   │ delegates reasoning to
                                                                      ▼
                                                                    gpt-5.6-sol (+ web search)
                              audible reply audio ◄─────────────── output audio (16 kHz PCM)
                              → one chunked WAV URL,
                                played as an announcement
speaker  ◄────────────────    (device fetches & plays)
```

## Requirements

- A Home Assistant Voice PE on your LAN, with its **Noise PSK** (the base64 key shown in
  ESPHome / the device's API encryption settings).
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv` or see the uv docs).
- An OpenAI API key with access to `gpt-live-1` and the backend model.
- macOS or Linux. Nothing runs locally except the script itself.

## Setup

```sh
git clone <this repo>
cd voicepe-standalone
cp .env.example .env
$EDITOR .env       # set VOICE_HOST, VOICE_PSK and OPENAI_API_KEY
```

## Run

```sh
uv run voice_listen.py
```

When you see `👂 Listening.`, say the wake word (**"Okay Nabu"** by default — configured on the
device, not in this script) followed by your question. Ctrl+C to exit.

## Configuration

All knobs live in `.env` (see [`.env.example`](.env.example)). Shell env vars override the file.

| Variable | Default | Notes |
|---|---|---|
| `VOICE_HOST` | — | Required. IP or hostname of the puck. |
| `VOICE_PSK` | — | Required. Base64 Noise PSK from the device. |
| `OPENAI_API_KEY` | — | Required. |
| `LIVE_MODEL` | `gpt-live-1` | The voice model. |
| `LIVE_VOICE` | `marin` | Any GPT-Live voice (`quartz`, `vesper`, `meridian`, …). |
| `LIVE_INSTRUCTIONS` | assistant prompt for the mode | Conversation style, interruptions and when to delegate. |
| `BACKEND_MODEL` | `gpt-5.6-sol` | Any Responses model. |
| `BACKEND_REASONING_EFFORT` | `low` | `none`, `low`, `medium`, `high`, `xhigh` — higher is slower. |
| `BACKEND_WEB_SEARCH` | `1` | Set `0` to remove the `web_search` tool. |
| `BACKEND_INSTRUCTIONS` | concise-facts prompt | Backend prompt; keep task rules here. |
| `DUPLEX` | `1` | Full duplex: keep the mic open while the reply plays, so you can interrupt. Set `0` for the half-duplex mode below (mic stops while the puck talks). |
| `CONTINUE_CONVERSATION` | `1` | Half-duplex only. Reopen the puck's mic after each reply, so you can follow up without the wake word. Set `0` to require the wake word every time. |
| `TTS_PORT` | `8765` | Local port the script serves the reply WAV from. |

Timing constants near the top of [`voice_listen.py`](voice_listen.py): `NO_SPEECH_TIMEOUT_S`, `FOLLOWUP_TIMEOUT_S`,
`REPLY_WAIT_S`, `RESPONSE_TIMEOUT_S`, `OUTPUT_IDLE_S`, `BACKEND_GRACE_S`, `MAX_TURN_S`, `HISTORY_TTL_S`,
and for duplex mode `CONVERSATION_IDLE_S` and `MAX_CONVERSATION_S`.

## How it works

1. Connects to the puck with `aioesphomeapi` and subscribes to its voice-assistant events.
   Wake-word detection runs on the device.
2. On wake, a GPT-Live WebSocket session is started (`audio/pcm` at 16 kHz, which is exactly
   what the puck streams, so no resampling). Mic audio is buffered until `session.started`
   and then forwarded as `session.input_audio.append`.
3. GPT-Live streams output audio continuously, silence included. The script gates on
   loudness: leading silence is dropped, and the first audible chunk opens a chunked WAV
   stream for the puck. After that the stream is continuous, pauses included, because the
   puck's decoder stops on a stalled stream.
4. When the model delegates (`session.delegation.created`), the backend's nested Responses
   events are tracked so the session is not ended while work is in flight, and the model gets
   a grace period after completion to speak the result.

### Full duplex (default)

The trick is to never tell the puck's voice assistant that you've stopped talking. Its
firmware streams the mic for as long as it stays in its "listening" state, and the reply
events (`STT_VAD_END`, `TTS_END`) are what move it out of that state. So:

5. The WAV stream is played with a plain media-player command (`announcement=True`), the
   same playback path `TTS_END` would trigger, but without touching the voice-assistant state.
   The mic keeps streaming to GPT-Live while the puck talks.
6. The Voice PE's XMOS audio processor removes the puck's own speech from the mic signal
   (acoustic echo cancellation, using the speaker signal as reference), so GPT-Live hears
   you, not itself. When you talk over it, GPT-Live stops speaking and listens; the WAV stream
   carries on with silence, so the puck goes quiet after its small playback buffer drains.
7. One Live session and one WAV stream last for the whole conversation. Once neither side
   has spoken for `CONVERSATION_IDLE_S` and no backend work is pending, the announcement is
   stopped, the puck gets `RUN_END` (mic off, back to wake-word mode), and the session is
   closed gracefully. Saying the wake word or pressing the button mid-conversation hangs up
   immediately.
8. The ring LEDs stay in "listening" for the whole conversation, since the puck is always
   listening. (The "replying" LED would also arm the on-device "stop" word, which hangs up
   the whole conversation instead of letting you interrupt.)

### Half duplex (`DUPLEX=0`)

5. On the first audible chunk the puck's mic is stopped (`STT_VAD_END`) and the WAV URL is
   handed over with `TTS_END`.
6. Once the reply has been quiet for `OUTPUT_IDLE_S` with no backend work pending, the WAV
   stream is closed, the puck gets `RUN_END`, and the session is closed gracefully
   (`session.close` → `session.closed`, which carries the billed seconds). A turn with no
   reply gets only `RUN_END` (no `STT_VAD_END`), which matters: the firmware ignores a
   `RUN_END` that lands while it is still stopping the mic, and would stay stuck waiting.
7. `INTENT_END` carries `continue_conversation=1`, so when playback finishes the puck reopens
   its mic without a wake word and the script starts a new session for the follow-up. If you
   say nothing for `FOLLOWUP_TIMEOUT_S`, or the model has nothing to say back within
   `REPLY_WAIT_S` of you finishing (e.g. after "thanks"), the puck goes back to waiting for
   the wake word.

In both modes, the transcripts of recent exchanges (last 5 minutes) are passed as `input`
history to each new session, so a new wake word picks up where you left off.

## Cost

GPT-Live is billed per second of session (about $0.05/min at the time of writing). In duplex
mode the session stays open for the whole conversation, plus `CONVERSATION_IDLE_S` of silence
at the end (capped at `MAX_CONVERSATION_S`); in half-duplex mode a typical turn is 5–10 s.
Backend tokens and web-search calls are billed separately at the backend model's rates.
Sessions are opened per wake word, so nothing is billed while idle.

## Limitations

- **Echo at high volume.** The XMOS echo canceller is good but not perfect. If the assistant
  interrupts itself or answers its own words, turn the puck's volume down or use `DUPLEX=0`.
- **Background speech.** In duplex mode the mic is open for the whole conversation, so a TV
  or other people talking can keep it going or get answered. It hangs up after
  `CONVERSATION_IDLE_S` of quiet, or at `MAX_CONVERSATION_S`.
- **Half-duplex mode** can't be interrupted. Each reply ends the Live session, and the
  follow-up turn is a new session seeded with the recent transcript.
- The Live session start adds roughly 1–2 s, but it overlaps with you speaking, so the reply
  usually starts within about a second of you finishing.
- English by default (set in `LIVE_INSTRUCTIONS`).
- One device per script instance.
- No custom tools yet — add `function` entries to `delegation.responses.tools` in
  `_session_config` and handle the nested `response.output_item.done` events to wire in your
  smart-home setup.
