# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "aioesphomeapi>=24",
#   "openai[realtime]>=3.14",
#   "aiohttp>=3.9",
# ]
# ///
"""Turn a Home Assistant Voice PE into a GPT-Live voice assistant.

Usage:
    uv run voice_listen.py

Ctrl+C to exit. Speak the wake word ("Okay Nabu" by default), then talk.

Per wake word, one GPT-Live session is opened over WebSocket. The puck's 16 kHz
microphone stream is forwarded straight to GPT-Live, which handles turn taking and
speech, and delegates reasoning (and web search) to a Responses backend model
(GPT-5.6 Sol by default). The spoken reply comes back as PCM and is streamed to
the puck as a chunked WAV, so playback starts on the first audible chunk.

By default the conversation is full duplex: the puck's mic keeps streaming while
the reply plays, so you can interrupt. DUPLEX=0 restores half duplex.
"""
from __future__ import annotations

import asyncio
import base64
import math
import os
import signal
import socket
import struct
import time
import uuid
from array import array
from pathlib import Path
from typing import Any

from aiohttp import web
from openai import AsyncOpenAI

from aioesphomeapi import APIClient, MediaPlayerCommand, MediaPlayerInfo, VoiceAssistantEventType as E


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader: KEY=VALUE per line, # comments, optional surrounding quotes.

    Existing environment variables win, so shell overrides still work.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.split("#", 1)[0].strip() if not value.strip().startswith(("'", '"')) else value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv(Path(__file__).parent / ".env")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"❌ {name} not set — put it in .env (see .env.example)")
    return value


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no", "")


HOST = _require("VOICE_HOST")
PSK = _require("VOICE_PSK")
_require("OPENAI_API_KEY")  # read by the openai SDK
TTS_PORT = int(os.environ.get("TTS_PORT", "8765"))

# Full duplex: one Live session per wake word, the puck's mic stays open while the
# reply plays, so you can interrupt. Relies on the puck's echo cancellation.
DUPLEX = _flag("DUPLEX", "1")

LIVE_MODEL = os.environ.get("LIVE_MODEL", "gpt-live-1")
LIVE_VOICE = os.environ.get("LIVE_VOICE", "marin")
_TURN_POLICY_DUPLEX = (
    "Backchannel policy: Use backchannels sparingly. Stay quiet while the user is "
    "speaking unless a brief acknowledgment helps.\n\n"
    "Interruption policy: Stop speaking when the user interrupts. Listen to what they "
    "say.\n\n"
    "Ending policy: When the user is done, for example after thanks or goodbye, reply "
    "in a few words and then stay silent. The speaker hangs up after a few seconds of "
    "silence.\n\n"
)
_TURN_POLICY_HALF = (
    "Backchannel policy: Do not use backchannels. Stay silent while the user is "
    "speaking; the speaker cannot hear you until you give your full reply.\n\n"
    "Interruption policy: The user cannot interrupt you. Finish your reply, then stop "
    "and do not add anything.\n\n"
)
LIVE_INSTRUCTIONS = os.environ.get(
    "LIVE_INSTRUCTIONS",
    "You are a voice assistant on a smart speaker. Speak English unless the user asks "
    "to switch. Be clear, direct and brisk: one or two short sentences for routine "
    "questions.\n\n"
    + (_TURN_POLICY_DUPLEX if DUPLEX else _TURN_POLICY_HALF)
    + "Delegation policy:\n"
    "Backend tools:\n"
    "- Reasoning: answer questions that need careful thought or detailed knowledge.\n"
    "- Web search: look up current information such as news, weather, prices and "
    "facts that may have changed.\n\n"
    "Delegate to the backend when:\n"
    "- The request needs current information or careful reasoning.\n\n"
    "Do not delegate to the backend when:\n"
    "- You can answer from general knowledge or the conversation.\n"
    "- You need a brief clarification to understand the request.\n\n"
    "Delegate before giving an answer that depends on backend work. "
    "Do not guess the result while waiting.",
)

BACKEND_MODEL = os.environ.get("BACKEND_MODEL", "gpt-5.6-sol")
BACKEND_REASONING_EFFORT = os.environ.get("BACKEND_REASONING_EFFORT", "low")
BACKEND_WEB_SEARCH = _flag("BACKEND_WEB_SEARCH", "1")
BACKEND_INSTRUCTIONS = os.environ.get(
    "BACKEND_INSTRUCTIONS",
    "You are the reasoning backend for a voice assistant in a live spoken "
    "conversation. Transcripts may contain mistakes; use the latest context. "
    "Return the relevant facts in one to three short plain-prose sentences suitable "
    "for speech — no markdown, lists, URLs or emoji. Use confirmed values; do not "
    "invent results.",
)

CONTINUE_CONVERSATION = _flag("CONTINUE_CONVERSATION", "1")  # half-duplex only

SAMPLE_RATE = 16000  # the Voice PE streams 16 kHz mono PCM16; GPT-Live speaks the same
SPEECH_RMS = 100            # output chunks quieter than this count as silence
NO_SPEECH_TIMEOUT_S = 8.0   # wake word but nobody talks → give up
FOLLOWUP_TIMEOUT_S = 5.0    # same, for the follow-up turn after a reply
REPLY_WAIT_S = 4.0          # user stopped talking, no reply or backend work started → done
RESPONSE_TIMEOUT_S = 15.0   # hard cap on waiting for a reply without backend work
OUTPUT_IDLE_S = 1.2         # silence after the reply started, with no backend work → done
BACKEND_GRACE_S = 4.0       # after backend work completes, give the model this long to speak
MAX_TURN_S = 90.0           # hard cap on one wake-word turn
CONVERSATION_IDLE_S = 8.0   # duplex: nobody has spoken for this long, no backend work → hang up
MAX_CONVERSATION_S = 300.0  # duplex: hard cap on one wake-word conversation
CLOSE_TIMEOUT_S = 5.0       # how long to wait for session.closed
HISTORY_TTL_S = 300.0       # seed the next session with exchanges younger than this
HISTORY_MAX = 10            # ...and at most this many messages

_client: APIClient | None = None
_openai: AsyncOpenAI | None = None
_tts_streams: dict[str, asyncio.Queue[bytes | None]] = {}
_local_ip: str = ""
_media_player_key: int | None = None
_turn: Turn | None = None
_history: list[tuple[float, str, str]] = []  # (monotonic time, role, text)


class Turn:
    """State for one GPT-Live session: a single exchange in half-duplex mode, the
    whole wake-word conversation in duplex mode."""

    def __init__(self, conversation_id: str, followup: bool) -> None:
        self.conversation_id = conversation_id
        self.followup = followup
        self.t0 = time.monotonic()
        self.t_started: float | None = None
        self.started = asyncio.Event()
        self.finalized = asyncio.Event()
        self.end_requested = asyncio.Event()
        self.end_reason = ""
        self.mic_open = True
        self.mic_audio: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.user_text = ""
        self.last_user_delta = 0.0     # when the last input transcript fragment arrived
        self.assistant_text = ""
        self.transcript: list[list[str]] = []  # [role, text] segments, in speaking order
        self.speaking = False          # assistant has produced audible output
        self.last_delta = 0.0          # when the last output chunk arrived
        self.last_activity = 0.0       # last user speech, audible reply or backend event
        self.silent_ms = 0.0           # trailing silence received since last audible chunk
        self.output_bytes = 0
        self.pending_delegations: set[str] = set()
        self.quiet_after = 0.0         # do not treat silence as "done" before this
        self.tts_key: str | None = None
        self.tts_queue: asyncio.Queue[bytes | None] | None = None
        self.device_done = False
        self.task: asyncio.Task | None = None

    def request_end(self, reason: str) -> None:
        if not self.end_requested.is_set():
            self.end_reason = reason
            self.end_requested.set()


def _wav_stream_header(sample_rate: int, channels: int, sample_width: int) -> bytes:
    """WAV header with placeholder RIFF/data sizes, suitable for chunked streaming.

    ffmpeg (and the ESPHome audio pipeline on top of it) accepts the max-u32
    placeholder and reads until EOF.
    """
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        + b"fmt " + struct.pack(
            "<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, sample_width * 8
        )
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    )


def _rms(pcm: bytes) -> float:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _local_ip_for(target: str) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target, 1))
        return s.getsockname()[0]
    finally:
        s.close()


async def _tts_handler(request: web.Request) -> web.StreamResponse:
    token = request.match_info["token"]
    queue = _tts_streams.pop(token, None)
    if queue is None:
        return web.Response(status=404, text="gone")
    resp = web.StreamResponse(status=200, headers={"Content-Type": "audio/wav"})
    resp.enable_chunked_encoding()
    await resp.prepare(request)
    total = 0
    while True:
        chunk = await queue.get()
        if chunk is None:
            break
        await resp.write(chunk)
        total += len(chunk)
    await resp.write_eof()
    print(f"📤 Served TTS {token} ({total} bytes) to {request.remote}", flush=True)
    return resp


async def _start_http_server() -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/tts/{token}.wav", _tts_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", TTS_PORT)
    await site.start()
    print(f"🌐 TTS server listening on http://{_local_ip}:{TTS_PORT}", flush=True)
    return runner


def _recent_history() -> list[dict[str, Any]]:
    cutoff = time.monotonic() - HISTORY_TTL_S
    items = []
    for _, role, text in [h for h in _history if h[0] >= cutoff][-HISTORY_MAX:]:
        ctype = "input_text" if role == "user" else "output_text"
        items.append({"type": "message", "role": role, "content": [{"type": ctype, "text": text}]})
    return items


def _session_config() -> dict[str, Any]:
    responses: dict[str, Any] = {
        "model": BACKEND_MODEL,
        "instructions": BACKEND_INSTRUCTIONS,
        "reasoning": {"effort": BACKEND_REASONING_EFFORT},
        "tool_choice": "auto",
    }
    if BACKEND_WEB_SEARCH:
        responses["tools"] = [{"type": "web_search"}]
    cfg: dict[str, Any] = {
        "model": LIVE_MODEL,
        "instructions": LIVE_INSTRUCTIONS,
        "audio": {
            "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
            "output": {"voice": LIVE_VOICE},
        },
        "delegation": {"type": "responses", "responses": responses},
    }
    history = _recent_history()
    if history:
        cfg["input"] = history
    return cfg


# ---------------------------------------------------------------- device side


def _send(event: E, data: dict[str, str] | None = None) -> None:
    assert _client is not None
    _client.send_voice_assistant_event(event, data)


def _stop_mic(turn: Turn) -> None:
    """Tell the puck the user is done talking; it stops streaming the mic."""
    if not turn.mic_open:
        return
    turn.mic_open = False
    turn.mic_audio.put_nowait(None)
    _send(E.VOICE_ASSISTANT_STT_VAD_END)
    _send(E.VOICE_ASSISTANT_STT_END, {"text": turn.user_text.strip()})
    _send(E.VOICE_ASSISTANT_INTENT_START)
    # continue_conversation=1 makes the puck reopen its mic (no wake word) once
    # playback finishes. Only when there is a reply to play, or it would loop.
    cont = CONTINUE_CONVERSATION and turn.speaking
    _send(E.VOICE_ASSISTANT_INTENT_END, {
        "conversation_id": turn.conversation_id,
        "continue_conversation": "1" if cont else "0",
    })


def _start_playback(turn: Turn) -> None:
    """Open the chunked WAV stream and hand its URL to the puck."""
    key = uuid.uuid4().hex
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    _tts_streams[key] = queue
    queue.put_nowait(_wav_stream_header(SAMPLE_RATE, 1, 2))
    turn.tts_key, turn.tts_queue = key, queue
    url = f"http://{_local_ip}:{TTS_PORT}/tts/{key}.wav"
    if DUPLEX:
        # TTS_END would move the voice assistant out of its streaming-microphone
        # state. Playing the stream on the media player directly, as the same kind
        # of announcement, leaves the mic streaming underneath it.
        assert _client is not None and _media_player_key is not None
        _client.media_player_command(_media_player_key, media_url=url, announcement=True)
    else:
        _send(E.VOICE_ASSISTANT_TTS_START, {"text": ""})
        _send(E.VOICE_ASSISTANT_TTS_END, {"url": url})
    print(f"🔊 Streaming reply via {url} (+{time.monotonic() - turn.t0:.2f}s)", flush=True)


def _finish_device_turn(turn: Turn) -> None:
    """Close the reply stream and put the puck back to idle. Idempotent."""
    if turn.device_done:
        return
    turn.device_done = True
    if DUPLEX or not turn.speaking:
        # Mic still streaming. Do NOT send STT_VAD_END here: it puts the puck into a
        # transient stop-microphone state in which the RUN_END right behind it is
        # ignored, leaving the device stuck in AWAITING_RESPONSE. RUN_END alone,
        # sent while the mic is streaming, makes the firmware stop the mic and go idle.
        turn.mic_open = False
        turn.mic_audio.put_nowait(None)
    if DUPLEX and turn.speaking:
        # Cut off whatever is still buffered (e.g. the user said the wake word or
        # pressed the button mid-reply); RUN_END does not stop an announcement.
        assert _client is not None and _media_player_key is not None
        _client.media_player_command(_media_player_key, command=MediaPlayerCommand.STOP, announcement=True)
    if turn.tts_queue is not None:
        turn.tts_queue.put_nowait(None)
        turn.tts_queue = None
    elif turn.tts_key is not None:
        _tts_streams.pop(turn.tts_key, None)
    if _turn is turn:
        _send(E.VOICE_ASSISTANT_RUN_END)


async def on_start(conversation_id, flags, audio_settings, wake_word_phrase):
    global _turn
    # The puck restarts the pipeline with the conversation_id we gave it; some
    # firmware still sets the wake-word flag on that restart, so key on the id.
    followup = bool(conversation_id) and _turn is not None and conversation_id == _turn.conversation_id
    if followup:
        print(f"\n🔁 Follow-up: puck is listening again (conv_id={conversation_id!r})", flush=True)
    else:
        print(
            f"\n🎙️  Wake word detected: {wake_word_phrase!r}  "
            f"(flags={flags:#06b}, audio_settings={audio_settings}, conv_id={conversation_id!r})",
            flush=True,
        )
    if _turn is not None:
        _turn.request_end("new turn")
    _send(E.VOICE_ASSISTANT_RUN_START)
    _send(E.VOICE_ASSISTANT_STT_VAD_START)
    _send(E.VOICE_ASSISTANT_STT_START)
    turn = Turn(conversation_id or uuid.uuid4().hex, followup)
    _turn = turn
    turn.task = asyncio.create_task(_run_turn(turn))
    return 0  # API audio — port is ignored


async def on_audio(data: bytes, data2: bytes | None = None) -> None:
    turn = _turn
    if turn is None or not turn.mic_open:
        return
    turn.mic_audio.put_nowait(data)


async def on_announcement_finished(msg) -> None:
    print(f"🔈 Puck finished playing (success={getattr(msg, 'success', '?')})", flush=True)


async def on_stop(abort: bool) -> None:
    turn = _turn
    if turn is None or turn.end_requested.is_set():
        return
    if abort or DUPLEX:
        # In duplex mode the mic only stops when the user ends the conversation on
        # the device (wake word, button); nothing is left to listen for.
        print("🛑 Device stopped the conversation" if DUPLEX else "🛑 Device aborted the turn", flush=True)
        turn.request_end("device stop" if DUPLEX else "device abort")
    elif turn.mic_open:
        # Device closed its mic on its own (button, timeout): stop feeding audio,
        # keep the session so the reply still gets spoken.
        _stop_mic(turn)


# ------------------------------------------------------------- GPT-Live side


async def _pump_mic(turn: Turn, conn) -> None:
    """Forward puck audio to GPT-Live, in order, once the session is up.

    After the puck's mic is stopped, keep feeding real-time silence: the Live
    session clock follows input audio, and output stalls without it."""
    await turn.started.wait()
    while True:
        chunk = await turn.mic_audio.get()
        if chunk is None:
            break
        # Coalesce whatever else is queued to keep message count down.
        parts = [chunk]
        while not turn.mic_audio.empty() and sum(map(len, parts)) < 16000:
            nxt = turn.mic_audio.get_nowait()
            if nxt is None:
                turn.mic_audio.put_nowait(None)
                break
            parts.append(nxt)
        pcm = b"".join(parts)
        pcm = pcm[: len(pcm) - len(pcm) % 2]
        if pcm:
            await conn.session.input_audio.append(audio=base64.b64encode(pcm).decode("ascii"))
    silence = base64.b64encode(bytes(SAMPLE_RATE * 2 // 10)).decode("ascii")  # 100 ms
    while not turn.end_requested.is_set():
        await asyncio.sleep(0.1)
        await conn.session.input_audio.append(audio=silence)


async def _watchdog(turn: Turn) -> None:
    cap = MAX_CONVERSATION_S if DUPLEX else MAX_TURN_S
    while not turn.end_requested.is_set():
        await asyncio.sleep(0.1)
        now = time.monotonic()
        if now - turn.t0 > cap:
            turn.request_end(f"{cap:.0f}s cap")
        elif turn.t_started is None:
            continue
        elif DUPLEX:
            # One session for the whole conversation: hang up once both sides have
            # been quiet for a while and no backend work is in flight.
            if turn.pending_delegations or now < turn.quiet_after:
                continue
            spoke = bool(turn.user_text.strip())
            if now - turn.last_activity > (CONVERSATION_IDLE_S if spoke else NO_SPEECH_TIMEOUT_S):
                turn.request_end("conversation idle" if spoke else "no speech")
        elif turn.speaking:
            quiet = turn.silent_ms >= OUTPUT_IDLE_S * 1000 or now - turn.last_delta > OUTPUT_IDLE_S
            if quiet and not turn.pending_delegations and now >= turn.quiet_after:
                turn.request_end("reply finished")
        elif not turn.user_text.strip():
            if now - turn.t_started > (FOLLOWUP_TIMEOUT_S if turn.followup else NO_SPEECH_TIMEOUT_S):
                turn.request_end("no speech")
        elif not turn.pending_delegations and (
            now - turn.last_user_delta > REPLY_WAIT_S or now - turn.t_started > RESPONSE_TIMEOUT_S
        ):
            turn.request_end("no reply")


def _on_output_audio(turn: Turn, pcm: bytes) -> None:
    """GPT-Live streams audio continuously, silence included. Gate on loudness.

    Before the first audible chunk nothing is forwarded (no leading silence).
    After it, everything is forwarded in real time, pauses included: the puck's
    decoder gives up on a stream that stalls, so the WAV must never go quiet."""
    turn.last_delta = time.monotonic()
    if not pcm:
        return
    loud = _rms(pcm) >= SPEECH_RMS
    if loud:
        turn.last_activity = turn.last_delta
    if not turn.speaking:
        if not loud:
            return
        turn.speaking = True
        if not DUPLEX:
            _stop_mic(turn)
        _start_playback(turn)
    turn.silent_ms = 0.0 if loud else turn.silent_ms + len(pcm) / (SAMPLE_RATE * 2) * 1000
    if turn.tts_queue is not None:
        turn.tts_queue.put_nowait(pcm)
        turn.output_bytes += len(pcm)


def _add_transcript(turn: Turn, role: str, delta: str) -> None:
    """Collect transcript segments in speaking order. In duplex mode each finished
    segment is logged as soon as the other side takes over."""
    if turn.transcript and turn.transcript[-1][0] == role:
        turn.transcript[-1][1] += delta
        return
    if DUPLEX and turn.transcript:
        _log_segment(*turn.transcript[-1])
    turn.transcript.append([role, delta])


def _log_segment(role: str, text: str) -> None:
    if text.strip():
        print(f"📝 You: {text.strip()!r}" if role == "user" else f"💬 Assistant: {text.strip()!r}", flush=True)


def _handle_event(turn: Turn, event: Any) -> None:
    etype = getattr(event, "type", None)
    if etype == "session.started":
        turn.t_started = turn.last_activity = time.monotonic()
        turn.started.set()
        sid = getattr(getattr(event, "session", None), "id", "?")
        print(f"🟢 Live session {sid} ready (+{turn.t_started - turn.t0:.2f}s)", flush=True)
    elif etype == "session.output_audio.delta":
        _on_output_audio(turn, base64.b64decode(event.delta))
    elif etype == "session.input_transcript.delta":
        if not turn.user_text:
            print(f"🗣️  speech detected (+{time.monotonic() - turn.t0:.2f}s)", flush=True)
        turn.user_text += event.delta
        turn.last_user_delta = turn.last_activity = time.monotonic()
        _add_transcript(turn, "user", event.delta)
    elif etype == "session.output_transcript.delta":
        turn.assistant_text += event.delta
        _add_transcript(turn, "assistant", event.delta)
    elif etype == "session.delegation.created":
        d = event.delegation
        turn.pending_delegations.add(d.id)
        turn.last_activity = time.monotonic()
        print(f"🧠 Delegated to {BACKEND_MODEL} ({d.target}, +{time.monotonic() - turn.t0:.2f}s)", flush=True)
    elif etype == "response.event":
        nested = event.event or {}
        ntype = nested.get("type")
        if ntype in ("response.completed", "response.failed", "response.incomplete"):
            turn.pending_delegations.discard(event.delegation_id or "")
            turn.last_activity = time.monotonic()
            turn.quiet_after = turn.last_activity + BACKEND_GRACE_S
            usage = (nested.get("response") or {}).get("usage") or {}
            print(
                f"🧠 Backend {ntype.split('.')[-1]} (+{time.monotonic() - turn.t0:.2f}s)"
                + (f" in={usage.get('input_tokens')} out={usage.get('output_tokens')}" if usage else ""),
                flush=True,
            )
            if ntype == "response.failed":
                print(f"⚠️  Backend error: {(nested.get('response') or {}).get('error')}", flush=True)
    elif etype == "error":
        err = event.error
        print(f"⚠️  Live error: {getattr(err, 'code', None)} {getattr(err, 'message', err)}", flush=True)
    elif etype == "session.closed":
        secs = getattr(getattr(event, "usage", None), "seconds", None)
        print(f"🔴 Live session closed ({event.reason}, {secs}s billed, +{time.monotonic() - turn.t0:.2f}s)", flush=True)
        turn.finalized.set()
    elif etype == "info":
        print(f"ℹ️  {event.code}: {event.message}", flush=True)


async def _run_turn(turn: Turn) -> None:
    assert _openai is not None
    pump = watchdog = None
    try:
        async with _openai.live.connect() as conn:
            await conn.session.start(session=_session_config(), event_id="start")
            pump = asyncio.create_task(_pump_mic(turn, conn))
            watchdog = asyncio.create_task(_watchdog(turn))

            async def _receive() -> None:
                async for event in conn:
                    _handle_event(turn, event)
                    if turn.finalized.is_set():
                        return

            receiver = asyncio.create_task(_receive())
            ender = asyncio.create_task(turn.end_requested.wait())
            done, _ = await asyncio.wait([receiver, ender], return_when=asyncio.FIRST_COMPLETED)
            ender.cancel()
            if receiver in done:
                receiver.result()  # surface connection errors
                if not turn.finalized.is_set():
                    turn.request_end("connection closed")
            else:
                print(f"🛑 Ending turn: {turn.end_reason} (+{time.monotonic() - turn.t0:.2f}s)", flush=True)
                _finish_device_turn(turn)  # release the puck before finalizing the session
                await conn.session.close(event_id="close")
                try:
                    await asyncio.wait_for(receiver, CLOSE_TIMEOUT_S)
                except TimeoutError:
                    print("⚠️  No session.closed within timeout; dropping connection", flush=True)
                    receiver.cancel()
    except Exception as exc:
        print(f"⚠️  Turn failed: {exc!r}", flush=True)
    finally:
        for t in (pump, watchdog):
            if t is not None:
                t.cancel()
        turn.finalized.set()
        _finish_device_turn(turn)
        now = time.monotonic()
        if DUPLEX:
            if turn.transcript:
                _log_segment(*turn.transcript[-1])  # the others were logged as they ended
            entries = [(role, text.strip()) for role, text in turn.transcript]
        else:
            entries = [("user", turn.user_text.strip()), ("assistant", turn.assistant_text.strip())]
            for role, text in entries:
                _log_segment(role, text)
        _history.extend((now, role, text) for role, text in entries if text)
        del _history[:-HISTORY_MAX]
        print(
            f"✅ Turn done in {now - turn.t0:.1f}s "
            f"({turn.output_bytes / (SAMPLE_RATE * 2):.1f}s of speech)",
            flush=True,
        )


async def main() -> None:
    global _client, _openai, _local_ip, _media_player_key
    _local_ip = _local_ip_for(HOST)
    runner = await _start_http_server()
    _openai = AsyncOpenAI()

    _client = APIClient(HOST, 6053, "", noise_psk=PSK)
    client = _client
    await client.connect(login=True)
    info = await client.device_info()
    print(f"✅ Connected: {info.name} (ESPHome {info.esphome_version}, mac {info.mac_address})", flush=True)
    if DUPLEX:
        entities, _ = await client.list_entities_services()
        players = [e for e in entities if isinstance(e, MediaPlayerInfo)]
        if not players:
            raise SystemExit("❌ Duplex mode plays replies on the device's media player, but it has none. Set DUPLEX=0.")
        # Newer Voice PE firmware also exposes a Sendspin group player; use the speaker's own.
        _media_player_key = next((p for p in players if p.name == "Media Player"), players[0]).key

    # If a previous run died mid-turn the puck may be stuck waiting; RUN_END is a
    # no-op when it is idle and resets it otherwise.
    _send(E.VOICE_ASSISTANT_RUN_END)

    unsub = client.subscribe_voice_assistant(
        handle_start=on_start,
        handle_stop=on_stop,
        handle_audio=on_audio,
        handle_announcement_finished=on_announcement_finished,
    )
    mode = "full duplex" if DUPLEX else f"half duplex, follow-up {'on' if CONTINUE_CONVERSATION else 'off'}"
    print(
        f"👂 Listening. {LIVE_MODEL} (voice {LIVE_VOICE}) → {BACKEND_MODEL} "
        f"(reasoning {BACKEND_REASONING_EFFORT}, web search {'on' if BACKEND_WEB_SEARCH else 'off'}, "
        f"{mode}). Say the wake word, then talk. Ctrl+C to exit.",
        flush=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)
    try:
        await stop_event.wait()
    finally:
        if _turn is not None and _turn.task is not None and not _turn.task.done():
            _turn.request_end("shutdown")
            await _turn.task
        unsub()
        await client.disconnect()
        await _openai.close()
        await runner.cleanup()
        print("\n👋 Disconnected", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
