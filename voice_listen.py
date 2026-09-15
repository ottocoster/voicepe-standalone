# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "aioesphomeapi>=24",
#   "faster-whisper>=1.0",
#   "silero-vad>=5",
#   "piper-tts>=1.3",
#   "aiohttp>=3.9",
#   "numpy",
# ]
# ///
"""Listen to voice commands from a Home Assistant Voice PE, transcribe locally, speak back.

Usage:
    uv run voice_listen.py

Ctrl+C to exit. Speak the wake word ("Okay Nabu" by default), then a command.
The device will echo the transcription back through its speaker.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import struct
import uuid
import wave
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path

import numpy as np
from aiohttp import ClientSession, ClientTimeout, web

from aioesphomeapi import APIClient, VoiceAssistantEventType as E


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
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv(Path(__file__).parent / ".env")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"❌ {name} not set — put it in .env (see .env.example)")
    return value


HOST = _require("VOICE_HOST")
PSK = _require("VOICE_PSK")
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small")
PIPER_MODEL = os.environ.get(
    "PIPER_MODEL",
    str(Path(__file__).parent / "models" / "en_US-lessac-medium.onnx"),
)
TTS_PORT = int(os.environ.get("TTS_PORT", "8765"))

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_SYSTEM_PROMPT = os.environ.get(
    "LLM_SYSTEM_PROMPT",
    "You are a concise voice assistant. Always reply in English, in one or two "
    "short sentences of plain prose — no markdown, lists, or emoji — suitable "
    "for text-to-speech.",
)
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "30"))

_buffer = bytearray()
_chunks = 0
_whisper = None
_vad_iter = None
_piper = None
_speech_started = False
_stopping = False
_capture_deadline: asyncio.Task | None = None
_client: APIClient | None = None
_http: ClientSession | None = None
_tts_streams: dict[str, asyncio.Queue[bytes | None]] = {}
_local_ip: str = ""

MAX_CAPTURE_SECONDS = 15.0
SILENCE_MS = 1000  # how much trailing silence ends the utterance


def _load_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        print(f"⏳ Loading faster-whisper model {MODEL_SIZE!r}…", flush=True)
        _whisper = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
        print("✅ Whisper ready.", flush=True)
    return _whisper


def _load_vad():
    global _vad_iter
    if _vad_iter is None:
        from silero_vad import load_silero_vad, VADIterator
        print("⏳ Loading silero-vad…", flush=True)
        model = load_silero_vad(onnx=True)
        _vad_iter = VADIterator(
            model,
            threshold=0.5,
            sampling_rate=16000,
            min_silence_duration_ms=SILENCE_MS,
            speech_pad_ms=0,
        )
        print("✅ silero-vad ready.", flush=True)
    return _vad_iter


def _load_piper():
    global _piper
    if _piper is None:
        from piper import PiperVoice
        print(f"⏳ Loading Piper voice {PIPER_MODEL!r}…", flush=True)
        _piper = PiperVoice.load(PIPER_MODEL)
        print("✅ Piper ready.", flush=True)
    return _piper


def _transcribe(pcm: bytes) -> tuple[str, str]:
    """Run Whisper synchronously, return (text, detected_language)."""
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    buf.seek(0)
    model = _load_whisper()
    segments, info = model.transcribe(
        buf,
        language="en",
        vad_filter=False,
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
        without_timestamps=True,
    )
    text = " ".join(s.text for s in segments).strip()
    return text, info.language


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


def _extract_sentence(buf: str) -> tuple[str | None, str]:
    """If `buf` contains a sentence-ending punctuation followed by whitespace,
    return (sentence, rest). Otherwise (None, buf)."""
    for i, c in enumerate(buf):
        if c in ".!?" and i + 1 < len(buf) and buf[i + 1].isspace():
            return buf[: i + 1].strip(), buf[i + 2 :]
    return None, buf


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


async def on_start(conversation_id, flags, audio_settings, wake_word_phrase):
    global _chunks, _capture_deadline, _speech_started, _stopping
    print(
        f"\n🎙️  Wake word detected: {wake_word_phrase!r}  "
        f"(flags={flags:#06b}, audio_settings={audio_settings}, conv_id={conversation_id!r})",
        flush=True,
    )
    _buffer.clear()
    _chunks = 0
    _speech_started = False
    _stopping = False
    _load_vad().reset_states()
    if _capture_deadline is not None and not _capture_deadline.done():
        _capture_deadline.cancel()
    assert _client is not None
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_RUN_START, None)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_STT_VAD_START, None)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_STT_START, None)
    _capture_deadline = asyncio.create_task(_force_stop_after(MAX_CAPTURE_SECONDS))
    return 0  # API audio — port is ignored


async def _force_stop_after(seconds: float) -> None:
    try:
        await asyncio.sleep(seconds)
    except asyncio.CancelledError:
        return
    print(f"⏱️  {seconds:.0f}s cap reached — forcing transcription", flush=True)
    await on_stop(abort=False)


async def on_audio(data: bytes, data2: bytes | None = None) -> None:
    global _chunks, _speech_started
    _buffer.extend(data)
    _chunks += 1

    # Feed each 512-sample frame to silero-vad.
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    for start in range(0, len(samples) - 511, 512):
        frame = samples[start:start + 512]
        event = _vad_iter(frame, return_seconds=True) if _vad_iter else None
        if not event:
            continue
        if "start" in event and not _speech_started:
            print(f"🗣️  speech start @ {event['start']:.2f}s", flush=True)
            _speech_started = True
        if "end" in event:
            print(f"🔇 speech end @ {event['end']:.2f}s — stopping capture", flush=True)
            await on_stop(abort=False)
            return


async def _chat_stream(text: str) -> AsyncIterator[str]:
    """Stream content deltas from an OpenAI-compatible chat endpoint."""
    assert _http is not None
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "stream": True,
    }
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    async with _http.post(url, json=payload, headers=headers) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield delta


async def _speak_stream(tokens: AsyncIterator[str]) -> str:
    """Consume `tokens`, synthesize per sentence, stream a chunked WAV to the device.

    Sends TTS_START/TTS_END as soon as the first sentence is synthesized, so the
    device starts fetching (and playing) while the rest of the reply is still being
    generated. Returns the full reply text collected so far (for logging)."""
    assert _client is not None
    voice = _load_piper()
    loop = asyncio.get_running_loop()

    key = uuid.uuid4().hex
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    _tts_streams[key] = queue
    url = f"http://{_local_ip}:{TTS_PORT}/tts/{key}.wav"

    parts: list[str] = []
    buffer = ""
    header_sent = False
    started = False

    def _synth(sentence: str) -> list:
        return list(voice.synthesize(sentence))

    async def _push(sentence: str) -> None:
        nonlocal header_sent, started
        chunks = await loop.run_in_executor(None, _synth, sentence)
        if not chunks:
            return
        if not header_sent:
            first = chunks[0]
            await queue.put(
                _wav_stream_header(first.sample_rate, first.sample_channels, first.sample_width)
            )
            header_sent = True
        pcm = b"".join(c.audio_int16_bytes for c in chunks)
        if pcm:
            await queue.put(pcm)
        if not started:
            started = True
            _client.send_voice_assistant_event(E.VOICE_ASSISTANT_TTS_START, {"text": sentence})
            _client.send_voice_assistant_event(E.VOICE_ASSISTANT_TTS_END, {"url": url})
            print(f"🔊 Streaming TTS via {url}", flush=True)

    try:
        try:
            async for delta in tokens:
                buffer += delta
                parts.append(delta)
                while True:
                    sentence, remainder = _extract_sentence(buffer)
                    if sentence is None:
                        break
                    buffer = remainder
                    if sentence:
                        await _push(sentence)
            tail = buffer.strip()
            if tail:
                await _push(tail)
        except Exception:
            if not started:
                raise
            print("⚠️  LLM stream failed mid-playback; truncating reply.", flush=True)
    finally:
        if started:
            await queue.put(None)
        else:
            _tts_streams.pop(key, None)

    return "".join(parts).strip()


async def _speak(text: str) -> None:
    """One-shot speak — wraps `text` as a single-token stream."""
    async def _once() -> AsyncIterator[str]:
        yield text
    await _speak_stream(_once())


async def on_stop(abort: bool) -> None:
    global _capture_deadline, _stopping
    if _stopping:
        return
    _stopping = True
    if _capture_deadline is not None and not _capture_deadline.done():
        _capture_deadline.cancel()
        _capture_deadline = None
    size = len(_buffer)
    print(f"🛑 Capture ended (abort={abort}, {size} bytes ≈ {size / 32000:.2f}s, chunks={_chunks})", flush=True)
    assert _client is not None
    # Tell the device VAD end → it stops streaming audio.
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_STT_VAD_END, None)
    if abort or size < 3200:  # less than 0.1s — ignore
        _client.send_voice_assistant_event(E.VOICE_ASSISTANT_RUN_END, None)
        _buffer.clear()
        return
    pcm = bytes(_buffer)
    _buffer.clear()
    loop = asyncio.get_running_loop()
    text, language = await loop.run_in_executor(None, _transcribe, pcm)
    print(f"📝 [{language}] {text!r}", flush=True)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_STT_END, {"text": text})
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_INTENT_START, None)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_INTENT_END, None)
    if text:
        try:
            reply = await _speak_stream(_chat_stream(text))
        except Exception as exc:
            print(f"⚠️  LLM/TTS failed: {exc!r}", flush=True)
            try:
                await _speak("Sorry, I couldn't reach the language model.")
            except Exception as exc2:
                print(f"⚠️  TTS fallback also failed: {exc2!r}", flush=True)
        else:
            if reply:
                print(f"💬 {reply!r}", flush=True)
            else:
                try:
                    await _speak("Sorry, I got an empty reply.")
                except Exception as exc:
                    print(f"⚠️  TTS failed: {exc!r}", flush=True)
    else:
        try:
            await _speak("I didn't catch that.")
        except Exception as exc:
            print(f"⚠️  TTS failed: {exc!r}", flush=True)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_RUN_END, None)


async def main() -> None:
    global _client, _http, _local_ip
    _local_ip = _local_ip_for(HOST)
    runner = await _start_http_server()
    _http = ClientSession(timeout=ClientTimeout(total=LLM_TIMEOUT_S))

    _client = APIClient(HOST, 6053, "", noise_psk=PSK)
    client = _client
    await client.connect(login=True)
    info = await client.device_info()
    print(f"✅ Connected: {info.name} (ESPHome {info.esphome_version}, mac {info.mac_address})", flush=True)

    _load_whisper()
    _load_vad()
    _load_piper()

    unsub = client.subscribe_voice_assistant(
        handle_start=on_start,
        handle_stop=on_stop,
        handle_audio=on_audio,
    )
    print("👂 Listening. Say the wake word, then a command. Ctrl+C to exit.", flush=True)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)
    try:
        await stop_event.wait()
    finally:
        unsub()
        await client.disconnect()
        await _http.close()
        await runner.cleanup()
        print("\n👋 Disconnected", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
