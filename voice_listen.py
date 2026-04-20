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
import os
import signal
import socket
import uuid
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from aiohttp import web

from aioesphomeapi import APIClient, VoiceAssistantEventType as E

HOST = os.environ.get("VOICE_HOST", "192.168.1.231")
PSK = os.environ.get("VOICE_PSK", "bOMy2gw6L4GSfLf4XGCYNXHUfSLw2hU6OmpNL4puCHg=")
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small")
PIPER_MODEL = os.environ.get(
    "PIPER_MODEL",
    str(Path(__file__).parent / "models" / "en_US-lessac-medium.onnx"),
)
TTS_PORT = int(os.environ.get("TTS_PORT", "8765"))

_buffer = bytearray()
_chunks = 0
_whisper = None
_vad_iter = None
_piper = None
_speech_started = False
_stopping = False
_capture_deadline: asyncio.Task | None = None
_client: APIClient | None = None
_tts_cache: dict[str, bytes] = {}
_local_ip: str = ""

MAX_CAPTURE_SECONDS = 15.0
SILENCE_MS = 800  # how much trailing silence ends the utterance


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


def _synthesize_wav(text: str) -> bytes:
    """Run Piper synchronously, return a complete WAV file as bytes."""
    voice = _load_piper()
    chunks = list(voice.synthesize(text))
    if not chunks:
        raise RuntimeError("Piper produced no audio")
    first = chunks[0]
    pcm = b"".join(c.audio_int16_bytes for c in chunks)
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(first.sample_channels)
        w.setsampwidth(first.sample_width)
        w.setframerate(first.sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _local_ip_for(target: str) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target, 1))
        return s.getsockname()[0]
    finally:
        s.close()


async def _tts_handler(request: web.Request) -> web.Response:
    token = request.match_info["token"]
    data = _tts_cache.pop(token, None)
    if data is None:
        return web.Response(status=404, text="gone")
    print(f"📤 Serving TTS {token} ({len(data)} bytes) to {request.remote}", flush=True)
    return web.Response(body=data, content_type="audio/wav")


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


async def on_audio(data: bytes) -> None:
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


async def _speak(text: str) -> None:
    """Synthesize `text` with Piper, stash the WAV, and tell the device to fetch it."""
    assert _client is not None
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_TTS_START, {"text": text})
    loop = asyncio.get_running_loop()
    wav = await loop.run_in_executor(None, _synthesize_wav, text)
    token = uuid.uuid4().hex
    _tts_cache[token] = wav
    url = f"http://{_local_ip}:{TTS_PORT}/tts/{token}.wav"
    print(f"🔊 Speaking {text!r} via {url}", flush=True)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_TTS_END, {"url": url})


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
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    buf.seek(0)
    model = _load_whisper()
    segments, info = model.transcribe(buf, language=None, vad_filter=False)
    text = " ".join(s.text for s in segments).strip()
    print(f"📝 [{info.language}] {text!r}", flush=True)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_STT_END, {"text": text})
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_INTENT_START, None)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_INTENT_END, None)
    reply = f"You said: {text}" if text else "I didn't catch that."
    try:
        await _speak(reply)
    except Exception as exc:
        print(f"⚠️  TTS failed: {exc!r}", flush=True)
    _client.send_voice_assistant_event(E.VOICE_ASSISTANT_RUN_END, None)


async def main() -> None:
    global _client, _local_ip
    _local_ip = _local_ip_for(HOST)
    runner = await _start_http_server()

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
        await runner.cleanup()
        print("\n👋 Disconnected", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
