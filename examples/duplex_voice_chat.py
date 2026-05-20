# coding=utf-8
import argparse
import io
import json
import os
import platform
import queue
import re
import tempfile
import threading
import time
from typing import Any

import numpy as np
import requests
import sounddevice as sd
from scipy.io.wavfile import read as wav_read

if platform.system() == "Windows":
    import winsound


DEFAULT_ASR_BASE_URL = "http://117.50.48.111:8002"
DEFAULT_LLM_BASE_URL = "https://api.minimaxi.com/v1"
DEFAULT_LLM_MODEL = "MiniMax-M2.7"
DEFAULT_TTS_BASE_URL = "http://117.50.48.111:8003"
DEFAULT_SYSTEM_PROMPT = "You are a helpful voice assistant. Keep replies short and natural for spoken conversation."
DEFAULT_MINIMAX_API_KEY = "sk-cp-ynckp_joqNU0lC3sFw0OL10fZ79ZGfFKWaV67OgSFjwWdBedHTu-xcDBQNgo_RJxHyo7CF3Qv1Kz3CHoFxwfETt8uL1H09tYUyyi_6Vms9u4NOr2zYef480"


class MicTurnRecorder:
    def __init__(
        self,
        base_url: str,
        samplerate: int,
        chunk_ms: int,
        silence_threshold: float,
        silence_ms: int,
        max_record_ms: int,
        min_speech_ms: int,
        device: int | None = None,
        queue_sec: float = 6.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.samplerate = samplerate
        self.chunk_ms = chunk_ms
        self.chunk_samples = max(1, int(round(samplerate * chunk_ms / 1000.0)))
        self.device = device
        self.silence_threshold = silence_threshold
        self.silence_ms = silence_ms
        self.max_record_ms = max_record_ms
        self.min_speech_ms = min_speech_ms

        # bounded queue to prevent unbounded memory growth during stalls
        max_chunks = max(2, int(round(queue_sec * 1000.0 / chunk_ms)))
        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max_chunks)
        self.stop_event = threading.Event()
        self.session_id: str | None = None
        self.last_preview = ""
        self.final_language = ""
        self.final_text = ""
        self.session = requests.Session()

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"audio_status={status}")
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        # drop oldest chunk if queue is full to stay near real-time
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
        self.audio_queue.put(mono)

    def start_session(self):
        resp = self.session.post(f"{self.base_url}/api/start", timeout=30)
        resp.raise_for_status()
        self.session_id = resp.json()["session_id"]

    def push_chunk(self, chunk: np.ndarray):
        resp = self.session.post(
            f"{self.base_url}/api/chunk",
            params={"session_id": self.session_id},
            data=np.ascontiguousarray(chunk, dtype=np.float32).tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        language = payload.get("language", "")
        text = payload.get("text", "")
        preview = f"language={language!r} text={text!r}"
        if preview != self.last_preview:
            print("\r" + preview + " " * 8, end="", flush=True)
            self.last_preview = preview

    def finish_session(self):
        resp = self.session.post(
            f"{self.base_url}/api/finish",
            params={"session_id": self.session_id},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        self.final_language = payload.get("language", "")
        self.final_text = payload.get("text", "").strip()
        print()
        print("final_language=", self.final_language)
        print("final_text=", self.final_text)
        return self.final_language, self.final_text

    def run_turn(self) -> tuple[str, str]:
        self.start_session()
        buffer = np.zeros((0,), dtype=np.float32)
        silence_chunks = 0
        speech_chunks = 0
        started_speaking = False
        total_samples = 0
        chunk_duration_ms = self.chunk_samples * 1000.0 / self.samplerate
        silence_limit_chunks = max(1, int(round(self.silence_ms / chunk_duration_ms)))
        min_speech_chunks = max(1, int(round(self.min_speech_ms / chunk_duration_ms)))
        max_samples = max(self.chunk_samples, int(round(self.max_record_ms * self.samplerate / 1000.0)))

        print("Speak now. Recording stops after silence.")
        with sd.InputStream(
            samplerate=self.samplerate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self.audio_callback,
            device=self.device,
        ):
            try:
                while not self.stop_event.is_set():
                    audio = self.audio_queue.get(timeout=1.0)
                    if audio is None:
                        break
                    buffer = np.concatenate([buffer, audio])
                    while buffer.shape[0] >= self.chunk_samples:
                        chunk = buffer[: self.chunk_samples]
                        buffer = buffer[self.chunk_samples :]
                        total_samples += chunk.shape[0]
                        rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))
                        if rms >= self.silence_threshold:
                            started_speaking = True
                            speech_chunks += 1
                            silence_chunks = 0
                        elif started_speaking:
                            silence_chunks += 1

                        self.push_chunk(chunk)

                        enough_speech = speech_chunks >= min_speech_chunks
                        enough_silence = silence_chunks >= silence_limit_chunks
                        too_long = total_samples >= max_samples
                        if (started_speaking and enough_speech and enough_silence) or too_long:
                            self.stop_event.set()
                            break
            except KeyboardInterrupt:
                print("Stopping...")
            finally:
                if buffer.shape[0] > 0:
                    self.push_chunk(buffer)
                return self.finish_session()


def minimax_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
    }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return ""


def _strip_reasoning(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()


def _filter_stream_reasoning(text: str, in_reasoning: bool) -> tuple[str, bool]:
    visible: list[str] = []
    remaining = text
    while remaining:
        if in_reasoning:
            end = remaining.find("</think>")
            if end < 0:
                return "", True
            remaining = remaining[end + len("</think>") :]
            in_reasoning = False
            continue
        start = remaining.find("<think>")
        if start < 0:
            visible.append(remaining)
            break
        if start > 0:
            visible.append(remaining[:start])
        remaining = remaining[start + len("<think>") :]
        in_reasoning = True
    return "".join(visible), in_reasoning


def extract_text_from_chunk(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}

    delta = choice.get("delta") or {}
    if isinstance(delta, dict):
        reasoning_content = _content_to_text(delta.get("reasoning_content", ""))
        if reasoning_content:
            return ""
        text = _content_to_text(delta.get("content", ""))
        if text:
            return _strip_reasoning(text)

    message = choice.get("message") or {}
    if isinstance(message, dict):
        text = _content_to_text(message.get("content", ""))
        if text:
            return _strip_reasoning(text)

    text = _content_to_text(choice.get("text", ""))
    if text:
        return _strip_reasoning(text)

    return ""


def call_minimax(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    stream: bool,
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "extra_body": {"reasoning_split": True},
    }
    if not stream:
        resp = requests.post(url, headers=minimax_headers(api_key), json=body, timeout=timeout)
        resp.raise_for_status()
        return extract_text_from_chunk(resp.json()).strip()

    full_text: list[str] = []
    in_reasoning = False
    with requests.post(
        url,
        headers=minimax_headers(api_key),
        json=body,
        timeout=timeout,
        stream=True,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            payload = json.loads(data)
            text = extract_text_from_chunk(payload)
            if not text:
                continue
            text, in_reasoning = _filter_stream_reasoning(text, in_reasoning)
            if text:
                print(text, end="", flush=True)
                full_text.append(text)
    print()
    return "".join(full_text).strip()


def split_ready_sentences(buffer: str) -> tuple[list[str], str]:
    ready: list[str] = []
    last = 0
    for match in re.finditer(r"[。！？!?；;]\s*", buffer):
        end = match.end()
        sentence = buffer[last:end].strip()
        if sentence:
            ready.append(sentence)
        last = end
    return ready, buffer[last:]


def listen_for_barge_in(
    samplerate: int,
    chunk_samples: int,
    silence_threshold: float,
    stop_event: threading.Event,
    device: int | None = None,
    activation_delay_ms: int = 600,
):
    start_time = time.time()
    trigger_threshold = max(silence_threshold * 2.0, silence_threshold + 0.02)

    def callback(indata, frames, time_info, status):
        if status:
            print(f"audio_status={status}")
        if stop_event.is_set():
            raise sd.CallbackStop()
        if (time.time() - start_time) * 1000.0 < activation_delay_ms:
            return
        mono = np.asarray(indata[:, 0], dtype=np.float32)
        rms = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
        if rms >= trigger_threshold:
            stop_event.set()
            raise sd.CallbackStop()

    try:
        with sd.InputStream(
            samplerate=samplerate,
            channels=1,
            dtype="float32",
            blocksize=chunk_samples,
            callback=callback,
            device=device,
        ):
            while not stop_event.is_set():
                time.sleep(0.05)
    except Exception as exc:
        if not stop_event.is_set():
            print(f"barge_in_error={exc}")


class TTSSentencePlayer:
    def __init__(self, tts_base_url: str, timeout: int, stop_event: threading.Event | None = None):
        self.tts_base_url = tts_base_url
        self.timeout = timeout
        self.stop_event = stop_event
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _clear_queue(self):
        while True:
            try:
                item = self.queue.get_nowait()
                if item is None:
                    return
            except queue.Empty:
                return

    def _run(self):
        while True:
            if self.stop_event and self.stop_event.is_set():
                self._clear_queue()
                return
            text = self.queue.get()
            if text is None:
                return
            speak_remote_tts(self.tts_base_url, text, timeout=self.timeout, stop_event=self.stop_event)
            if self.stop_event and self.stop_event.is_set():
                self._clear_queue()
                return

    def enqueue(self, text: str):
        text = text.strip()
        if text and not (self.stop_event and self.stop_event.is_set()):
            self.queue.put(text)

    def close(self):
        self.queue.put(None)
        self.thread.join()


def call_minimax_stream_tts(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
    tts_base_url: str,
    stop_event: threading.Event | None = None,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "extra_body": {"reasoning_split": True},
    }
    full_text: list[str] = []
    pending = ""
    in_reasoning = False
    player = TTSSentencePlayer(tts_base_url=tts_base_url, timeout=timeout, stop_event=stop_event)
    try:
        with requests.post(
            url,
            headers=minimax_headers(api_key),
            json=body,
            timeout=timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if stop_event and stop_event.is_set():
                    break
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                payload = json.loads(data)
                text = extract_text_from_chunk(payload)
                if not text:
                    continue
                text, in_reasoning = _filter_stream_reasoning(text, in_reasoning)
                if not text:
                    continue
                print(text, end="", flush=True)
                full_text.append(text)
                pending += text
                ready, pending = split_ready_sentences(pending)
                for sentence in ready:
                    if stop_event and stop_event.is_set():
                        break
                    player.enqueue(sentence)
        if pending.strip() and not (stop_event and stop_event.is_set()):
            player.enqueue(pending)
        print()
        return "".join(full_text).strip()
    finally:
        player.close()


def speak_remote_tts(tts_base_url: str, text: str, timeout: int = 120, stop_event: threading.Event | None = None):
    if stop_event and stop_event.is_set():
        return
    try:
        resp = requests.post(
            tts_base_url.rstrip("/") + "/api/tts",
            json={"text": text, "language": "Auto"},
            timeout=timeout,
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"remote_tts_error={exc}")
        return

    if stop_event and stop_event.is_set():
        return

    if platform.system() == "Windows":
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(resp.content)
                temp_path = f.name
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            winsound.PlaySound(temp_path, flags)
            if not stop_event:
                sr, wav = wav_read(io.BytesIO(resp.content))
                duration = wav.shape[0] / float(sr)
                time.sleep(duration)
            else:
                sr, wav = wav_read(io.BytesIO(resp.content))
                duration = wav.shape[0] / float(sr)
                deadline = time.time() + duration
                while time.time() < deadline:
                    if stop_event.is_set():
                        winsound.PlaySound(None, 0)
                        break
                    time.sleep(0.05)
                else:
                    winsound.PlaySound(None, 0)
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
        return

    sr, wav = wav_read(io.BytesIO(resp.content))
    if np.issubdtype(wav.dtype, np.integer):
        scale = max(abs(np.iinfo(wav.dtype).min), np.iinfo(wav.dtype).max)
        wav = wav.astype(np.float32) / float(scale)
    else:
        wav = wav.astype(np.float32)
    sd.play(wav, sr)
    if not stop_event:
        sd.wait()
        return

    wait_thread = threading.Thread(target=sd.wait, daemon=True)
    wait_thread.start()
    while wait_thread.is_alive():
        if stop_event.is_set():
            sd.stop()
            wait_thread.join(timeout=1.0)
            break
        time.sleep(0.05)


def build_messages(system_prompt: str, history: list[dict[str, str]], user_text: str, max_turns: int) -> list[dict[str, str]]:
    tail = history[-max_turns * 2 :] if max_turns > 0 else history
    return [{"role": "system", "content": system_prompt}, *tail, {"role": "user", "content": user_text}]


def main() -> None:
    parser = argparse.ArgumentParser(description="Duplex voice chat using Qwen3-ASR + MiniMax + remote TTS playback")
    parser.add_argument("--base-url", default=DEFAULT_ASR_BASE_URL, help="Streaming ASR base URL")
    parser.add_argument("--samplerate", type=int, default=16000, help="Microphone sample rate")
    parser.add_argument("--chunk-ms", type=int, default=500, help="Chunk size in milliseconds")
    parser.add_argument("--device", type=int, default=None, help="Optional input device index for sounddevice")
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL, help="MiniMax API base URL")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="MiniMax model name")
    parser.add_argument("--system-prompt", default=os.environ.get("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT), help="System prompt")
    parser.add_argument("--api-key", default=os.environ.get("MINIMAX_API_KEY", DEFAULT_MINIMAX_API_KEY), help="MiniMax API key; defaults to MINIMAX_API_KEY")
    parser.add_argument("--stream-llm", action="store_true", help="Stream assistant text to console")
    parser.add_argument("--llm-timeout", type=int, default=120, help="LLM request timeout in seconds")
    parser.add_argument("--max-turns", type=int, default=6, help="Conversation history turns to keep")
    parser.add_argument("--silence-threshold", type=float, default=0.015, help="RMS threshold used to detect speech")
    parser.add_argument("--silence-ms", type=int, default=1200, help="Silence duration that ends a turn")
    parser.add_argument("--min-speech-ms", type=int, default=400, help="Minimum detected speech before auto-stop can trigger")
    parser.add_argument("--max-record-ms", type=int, default=15000, help="Maximum duration for one user turn")
    parser.add_argument("--queue-sec", type=float, default=6.0, help="Max audio backlog in seconds; oldest dropped when exceeded")
    parser.add_argument("--tts-base-url", default=os.environ.get("TTS_BASE_URL", DEFAULT_TTS_BASE_URL), help="Remote TTS server base URL; set empty to disable playback")
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("MiniMax API key is required. Use --api-key or set MINIMAX_API_KEY.")

    history: list[dict[str, str]] = []

    print("Ready. Continuous conversation mode started. Press Ctrl+C to quit.")
    while True:
        recorder = MicTurnRecorder(
            base_url=args.base_url,
            samplerate=args.samplerate,
            chunk_ms=args.chunk_ms,
            silence_threshold=args.silence_threshold,
            silence_ms=args.silence_ms,
            max_record_ms=args.max_record_ms,
            min_speech_ms=args.min_speech_ms,
            device=args.device,
            queue_sec=args.queue_sec,
        )
        _, user_text = recorder.run_turn()
        if not user_text:
            print("No speech recognized. Try again.")
            continue

        print("assistant=", end=" ", flush=True)
        messages = build_messages(args.system_prompt, history, user_text, args.max_turns)
        use_stream_tts = bool(args.tts_base_url)
        enable_barge_in = use_stream_tts and platform.system() != "Windows"
        stop_playback_event = threading.Event() if enable_barge_in else None
        barge_in_thread: threading.Thread | None = None
        if use_stream_tts:
            if enable_barge_in and stop_playback_event is not None:
                barge_in_thread = threading.Thread(
                    target=listen_for_barge_in,
                    kwargs={
                        "samplerate": args.samplerate,
                        "chunk_samples": max(1, int(round(args.samplerate * args.chunk_ms / 1000.0))),
                        "silence_threshold": args.silence_threshold,
                        "stop_event": stop_playback_event,
                        "device": args.device,
                    },
                    daemon=True,
                )
                barge_in_thread.start()
            assistant_text = call_minimax_stream_tts(
                base_url=args.llm_base_url,
                api_key=args.api_key,
                model=args.llm_model,
                messages=messages,
                timeout=args.llm_timeout,
                tts_base_url=args.tts_base_url,
                stop_event=stop_playback_event,
            )
            interrupted = bool(stop_playback_event and stop_playback_event.is_set())
            if stop_playback_event is not None:
                stop_playback_event.set()
            if barge_in_thread is not None:
                barge_in_thread.join(timeout=0.5)
        else:
            assistant_text = call_minimax(
                base_url=args.llm_base_url,
                api_key=args.api_key,
                model=args.llm_model,
                messages=messages,
                stream=args.stream_llm,
                timeout=args.llm_timeout,
            )
            if not args.stream_llm:
                print(assistant_text)
            interrupted = False

        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})

        if use_stream_tts and not interrupted:
            time.sleep(0.2)


if __name__ == "__main__":
    main()
