# coding=utf-8
import argparse
import queue
import sys
import threading

import numpy as np
import requests
import sounddevice as sd


INTERMEDIATE_STATUS = 1
FINAL_STATUS = 2


class MicStreamer:
    def __init__(self, base_url: str, samplerate: int, chunk_ms: int, device: int | None = None, queue_sec: float = 6.0):
        self.base_url = base_url.rstrip("/")
        self.samplerate = samplerate
        self.chunk_ms = chunk_ms
        self.chunk_samples = max(1, int(round(samplerate * chunk_ms / 1000.0)))
        self.device = device
        # bounded queue to prevent unbounded memory growth during stalls
        max_chunks = max(2, int(round(queue_sec * 1000.0 / chunk_ms)))
        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max_chunks)
        self.stop_event = threading.Event()
        self.session_id: str | None = None
        self.last_preview = ""
        self.use_carriage_return = sys.stdout.isatty()
        self.finished = False
        self.session = requests.Session()

    def audio_callback(self, indata, frames, time, status):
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
        print(f"session_id={self.session_id}")

    def show_result(self, payload: dict):
        status = int(payload.get("status") or INTERMEDIATE_STATUS)
        language = payload.get("language", "")
        text = payload.get("text", "")
        label = "final" if status == FINAL_STATUS else "intermediate"
        preview = f"[{label} status={status}] language={language!r} text={text!r}"

        if status == FINAL_STATUS:
            if self.last_preview and self.use_carriage_return:
                print()
            print(preview, flush=True)
            self.last_preview = ""
            self.finished = True
            return

        if preview != self.last_preview:
            if self.use_carriage_return:
                print("\r" + preview + " " * 8, end="", flush=True)
            else:
                print(preview, flush=True)
            self.last_preview = preview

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
        payload.setdefault("status", INTERMEDIATE_STATUS)
        self.show_result(payload)

    def finish_session(self):
        resp = self.session.post(
            f"{self.base_url}/api/finish",
            params={"session_id": self.session_id},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        payload.setdefault("status", FINAL_STATUS)
        self.show_result(payload)

    def run(self):
        self.start_session()
        buffer = np.zeros((0,), dtype=np.float32)

        print("Recording... Press Ctrl+C to stop.")
        with sd.InputStream(
            samplerate=self.samplerate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self.audio_callback,
            device=self.device,
        ):
            try:
                while not self.stop_event.is_set() and not self.finished:
                    audio = self.audio_queue.get(timeout=1.0)
                    if audio is None:
                        break
                    buffer = np.concatenate([buffer, audio])
                    while not self.finished and buffer.shape[0] >= self.chunk_samples:
                        chunk = buffer[: self.chunk_samples]
                        buffer = buffer[self.chunk_samples :]
                        self.push_chunk(chunk)
            except KeyboardInterrupt:
                print("Stopping...")
            finally:
                if buffer.shape[0] > 0:
                    self.push_chunk(buffer)
                self.finish_session()


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal microphone HTTP client for Qwen3-ASR streaming demo")
    parser.add_argument("--base-url", default="http://117.50.48.111:8002", help="Streaming demo base URL")
    parser.add_argument("--samplerate", type=int, default=16000, help="Microphone sample rate")
    parser.add_argument("--chunk-ms", type=int, default=500, help="Chunk size in milliseconds")
    parser.add_argument("--device", type=int, default=None, help="Optional input device index for sounddevice")
    parser.add_argument("--queue-sec", type=float, default=6.0, help="Max audio backlog in seconds; oldest dropped when exceeded")
    args = parser.parse_args()

    streamer = MicStreamer(
        base_url=args.base_url,
        samplerate=args.samplerate,
        chunk_ms=args.chunk_ms,
        device=args.device,
        queue_sec=args.queue_sec,
    )
    streamer.run()


if __name__ == "__main__":
    main()
