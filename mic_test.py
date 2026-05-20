#!/usr/bin/env python3
from __future__ import annotations

import argparse
import queue
import sys

import numpy as np
import requests
import sounddevice as sd


INTERMEDIATE_STATUS = 1
FINAL_STATUS = 2


class MicStreamingClient:
    def __init__(
        self,
        base_url: str,
        samplerate: int,
        chunk_ms: int,
        device: int | None,
        queue_sec: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.samplerate = samplerate
        self.chunk_ms = chunk_ms
        self.chunk_samples = max(1, int(round(samplerate * chunk_ms / 1000.0)))
        self.device = device
        max_chunks = max(2, int(round(queue_sec * 1000.0 / chunk_ms)))
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_chunks)
        self.session = requests.Session()
        self.session_id: str | None = None
        self.last_intermediate = ""
        self.use_carriage_return = sys.stdout.isatty()
        self.segment_finished = False

    def audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"\n[audio] {status}")
        audio = np.asarray(indata[:, 0], dtype=np.float32).copy()
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
        self.audio_queue.put(audio)

    def start(self) -> None:
        resp = self.session.post(
            f"{self.base_url}/api/start",
            timeout=30,
            proxies={"http": None, "https": None},
        )
        resp.raise_for_status()
        self.session_id = resp.json()["session_id"]
        self.last_intermediate = ""
        self.segment_finished = False
        print(f"session_id={self.session_id}")

    def post_audio(self, audio: np.ndarray) -> dict:
        resp = self.session.post(
            f"{self.base_url}/api/chunk",
            params={"session_id": self.session_id},
            data=np.ascontiguousarray(audio, dtype=np.float32).tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=30,
            proxies={"http": None, "https": None},
        )
        resp.raise_for_status()
        payload = resp.json()
        payload.setdefault("status", INTERMEDIATE_STATUS)
        return payload

    def finish(self) -> dict:
        resp = self.session.post(
            f"{self.base_url}/api/finish",
            params={"session_id": self.session_id},
            timeout=30,
            proxies={"http": None, "https": None},
        )
        resp.raise_for_status()
        payload = resp.json()
        payload.setdefault("status", FINAL_STATUS)
        return payload

    def show_result(self, payload: dict) -> None:
        status = int(payload.get("status") or INTERMEDIATE_STATUS)
        language = payload.get("language") or ""
        text = payload.get("text") or ""

        if status == FINAL_STATUS:
            if self.last_intermediate and self.use_carriage_return:
                print()
            print(f"[final status=2] language={language!r} text={text!r}", flush=True)
            self.last_intermediate = ""
            self.segment_finished = True
            return

        preview = f"[intermediate status=1] language={language!r} text={text!r}"
        if preview != self.last_intermediate:
            if self.use_carriage_return:
                print("\r" + preview + " " * 8, end="", flush=True)
            else:
                print(preview, flush=True)
            self.last_intermediate = preview

    def run(self) -> None:
        self.start()
        buffer = np.zeros((0,), dtype=np.float32)

        print("Listening... Press Ctrl+C to finish.")
        with sd.InputStream(
            samplerate=self.samplerate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self.audio_callback,
            device=self.device,
        ):
            try:
                while True:
                    try:
                        audio = self.audio_queue.get(timeout=1.0)
                    except queue.Empty:
                        continue
                    buffer = np.concatenate([buffer, audio])
                    while buffer.shape[0] >= self.chunk_samples:
                        chunk = buffer[: self.chunk_samples]
                        buffer = buffer[self.chunk_samples :]
                        self.show_result(self.post_audio(chunk))
                        if self.segment_finished:
                            buffer = np.zeros((0,), dtype=np.float32)
                            self.start()
                            break
            except KeyboardInterrupt:
                print("\nFinishing...")
                if not self.segment_finished and buffer.shape[0] > 0:
                    self.show_result(self.post_audio(buffer))
                if not self.segment_finished:
                    self.show_result(self.finish())


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-ASR microphone streaming test")
    parser.add_argument("--base-url", default="http://117.50.48.111:8000", help="Streaming server base URL")
    parser.add_argument("--samplerate", type=int, default=16000, help="Input sample rate")
    parser.add_argument("--chunk-ms", type=int, default=500, help="Audio chunk size in milliseconds")
    parser.add_argument("--device", type=int, default=None, help="Optional sounddevice input device index")
    parser.add_argument("--queue-sec", type=float, default=6.0, help="Maximum queued microphone backlog in seconds")
    args = parser.parse_args()

    print("=== Qwen3-ASR Streaming Mic Test ===")
    print(f"server={args.base_url}")
    print(f"samplerate={args.samplerate} chunk_ms={args.chunk_ms} queue_sec={args.queue_sec}")

    client = MicStreamingClient(
        base_url=args.base_url,
        samplerate=args.samplerate,
        chunk_ms=args.chunk_ms,
        device=args.device,
        queue_sec=args.queue_sec,
    )
    client.run()


if __name__ == "__main__":
    main()
