# coding=utf-8
import argparse
import time
from typing import Tuple

import numpy as np
import requests
import soundfile as sf


def read_audio(path: str) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1).astype(np.float32)
    return wav, int(sr)


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
    if src_sr == dst_sr:
        return wav.astype(np.float32, copy=False)
    duration = wav.shape[0] / float(src_sr)
    out_len = int(round(duration * dst_sr))
    if out_len <= 0:
        return np.zeros((0,), dtype=np.float32)
    x_old = np.linspace(0.0, duration, num=wav.shape[0], endpoint=False)
    x_new = np.linspace(0.0, duration, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal HTTP client for Qwen3-ASR streaming demo")
    parser.add_argument("audio", help="Local wav/audio file path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8002", help="Streaming demo base URL")
    parser.add_argument("--chunk-ms", type=int, default=500, help="Chunk size in milliseconds")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between chunks; use 0.5 to simulate realtime for 500ms chunks")
    args = parser.parse_args()

    wav, sr = read_audio(args.audio)
    wav16k = resample_linear(wav, sr, 16000)
    chunk_samples = max(1, int(round(16000 * args.chunk_ms / 1000.0)))

    session = requests.Session()

    start_resp = session.post(f"{args.base_url}/api/start", timeout=30)
    start_resp.raise_for_status()
    session_id = start_resp.json()["session_id"]
    print(f"session_id={session_id}")

    last_text = ""
    last_language = ""

    for i in range(0, wav16k.shape[0], chunk_samples):
        chunk = np.ascontiguousarray(wav16k[i:i + chunk_samples], dtype=np.float32)
        resp = session.post(
            f"{args.base_url}/api/chunk",
            params={"session_id": session_id},
            data=chunk.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        last_language = payload.get("language", "")
        last_text = payload.get("text", "")
        print(f"chunk={i // chunk_samples + 1:03d} language={last_language!r} text={last_text!r}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    finish_resp = session.post(
        f"{args.base_url}/api/finish",
        params={"session_id": session_id},
        timeout=30,
    )
    finish_resp.raise_for_status()
    payload = finish_resp.json()
    print("final_language=", payload.get("language", ""))
    print("final_text=", payload.get("text", ""))


if __name__ == "__main__":
    main()
