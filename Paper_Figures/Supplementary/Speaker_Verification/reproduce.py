"""Run speaker verification on six calibration recordings using the CPU."""
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
import wave

import numpy as np
import sherpa_onnx

REPEATS = 10
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


def normalize(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Invalid speaker embedding")
    return vector / length


def load_audio(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected mono 16-bit PCM in {path.name}")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        return wav.getframerate(), samples.astype(np.float32) / 32768.0


def similarity(encoder, centroid, rate, samples):
    stream = encoder.create_stream()
    stream.accept_waveform(rate, samples)
    if not encoder.is_ready(stream):
        raise ValueError("Insufficient speech for verification")
    embedding = normalize(np.asarray(encoder.compute(stream), dtype=np.float32))
    return float(centroid @ embedding)


def main():
    with np.load(ROOT / "model" / "voice_profile.npz", allow_pickle=False) as profile:
        metadata = json.loads(str(profile["metadata"]))
        centroid = normalize(profile["centroid"])
        threshold = float(profile["threshold"])
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Encoder does not match the enrolled speaker profile")
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(MODEL), num_threads=2, provider="cpu"
    )
    encoder = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    print(f"Cosine threshold {threshold:.6f}")
    print(f"CPU latency per clip (1 warm-up, {REPEATS} timed runs)")
    print("Sample             Similarity   Mean latency   Decision")
    timings = []
    matches = 0
    for group in ("target", "non_target"):
        for index in range(1, 4):
            path = ROOT / "examples" / group / f"{index}.wav"
            rate, samples = load_audio(path)
            similarity(encoder, centroid, rate, samples)  # Warm up this clip.
            elapsed = []
            for _ in range(REPEATS):
                start = perf_counter_ns()
                score = similarity(encoder, centroid, rate, samples)
                elapsed.append((perf_counter_ns() - start) / 1e6)
            timings.extend(elapsed)
            accepted = score >= threshold
            matches += accepted == (group == "target")
            print(f"{group + '/' + path.name:<19}{score:.6f}     {np.mean(elapsed):8.2f} ms    {'ACCEPT' if accepted else 'REJECT'}")
    print(f"Mean extraction-to-score latency across {len(timings)} runs: {np.mean(timings):.2f} ms")
    print(f"{matches}/6 decisions matched the example labels")
    if matches != 6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
