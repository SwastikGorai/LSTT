"""Create synthetic failure-mode fixtures inside recordings/wav16k/ (gitignored, private)."""

import wave
from pathlib import Path

import numpy as np

WAV_DIR = Path("recordings/wav16k")
SR = 16000


def read(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def write(path, pcm16):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.asarray(pcm16, dtype="<i2").tobytes())


def main():
    rng = np.random.default_rng(1234)
    write(WAV_DIR / "TEST_silence_5s.wav", np.zeros(SR * 5, dtype="<i2"))
    # low-level noise ~ -50 dBFS RMS (sigma 0.003 of full scale)
    noise = np.clip(rng.normal(0.0, 0.003, SR * 5), -1, 1)
    write(WAV_DIR / "TEST_noise_5s.wav", np.round(noise * 32767).astype("<i2"))

    r2 = read(WAV_DIR / "Recording_2.wav")
    write(WAV_DIR / "TEST_short_2_4s.wav", r2[: int(2.4 * SR)])

    r1 = read(WAV_DIR / "Recording.wav")
    long = np.concatenate([r1, r2])
    write(WAV_DIR / "TEST_long_39_5s.wav", long)

    for name in ["TEST_silence_5s.wav", "TEST_noise_5s.wav", "TEST_short_2_4s.wav", "TEST_long_39_5s.wav"]:
        p = WAV_DIR / name
        with wave.open(str(p), "rb") as w:
            n = w.getnframes()
            print(f"{name}: {n / SR:.3f}s, {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
