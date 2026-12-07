"""Generate and validate the free British Emma recordings for Idiom Adventure.
Only authored study sentences in idiomPairs are inputs; no quiz or learner data.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audio" / "examples"
MANIFEST = OUT / "manifest.json"
MODEL, VOICE, SPEED = "hexgrad/Kokoro-82M", "bf_emma", 0.9


def normalize(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def read_tasks():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    match = re.search(r"\bconst\s+idiomPairs\s*=\s*", html)
    if not match:
        raise ValueError("Missing idiomPairs study data")
    study, _ = json.JSONDecoder().raw_decode(html, match.end())
    if not isinstance(study, dict) or not study:
        raise ValueError("Empty idiomPairs study data")
    tasks = {}
    for pair in study.values():
        for row in pair:
            sentence = normalize(row[0])
            if not sentence or len(sentence) > 400:
                raise ValueError(f"Unexpected study sentence: {sentence!r}")
            digest = hashlib.sha256(f"{MODEL}|{VOICE}|{SPEED}|{sentence}".encode()).hexdigest()[:28]
            tasks[sentence] = f"audio/examples/{digest}.mp3"
    return dict(sorted(tasks.items()))


def valid_mp3(path):
    if not path.is_file() or path.stat().st_size < 1000:
        return False
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
         "-i", str(path), "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    return r.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", action="store_true", help="Validate and count English input sentences only")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing published MP3s without loading Kokoro")
    args = parser.parse_args()
    tasks = read_tasks()
    print(f"{len(tasks)} distinct authored English study sentences", flush=True)
    if args.check_source:
        return
    proposed = {"version": 1, "voice": VOICE, "language": "en-GB", "clips": tasks}
    missing = [(text, ROOT / rel) for text, rel in tasks.items() if not valid_mp3(ROOT / rel)]
    if args.verify_only:
        if missing or not MANIFEST.is_file() or json.loads(MANIFEST.read_text(encoding="utf-8")) != proposed:
            raise RuntimeError(f"Manifest is not current or {len(missing)} MP3 files could not be decoded")
        return
    if missing:
        import numpy as np
        import soundfile as sf
        import torch
        from kokoro import KPipeline
        torch.set_num_threads(2)
        pipeline = KPipeline(lang_code="b", repo_id=MODEL, device="cpu")
        OUT.mkdir(parents=True, exist_ok=True)
        for text, path in missing:
            chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipeline(text, voice=VOICE, speed=SPEED) if audio is not None]
            if not chunks:
                raise RuntimeError(f"No speech generated for: {text!r}")
            wave = np.concatenate([x for chunk in chunks for x in (chunk, np.zeros(1800, dtype=np.float32))])
            wav = io.BytesIO()
            sf.write(wav, wave, 24000, format="WAV")
            tmp = path.with_suffix(".tmp.mp3")
            subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0",
                 "-c:a", "libmp3lame", "-b:a", "64k", str(tmp)],
                input=wav.getvalue(), check=True,
            )
            if not valid_mp3(tmp):
                raise RuntimeError(f"Generated MP3 could not be decoded: {path.name}")
            tmp.replace(path)
            print(f"Generated: {path.name}", flush=True)
    MANIFEST.write_text(json.dumps(proposed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(tasks)} verified British English recordings ({len(missing)} newly rendered)", flush=True)


if __name__ == "__main__":
    main()
