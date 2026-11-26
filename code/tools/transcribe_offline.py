"""OPTIONAL first-draft transcription with an OFFLINE Whisper model (Part 1 allows this).

    python tools/transcribe_offline.py D:/ceng442/audio_PRIVATE/dinner.m4a --dialogue-id D07 \
        --out D:/ceng442/drafts/D07_draft.csv [--model medium]

* Runs entirely on your computer (faster-whisper); nothing is uploaded.  The model is
  downloaded once into HF_HOME (set to D:\\ceng442\\whisper_models by setup_windows.ps1).
* Output is a DRAFT: one row per speech segment, speaker column empty.  You must listen to
  the audio and correct every line, assign S1/S2/..., merge/split turns, add [laughs],
  [pause], [overlap], [unclear], and redact names/places/numbers.  Name the tool and model
  in the report ("faster-whisper, Whisper <size>, offline").
* Keep audio in D:\\ceng442\\audio_PRIVATE (outside the repository); never submit it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--dialogue-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="medium", help="tiny/base/small/medium/large-v3")
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    args = ap.parse_args(argv)
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SystemExit("pip install faster-whisper   (or run setup_windows.ps1 -WithWhisper)")

    model = WhisperModel(args.model, device=args.device, compute_type="int8")
    segments, info = model.transcribe(args.audio, language="tr", vad_filter=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialogue_id", "turn_id", "speaker", "role", "text", "start_s", "end_s"])
        for seg in segments:
            n += 1
            w.writerow([args.dialogue_id, n, "", "", seg.text.strip(), f"{seg.start:.1f}", f"{seg.end:.1f}"])
            print(f"[{seg.start:7.1f}] {seg.text.strip()}")
    print(f"\n{n} draft segments -> {out}\nNow correct every line while listening to the audio.")


if __name__ == "__main__":
    main()
