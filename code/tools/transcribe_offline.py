"""Draft transcription of a recording with an OFFLINE Whisper model (Part 1 allows this).

    python tools/transcribe_offline.py D:/ceng442/audio_PRIVATE/kayit3.m4a --dialogue-id D01 \
        --speakers 2 --roles friend friend [--start 0:30 --end 9:45] [--model large-v3-turbo]

Everything runs on your own computer (faster-whisper).  The model is downloaded once into
HF_HOME (D:\\ceng442\\whisper_models, set by setup_windows.ps1).  Nothing is uploaded.

Output, in D:\\ceng442\\drafts (or --out-dir):
  D01_draft.csv    the draft in the corpus format: dialogue_id,turn_id,speaker,role,text
  D01_review.html  open it in a browser: play each turn, fix the text and the speaker, add
                   short replies the model missed ("Hı hı.", "Evet.") and the marks
                   [laughs] [pause] [overlap] [unclear] [NAME] [PLACE] [NUMBER] with buttons,
                   then "CSV indir" saves the corrected dialogue.  THE DRAFT IS NOT THE
                   TRANSCRIPT: every line must be checked while listening (assignment rule).

What the draft already does
  * splits the speech into chunks at short silences and GUESSES the speaker of each chunk
    from its voice (tools/speakers.py); consecutive chunks of one speaker form one turn;
  * inserts [pause] where a speaker is silent for more than 2 s inside a turn;
  * turns Whisper's own non-speech notes ("(Gülüşmeler)", "[Gülüyor]") into [laughs];
  * removes the typical Whisper hallucinations on silence ("Altyazı M.K.",
    "İzlediğiniz için teşekkürler") and lists them in the review page;
  * marks words with low recognition confidence so you know where to listen carefully.
What it cannot do (you add these while listening): [overlap], most [laughs], short
backchannels that Whisper skipped, real names -> [NAME].
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

LAUGH = re.compile(r"[\[(*]\s*(gül\w*|kahkaha\w*|laugh\w*)\s*[\])*]|\b(ha){3,}\b|\b(he){3,}\b", re.I)
NOISE = re.compile(r"[\[(*]\s*(müzik|music|alkış\w*|applause|sessizlik|silence)\s*[\])*]", re.I)
HALLU = re.compile(r"altyaz[ıi]|izlediğiniz için|abone ol|subtitles by|www\.|\.com\b|m\.k\.", re.I)
PROMPT = "Hı hı. Evet. Aynen ya. Ee, ıı, şey... Tamam. Hmm, yok ya. Gerçekten mi?"


def parse_time(s: str | None) -> float | None:
    if not s:
        return None
    parts = [float(p) for p in s.split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def clean_words(words: list[dict]) -> tuple[list[dict], list[str]]:
    """Map Whisper's laughter notes to [laughs], drop noise notes and hallucinated lines."""
    out, dropped = [], []
    for w in words:
        t = w["word"].strip()
        if not t:
            continue
        if HALLU.search(t):
            dropped.append(f"{fmt_time(w['start'])} {t}")
            continue
        if LAUGH.fullmatch(t.strip(".,!? ")) or LAUGH.search(t) and len(t) < 15:
            t = "[laughs]"
        elif NOISE.search(t):
            dropped.append(f"{fmt_time(w['start'])} {t}")
            continue
        out.append({**w, "word": t})
    return out, dropped


def chunk_words(words: list[dict], gap: float = 0.35) -> list[list[dict]]:
    """Split the word stream at silences >= gap seconds and at sentence ends: the places
    where the speaker may change."""
    chunks, cur = [], []
    for w in words:
        prev_end_sentence = bool(cur) and cur[-1]["word"].rstrip().endswith((".", "?", "!", "…"))
        if cur and (w["start"] - cur[-1]["end"] >= gap or w.get("seg") != cur[-1].get("seg")
                    and w["start"] - cur[-1]["end"] >= 0.15 or prev_end_sentence):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def build_turns(chunks: list[list[dict]], speakers: list[int], pause: float = 2.0,
                low_conf: float = 0.5) -> list[dict]:
    """Merge consecutive chunks of the same speaker into turns; add [pause] for long gaps."""
    turns = []
    for ch, sp in zip(chunks, speakers):
        if turns and turns[-1]["speaker"] == sp:
            t = turns[-1]
            if ch[0]["start"] - t["end"] > pause:
                t["words"].append({"word": "[pause]", "start": t["end"], "end": ch[0]["start"], "probability": 1})
            t["words"].extend(ch)
            t["end"] = ch[-1]["end"]
        else:
            turns.append({"speaker": sp, "start": ch[0]["start"], "end": ch[-1]["end"], "words": list(ch)})
    for t in turns:
        text = " ".join(w["word"] for w in t["words"])
        text = re.sub(r"\s+([.,!?;:…])", r"\1", text)
        t["text"] = text.strip()
        t["low"] = sorted({w["word"].strip(".,!?;:…") for w in t["words"]
                           if w.get("probability", 1) < low_conf and not w["word"].startswith("[")})
        del t["words"]
    return turns


def anonymize(text: str, names: list[str], places: list[str]) -> str:
    """Replace the given names / places (and their suffixed forms, e.g. "Kübra'yla",
    "Kübra 'yla") with [NAME] / [PLACE].  A pre-pass only: read every line anyway."""
    text = re.sub(r"(\w) ['’](\w)", r"\1'\2", text)  # Whisper writes "Ankara 'ya"
    for terms, mark in ((places, "[PLACE]"), (names, "[NAME]")):
        for term in sorted(terms or [], key=len, reverse=True):
            pat = re.compile(r"(?<![\w\[])" + re.escape(term) + r"(?:['’](\w+)|(?=\W|$))", re.I)
            text = pat.sub(lambda m: mark + (f"'{m.group(1)}" if m.group(1) else ""), text)
    return text


def write_outputs(turns, dropped, args, audio_path: Path, out_dir: Path, meta: dict | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in turns:
        t["text"] = anonymize(t["text"], getattr(args, "names", None), getattr(args, "places", None))
    roles = args.roles or []
    role_of = {i + 1: (roles[i] if i < len(roles) else "") for i in range(max(args.speakers, len(roles)))}
    csv_path = out_dir / f"{args.dialogue_id}_draft.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialogue_id", "turn_id", "speaker", "role", "text"])
        for i, t in enumerate(turns, 1):
            w.writerow([args.dialogue_id, i, f"S{t['speaker']}", role_of.get(t["speaker"], ""), t["text"]])
    data = {
        "dialogue_id": args.dialogue_id, "audio_name": audio_path.name,
        "audio_rel": os.path.relpath(audio_path, out_dir).replace("\\", "/") if audio_path.drive == out_dir.drive else "",
        "n_speakers": args.speakers, "roles": {f"S{k}": v for k, v in role_of.items()},
        "model": args.model, "dropped": dropped, "meta": meta or {},
        "turns": [{"speaker": f"S{t['speaker']}", "start": round(t["start"], 2), "end": round(t["end"], 2),
                   "text": t["text"], "low": t["low"], "checked": False} for t in turns],
    }
    tpl = (Path(__file__).parent / "review_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    html_path = out_dir / f"{args.dialogue_id}_review.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"\n{len(turns)} draft turns")
    print(f"  draft CSV  : {csv_path}")
    print(f"  review page: {html_path}   <- open in Chrome/Edge, listen and correct every line")
    if dropped:
        print(f"  removed {len(dropped)} non-speech/hallucinated pieces (listed in the review page)")
    if not 20 <= len(turns) <= 150:
        print("  NOTE: a dialogue must have 20-150 turns; choose --start/--end accordingly.")
    return csv_path, html_path


def transcribe(audio_path: Path, args) -> tuple[list[dict], list[str]]:
    try:
        from faster_whisper import WhisperModel, decode_audio
    except ImportError:
        raise SystemExit("faster-whisper is missing: setup_windows.bat -WithWhisper  (or pip install faster-whisper)")
    from speakers import SR

    audio = load_audio(audio_path, decode_audio, SR)
    words_json = Path(args.out_dir) / f"{args.dialogue_id}_words.json"
    if args.reuse_words and words_json.exists():
        print(f"re-using recognised words from {words_json} (no new transcription)")
        saved = json.loads(words_json.read_text(encoding="utf-8"))
        return segment(audio, saved["words"], args)
    t0 = parse_time(args.start) or 0.0
    t1 = parse_time(args.end) or len(audio) / SR
    clip = audio[int(t0 * SR): int(t1 * SR)]
    print(f"audio {fmt_time(len(audio) / SR)}; transcribing {fmt_time(t0)}-{fmt_time(t1)} "
          f"with {args.model} on {args.device} (first run downloads the model)...")
    model = WhisperModel(args.model, device=args.device,
                         compute_type="int8" if args.device == "cpu" else "default")
    segments, _ = model.transcribe(
        clip, language="tr", beam_size=5, word_timestamps=True, condition_on_previous_text=False,
        initial_prompt=(PROMPT + " " + args.prompt).strip() if getattr(args, "prompt", "") else PROMPT,
        hotwords=getattr(args, "hotwords", None) or None, vad_filter=True,
        vad_parameters={"threshold": 0.35, "min_speech_duration_ms": 80, "min_silence_duration_ms": 300,
                        "speech_pad_ms": 150},
        hallucination_silence_threshold=2.0)
    words = []
    for si, seg in enumerate(segments):
        print(f"[{fmt_time(seg.start + t0)}] {seg.text.strip()}")
        for w in seg.words or []:
            words.append({"word": w.word, "start": w.start + t0, "end": w.end + t0,
                          "probability": w.probability, "seg": si})
    words_json.parent.mkdir(parents=True, exist_ok=True)
    words_json.write_text(json.dumps({"model": args.model, "words": words}, ensure_ascii=False), encoding="utf-8")
    return segment(audio, words, args)


def segment(audio, words, args):
    from speakers import guess_speakers
    words, dropped = clean_words(words)
    chunks = chunk_words(words, args.gap)
    spans = [(c[0]["start"], c[-1]["end"]) for c in chunks]
    speakers = guess_speakers(audio, spans, args.speakers)
    args.speakers = max(speakers) if speakers else 1
    print(f"speakers: {args.speakers}")
    return build_turns(chunks, speakers), dropped


def load_audio(path: Path, decode_audio, sr: int):
    """Decode to mono float32 at sr Hz; falls back to the ffmpeg program if PyAV fails."""
    try:
        return decode_audio(str(path), sampling_rate=sr)
    except Exception as e:
        import shutil
        import subprocess
        import numpy as np
        if not shutil.which("ffmpeg"):
            raise SystemExit(f"could not decode {path}: {e}  (install ffmpeg or a compatible PyAV)")
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le",
                              "-ac", "1", "-ar", str(sr), "-"], check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()


def default_device() -> str:
    try:
        import ctranslate2
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def add_args(ap: argparse.ArgumentParser):
    ap.add_argument("--dialogue-id", required=True)
    ap.add_argument("--speakers", type=int, default=0,
                    help="number of speakers in the excerpt (0 = estimate from the voices, 2-5)")
    ap.add_argument("--prompt", default="", help="extra context words for Whisper (e.g. Gemini Claude Yargıtay)")
    ap.add_argument("--hotwords", default="", help="words Whisper should prefer, space separated")
    ap.add_argument("--names", nargs="*", default=[], help="person names to replace with [NAME]")
    ap.add_argument("--places", nargs="*", default=[], help="places/schools/workplaces to replace with [PLACE]")
    ap.add_argument("--reuse-words", action="store_true",
                    help="re-segment the saved <id>_words.json instead of transcribing again")
    ap.add_argument("--roles", nargs="*", help="role of S1 S2 ... e.g. mother daughter (lower-case English)")
    ap.add_argument("--start", help="excerpt start, m:ss (optional)")
    ap.add_argument("--end", help="excerpt end, m:ss (optional)")
    ap.add_argument("--model", default="large-v3-turbo",
                    help="large-v3-turbo (default, good Turkish, fast), large-v3 (best, slow on CPU), medium, small")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if an NVIDIA GPU is found)")
    ap.add_argument("--gap", type=float, default=0.35, help="silence (s) that may separate two speakers")
    ap.add_argument("--out-dir", default=str(Path(os.environ.get("CENG442_HOME", "D:/ceng442")) / "drafts"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    add_args(ap)
    args = ap.parse_args(argv)
    args.device = args.device or default_device()
    audio_path = Path(args.audio).resolve()
    turns, dropped = transcribe(audio_path, args)
    write_outputs(turns, dropped, args, audio_path, Path(args.out_dir).resolve())


if __name__ == "__main__":
    main()
