"""Published interview (YouTube) -> draft turns + review page + dialogues.csv row.

    python tools/youtube_to_turns.py "https://www.youtube.com/watch?v=O0tTa7GMq1o" \
        --dialogue-id D05 --start 0:00 --end 9:00 [--speakers 2 --roles interviewer interviewee]

1. Downloads ONLY the audio track (m4a) with yt-dlp into D:\\ceng442\\youtube\\ (published
   content, no consent needed; still keep it out of git).
2. Reads channel, title and upload date, and prints the dialogues.csv row in the group's
   format:  D05,interview,published,<topic>,2,<you>,"YouTube, <channel>, <title>, <date> (m:ss-m:ss), <url>"
3. Transcribes the excerpt offline with Whisper (same as transcribe_offline.py) and writes
   D05_draft.csv and D05_review.html into D:\\ceng442\\drafts.
Pick a 20-150-turn continuous excerpt with --start/--end (short question-answer parts give
more turns).  Names of people who are not public figures become [NAME].
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcribe_offline as tr  # noqa: E402


def download(url: str, folder: Path) -> tuple[Path, dict]:
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt-dlp is missing: setup_windows.bat -WithWhisper  (or pip install yt-dlp)")
    folder.mkdir(parents=True, exist_ok=True)
    opts = {"format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(folder / "%(id)s.%(ext)s"),
            "quiet": True, "noprogress": False, "noplaylist": True}
    try:  # yt-dlp needs a JavaScript runtime for YouTube; the pip package "deno" provides one
        import deno
        opts["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except Exception:
        pass
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
        path = Path(y.prepare_filename(info))
    return path, info


def source_field(info: dict, start: str | None, end: str | None) -> str:
    d = info.get("upload_date") or ""
    date = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d
    t0 = start or "0:00"
    t1 = end or tr.fmt_time(info.get("duration") or 0).split(".")[0]
    url = f"https://youtu.be/{info['id']}" if info.get("id") else info.get("webpage_url", "")
    channel = info.get("channel") or info.get("uploader") or "?"
    return f"YouTube, {channel}, {info.get('title', '?')}, {date} ({t0}-{t1}), {url}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    tr.add_args(ap)
    ap.add_argument("--topic", default="", help="topic for dialogues.csv, e.g. 'spor'")
    ap.add_argument("--collected-by", default="", help="your name as in the plan, e.g. Fatih")
    ap.add_argument("--audio-dir", default=str(Path(os.environ.get("CENG442_HOME", "D:/ceng442")) / "youtube"))
    ap.add_argument("--info-only", action="store_true", help="only download and print the dialogues row")
    args = ap.parse_args(argv)
    if not args.roles:
        args.roles = ["interviewer", "interviewee"] + ["interviewee"] * max(0, args.speakers - 2)

    audio, info = download(args.url, Path(args.audio_dir))
    src = source_field(info, args.start, args.end)
    row = [args.dialogue_id, "interview", "published", args.topic, args.speakers, args.collected_by, src]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.dialogue_id}_dialogue_row.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialogue_id", "type", "setting", "topic", "n_speakers", "collected_by", "source"])
        w.writerow(row)
    print(f"audio: {audio}\nduration: {tr.fmt_time(info.get('duration') or 0)}")
    print("dialogues.csv row (also saved to", out_dir / f"{args.dialogue_id}_dialogue_row.csv", "):")
    csv.writer(sys.stdout).writerow(row)
    if args.info_only:
        return
    args.device = args.device or tr.default_device()
    turns, dropped = tr.transcribe(audio, args)
    tr.write_outputs(turns, dropped, args, audio.resolve(), out_dir,
                     meta={"source": src, "title": info.get("title"), "url": args.url})


if __name__ == "__main__":
    main()
