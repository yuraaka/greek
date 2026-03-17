#!/usr/bin/env python3
"""
Download and transcribe Omilo Easy Greek Stories podcast episodes.
Usage:
    python download.py                  # download all episodes
    python download.py 37               # download episode 37
    python download.py 35-38            # download episodes 35 to 38
    python download.py 37 --transcribe  # download + transcribe with whisper
    python download.py --transcribe-all # transcribe all downloaded MP3s
"""

import subprocess, sys, os, argparse, json, re, xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

RSS_URL = "https://anchor.fm/s/5b00b760/podcast/rss"
OUT_DIR = Path("omilo_episodes")
TRANSCRIPT_DIR = Path("omilo_transcripts")
CACHE_FILE = OUT_DIR / ".rss_cache.json"


def run(cmd, **kw):
    print(f"  → {' '.join(cmd)}")
    return subprocess.run(cmd, **kw)


def fetch_rss():
    """Parse RSS feed and build {episode_number: mp3_url} mapping."""
    if CACHE_FILE.exists():
        print("Using cached RSS info...")
        with open(CACHE_FILE) as f:
            return json.load(f)

    print("Fetching RSS feed...")
    with urlopen(RSS_URL) as resp:
        raw = resp.read()

    root = ET.fromstring(raw)
    ns = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}
    ep_map = {}

    for item in root.iter("item"):
        title = item.findtext("title", "")
        enclosure = item.find("enclosure")
        if enclosure is None:
            continue
        url = enclosure.get("url", "")
        if not url:
            continue

        # Extract episode number from title
        # Patterns: "#37", "Story #37", "story-37", "Stories 37"
        m = (re.search(r'#(\d+)', title) or
             re.search(r'(?:story|stories|episode)[- _]*(\d+)', title, re.I))
        if m:
            ep_num = int(m.group(1))
            ep_map[str(ep_num)] = {"url": url, "title": title}

    OUT_DIR.mkdir(exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump(ep_map, f, indent=2, ensure_ascii=False)

    print(f"Found {len(ep_map)} episodes in RSS feed.\n")
    return ep_map


def download_mp3(url, output_path):
    """Download MP3 directly via curl (no yt-dlp needed)."""
    run(["curl", "-L", "-o", str(output_path), url])


def transcribe(mp3_path, model="medium"):
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    run([
        "whisper", str(mp3_path),
        "--language", "el",
        "--model", model,
        "--output_dir", str(TRANSCRIPT_DIR),
        "--output_format", "all",
    ])
    txt = TRANSCRIPT_DIR / f"{mp3_path.stem}.txt"
    if txt.exists():
        print(f"  ✓ Transcript: {txt}")
        print(f"  ✓ SRT subs:   {TRANSCRIPT_DIR / f'{mp3_path.stem}.srt'}")


def find_mp3(ep_num):
    p = OUT_DIR / f"story{ep_num}.mp3"
    return p if p.exists() else None


def main():
    parser = argparse.ArgumentParser(description="Omilo podcast downloader")
    parser.add_argument("episodes", nargs="?", default="all",
                        help="Episode number (37), range (35-38), or 'all'")
    parser.add_argument("--transcribe", "-t", action="store_true",
                        help="Transcribe with Whisper after downloading")
    parser.add_argument("--model", "-m", default="medium",
                        help="Whisper model: tiny/base/small/medium/large-v3")
    parser.add_argument("--only-transcribe", action="store_true",
                        help="Skip download, only transcribe specified episodes")
    parser.add_argument("--transcribe-all", action="store_true",
                        help="Transcribe all MP3s found in omilo_episodes/")
    parser.add_argument("--refresh", action="store_true",
                        help="Re-fetch RSS (ignore cache)")
    parser.add_argument("--list", action="store_true",
                        help="List all available episodes and exit")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    # Transcribe all existing MP3s
    if args.transcribe_all:
        mp3s = sorted(OUT_DIR.glob("*.mp3"))
        if not mp3s:
            print(f"No MP3 files found in {OUT_DIR}/")
            return
        print(f"Found {len(mp3s)} files to transcribe (model={args.model})\n")
        skipped = 0
        for mp3 in mp3s:
            txt = TRANSCRIPT_DIR / f"{mp3.stem}.txt"
            if txt.exists():
                skipped += 1
                continue
            print(f"[{mp3.name}]")
            transcribe(mp3, args.model)
            print()
        if skipped:
            print(f"Skipped {skipped} already transcribed files.")
        print("Done!")
        return

    # Delete cache if refresh requested
    if args.refresh and CACHE_FILE.exists():
        CACHE_FILE.unlink()

    # Fetch RSS
    if not args.only_transcribe:
        ep_map = fetch_rss()
        if not ep_map:
            print("Could not get episode list. Exiting.")
            return
    else:
        ep_map = {}

    # List mode
    if args.list:
        for num in sorted(ep_map.keys(), key=int):
            info = ep_map[num]
            title = info["title"] if isinstance(info, dict) else ""
            downloaded = "✓" if find_mp3(int(num)) else " "
            print(f"  [{downloaded}] #{num:>2}  {title}")
        return

    # Parse episode range
    if args.episodes == "all":
        if ep_map:
            eps = sorted(int(k) for k in ep_map.keys())
        else:
            eps = list(range(1, 39))
    elif "-" in args.episodes:
        start, end = args.episodes.split("-")
        eps = list(range(int(start), int(end) + 1))
    else:
        eps = [int(args.episodes)]

    print(f"Episodes: {eps}")
    print(f"Output:   {OUT_DIR}/\n")

    for ep in eps:
        print(f"[Episode {ep}]")

        if not args.only_transcribe:
            entry = ep_map.get(str(ep))
            if not entry:
                print(f"  ⚠ Episode {ep} not found in RSS feed, skipping\n")
                continue
            url = entry["url"] if isinstance(entry, dict) else entry
            out = OUT_DIR / f"story{ep}.mp3"
            if out.exists():
                print(f"  Already downloaded: {out}")
            else:
                download_mp3(url, out)

        if args.transcribe or args.only_transcribe:
            mp3 = find_mp3(ep)
            if mp3:
                txt = TRANSCRIPT_DIR / f"{mp3.stem}.txt"
                if txt.exists():
                    print(f"  Already transcribed: {txt}")
                else:
                    print(f"  Transcribing {mp3.name} (model={args.model})...")
                    transcribe(mp3, args.model)
            else:
                print(f"  ⚠ Audio not found for episode {ep}")

        print()

    print("Done!")


if __name__ == "__main__":
    main()
