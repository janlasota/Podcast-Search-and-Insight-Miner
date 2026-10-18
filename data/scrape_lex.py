"""Scrape Lex Fridman transcripts into data/raw/lex/<slug>.json.

Each file: {"show", "slug", "url", "title", "date" (YYYY-MM-DD),
            "chapters": [{"start_time", "title"}],
            "segments": [{"speaker", "start_time", "text"}]}

Usage: python data/scrape_lex.py [--limit N]
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup


# Lex's public sitemap of post pages (listed in https://lexfridman.com/sitemap.xml)
SITEMAP = "https://lexfridman.com/post-sitemap.xml"
OUTPUT_DIR = Path(__file__).parent / "raw" / "lex"
USER_AGENT = "Mozilla/5.0 (CS410 course project)"
# Seconds to wait between page requests so we aren't hammering the server
REQUEST_DELAY = 1.0


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def parse(page):
    soup = BeautifulSoup(page, "html.parser")
    # The post title (the page also has an h1.site-title)
    title_element = soup.select_one("h1.entry-title")
    date = re.search(r'"datePublished":"(\d{4}-\d{2}-\d{2})', page)

    chapters, segments, pending_chapter_title = [], [], None
    # Both chapter headings and segments, kept in page order
    for element in soup.select("h2[id^=chapter], div.ts-segment"):
        if element.name == "h2":
            # Remember the title until the next segment gives it a time
            pending_chapter_title = element.get_text(strip=True)
            continue
        timestamp_link = element.select_one(".ts-timestamp a")["href"]
        start_time = float(re.search(r"t=(\d+)", timestamp_link)[1])
        # A chapter starts at the first segment after its heading
        if pending_chapter_title is not None:
            chapters.append({"start_time": start_time, "title": pending_chapter_title})
            pending_chapter_title = None
        # The name is missing when the same person keeps talking
        speaker_element = element.select_one(".ts-name")
        segments.append({
            "speaker": speaker_element.get_text(strip=True) if speaker_element else "",
            "start_time": start_time,
            "text": element.select_one(".ts-text").get_text(strip=True),
        })
    return (title_element.get_text(strip=True) if title_element else "",
            date[1] if date else "", chapters, segments)


def main():
    # Get the list of transcript pages from the sitemap, then download, parse,
    # and save each one as JSON. Episodes that are already saved are skipped,
    # so rerunning picks up where it left off.
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--limit", type=int, default=None,
                            help="stop after this many episodes if set")
    args = arg_parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    urls = re.findall(r"<loc>([^<]*-transcript/)</loc>", fetch(SITEMAP))
    for url in urls[: args.limit]:
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        output_path = OUTPUT_DIR / f"{slug}.json"
        if output_path.exists():
            continue
        title, date, chapters, segments = parse(fetch(url))
        output_path.write_text(json.dumps(
            {"show": "Lex Fridman Podcast", "slug": slug, "url": url, "title": title,
             "date": date, "chapters": chapters, "segments": segments},
            ensure_ascii=False), encoding="utf-8")
        print(f"{slug}: {len(chapters)} chapters, {len(segments)} segments")
        time.sleep(REQUEST_DELAY)


if __name__ == "__main__":
    main()
