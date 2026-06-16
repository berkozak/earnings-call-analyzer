"""
scrape.py - Scrape real earnings call transcripts from StockAnalysis.com (free, no API key).

Replaces ingest.py (FMP API requires paid tier for transcripts).

Strategy:
  1. For each target company, hit stockanalysis.com/stocks/{ticker}/transcripts/
  2. Find links for earnings calls only (slugs containing q1/q2/q3/q4)
  3. Fetch each transcript page and extract paragraph text
  4. Save to transcripts/ directory — same format workflow.py expects

Usage:
    python scrape.py              # fetch all targets, skip files already on disk
    python scrape.py --refresh    # re-fetch even if file already exists
"""

import os
import re
import time
import argparse
import requests
from bs4 import BeautifulSoup

TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "transcripts")
BASE_URL = "https://stockanalysis.com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TARGET_COMPANIES = [
    {"name": "Microsoft",  "ticker": "MSFT"},
    {"name": "Salesforce", "ticker": "CRM"},
    {"name": "HubSpot",    "ticker": "HUBS"},
    {"name": "Atlassian",  "ticker": "TEAM"},
    {"name": "ServiceNow", "ticker": "NOW"},
    {"name": "Snowflake",  "ticker": "SNOW"},
    {"name": "Datadog",    "ticker": "DDOG"},
    {"name": "Workday",    "ticker": "WDAY"},
]

MAX_PER_COMPANY = 4  # most recent N earnings calls per company


def discover_transcript_urls(ticker: str) -> list[str]:
    """Return up to MAX_PER_COMPANY earnings call URLs for this ticker."""
    index_url = f"{BASE_URL}/stocks/{ticker.lower()}/transcripts/"
    resp = requests.get(index_url, headers={**HEADERS, "Referer": BASE_URL}, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    seen = set()
    urls = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        # Only earnings call slugs — they contain q1/q2/q3/q4 followed by the year
        if f"/stocks/{ticker.lower()}/transcripts/" in href and re.search(r"-q[1-4]-\d{4}/?$", href):
            if href not in seen:
                seen.add(href)
                urls.append(BASE_URL + href if href.startswith("/") else href)
        if len(urls) >= MAX_PER_COMPANY:
            break

    return urls


def quarter_year_from_url(url: str) -> tuple[int, int]:
    """Extract (quarter, year) from a slug like .../405185-q2-2026/"""
    match = re.search(r"-q([1-4])-(\d{4})/?$", url.rstrip("/"))
    if match:
        return int(match.group(1)), int(match.group(2))
    return 0, 0


def fetch_transcript_text(url: str) -> str:
    """Fetch a transcript page and return clean paragraph text."""
    resp = requests.get(url, headers={**HEADERS, "Referer": f"{BASE_URL}/stocks/"}, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    paragraphs = [p.get_text(separator=" ").strip() for p in soup.find_all("p")]
    paragraphs = [p for p in paragraphs if p]  # drop blanks
    return "\n\n".join(paragraphs)


def filename_for(ticker: str, quarter: int, year: int) -> str:
    return f"{ticker.lower()}_q{quarter}_{year}.txt"


def run(refresh: bool = False) -> None:
    session_headers = HEADERS.copy()
    fetched = skipped = failed = 0

    for company in TARGET_COMPANIES:
        ticker = company["ticker"]
        name = company["name"]
        print(f"\n{name} ({ticker})")

        try:
            urls = discover_transcript_urls(ticker)
        except Exception as e:
            print(f"  Could not load index: {e}")
            failed += 1
            continue

        if not urls:
            print("  No earnings call transcripts found on index page.")
            continue

        for url in urls:
            quarter, year = quarter_year_from_url(url)
            if not quarter:
                continue

            fname = filename_for(ticker, quarter, year)
            fpath = os.path.join(TRANSCRIPTS_DIR, fname)

            if os.path.exists(fpath) and not refresh:
                print(f"  SKIP  Q{quarter} {year} (already on disk)")
                skipped += 1
                continue

            print(f"  FETCH Q{quarter} {year} ...", end=" ", flush=True)
            try:
                text = fetch_transcript_text(url)
                if not text:
                    print("empty response")
                    failed += 1
                    continue

                header = (
                    f"{name} ({ticker}) Earnings Call Transcript\n"
                    f"Quarter: Q{quarter} {year}\n"
                    f"Source: StockAnalysis.com\n"
                    f"{'='*60}\n\n"
                )
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(header + text)

                print(f"saved ({len(text):,} chars)")
                fetched += 1
            except Exception as e:
                print(f"error: {e}")
                failed += 1

            time.sleep(0.5)  # polite rate limiting

    print(f"\nDone. Fetched: {fetched} | Skipped: {skipped} | Failed: {failed}")
    real = [f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt")]
    print(f"Total transcripts on disk: {len(real)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-fetch transcripts already on disk")
    args = parser.parse_args()
    run(refresh=args.refresh)
