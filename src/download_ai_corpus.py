"""Download a small, focused AI corpus from Wikipedia's public API.

The corpus is intentionally topic-specific: it is useful for demonstrating a
from-scratch MiniGPT that continues AI-related prompts, rather than for
building a general-purpose assistant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ARTICLE_TITLES = (
    "Artificial intelligence",
    "Machine learning",
    "Deep learning",
    "Artificial neural network",
    "Natural language processing",
    "Large language model",
    "Generative artificial intelligence",
    "Transformer (deep learning architecture)",
    "Reinforcement learning",
    "Supervised learning",
    "Unsupervised learning",
    "Computer vision",
    "AI alignment",
    "AI safety",
    "Explainable artificial intelligence",
    "Ethics of artificial intelligence",
    "Prompt engineering",
    "Artificial general intelligence",
)

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "MiniLLM educational corpus builder/1.0"


def safe_filename(title: str) -> str:
    """Return a readable filename for an article title."""
    return re.sub(r"[^a-z0-9]+", "_", title.casefold()).strip("_") + ".txt"


def download_article(title: str, timeout: int = 30, retries: int = 3) -> str:
    """Fetch one article's plaintext extract from the MediaWiki API."""
    query = urlencode({
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": "1", "redirects": "1", "titles": title,
    })
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            break
        except HTTPError as error:
            if error.code != 429 or attempt == retries:
                raise
            delay = 5 * (attempt + 1)
            print(f"  Wikipedia rate-limited this request; retrying in {delay}s.")
            time.sleep(delay)
    page = next(iter(payload["query"]["pages"].values()))
    text = page.get("extract", "").strip()
    if not text:
        raise ValueError(f"No plaintext extract returned for {title!r}")
    return text


def download_corpus(output_dir: str | Path, titles: tuple[str, ...] = ARTICLE_TITLES) -> list[Path]:
    """Download articles and return their paths, failing clearly per article."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, title in enumerate(titles, start=1):
        path = destination / safe_filename(title)
        if path.is_file() and path.stat().st_size > 0:
            print(f"[{index}/{len(titles)}] Keeping existing {title}")
        else:
            print(f"[{index}/{len(titles)}] Downloading {title}")
            text = download_article(title)
            path.write_text(text + "\n", encoding="utf-8")
            # Be polite to the public API and avoid another burst limit.
            time.sleep(1)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a focused AI text corpus from Wikipedia")
    parser.add_argument("--output", default="data/raw/ai", help="Directory for downloaded .txt files")
    args = parser.parse_args()
    paths = download_corpus(args.output)
    total_bytes = sum(path.stat().st_size for path in paths)
    print(f"Downloaded {len(paths)} articles / {total_bytes:,} bytes to {args.output}")


if __name__ == "__main__":
    main()
