"""Download raw English text only; no models, weights, or APIs are involved.

The default is WikiText-2 raw training text, a compact public language-model
benchmark suitable for an RTX 4050 experiment. Review its licence/source
before redistributing it. You can instead pass ``--url`` for any UTF-8 text
corpus you are allowed to use.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import Request, urlopen


WIKITEXT2_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"


def download(url: str, output: str, timeout: int = 60) -> None:
    request = Request(url, headers={"User-Agent": "MiniGPT-from-scratch/1.0"})
    with urlopen(request, timeout=timeout) as response:
        content = response.read()
    text = content.decode("utf-8")
    if len(text) < 10_000:
        raise ValueError(f"Downloaded corpus is unexpectedly small ({len(text)} characters); nothing was saved.")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Downloaded {len(text):,} UTF-8 characters to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a raw training corpus (not a pretrained model)")
    parser.add_argument("--url", default=WIKITEXT2_URL)
    parser.add_argument("--output", default="data/raw/wikitext2_train.txt")
    args = parser.parse_args()
    download(args.url, args.output)


if __name__ == "__main__":
    main()
