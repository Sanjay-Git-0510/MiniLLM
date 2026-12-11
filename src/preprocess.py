"""Corpus cleaning and document-level splitting for MiniGPT.

Run this module before training. It deliberately does not download data: put
plain UTF-8 English ``.txt`` files in a directory and pass all of them with
``--input data/raw/*.txt`` (PowerShell expands the wildcard).
"""

from __future__ import annotations

import argparse
from glob import glob, has_magic
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable, List, Sequence


# Corrections found in the original educational AI corpus. General automatic
# word splitting is unsafe, so this list is intentionally explicit and easy to
# extend after reviewing a preprocessing report.
KNOWN_JOINED_WORDS = {
    "legendsautomata": "legends automata", "followed byAI": "followed by AI",
    "tried toapproach": "tried to approach", "computation andcontrol": "computation and control",
    "ofcognitive": "of cognitive", "includereasoning": "include reasoning",
    "haveenabled": "have enabled", "imagenatural": "image natural",
    "term themachine": "term the machine", "philosophicalquestions": "philosophical questions",
    "humanmachine": "human-machine", "diagnosis andtreatment": "diagnosis and treatment",
    "developmentof": "development of", "act inways": "act in ways",
    "old-fashionedAI": "old-fashioned AI", "neuralnetwork": "neural-network",
    "naturalselection": "natural selection", "playingto": "playing to",
    "ability toexhibit": "ability to exhibit", "hasbeen": "has been",
    "applicationsemerging": "applications emerging", "systems in": "systems in",
    "feedbackand": "feedback and", "currentfocus": "current focus",
    "healthcare andfinance": "healthcare and finance", "theirgovernance": "their governance",
    "appropriatesocial": "appropriate social", "minimizingpotential": "minimizing potential",
}


def expand_input_paths(paths: Sequence[str | Path]) -> List[Path]:
    """Expand wildcard inputs before loading files.

    PowerShell does not always expand wildcards for Python commands, so accept
    both literal file paths and patterns such as ``data/raw/ai/*.txt``.
    """
    expanded: List[Path] = []
    for raw_path in paths:
        pattern = str(raw_path)
        if has_magic(pattern):
            matches = [Path(match) for match in sorted(glob(pattern))]
            if not matches:
                raise FileNotFoundError(
                    f"Input pattern matched no files: {pattern}. "
                    "Create the directory and add one or more .txt files first."
                )
            expanded.extend(matches)
        else:
            expanded.append(Path(pattern))
    return expanded


def clean_text(text: str) -> str:
    """Normalize text, remove accidental here-string markers, and fix known joins."""
    text = unicodedata.normalize("NFKC", text).replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # WikiText uses these placeholders to make punctuation tokenisation easy.
    # Convert them back before BPE so the model learns normal English text.
    text = text.replace("@-@", "-").replace("@,@", ",").replace("@.@", ".")
    # WikiText's <unk> marks missing source tokens, often names and whole
    # phrases. Replacing it with the English word "unknown" makes that word
    # artificially frequent, so discard contaminated lines instead.
    text = "\n".join(line for line in text.split("\n") if "<unk>" not in line.casefold())
    # The current file was pasted from PowerShell and included these delimiters.
    text = "\n".join(line for line in text.split("\n") if line.strip() not in {'@"', '"@'})
    for malformed, corrected in KNOWN_JOINED_WORDS.items():
        text = text.replace(malformed, corrected)
    text = "".join(character for character in text if character == "\n" or ord(character) >= 32)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_documents(text: str) -> List[str]:
    """Split on paragraphs, remove exact duplicates, and keep sentence spacing."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    documents: List[str] = []
    seen = set()
    for paragraph in paragraphs:
        key = re.sub(r"\s+", " ", paragraph).casefold()
        if key not in seen:
            seen.add(key)
            documents.append(paragraph)
    return documents


def load_documents(paths: Sequence[str | Path]) -> List[str]:
    """Load, clean, and de-duplicate documents from one or more text files."""
    documents: List[str] = []
    seen = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input text file not found: {path}")
        for document in split_documents(clean_text(path.read_text(encoding="utf-8"))):
            key = re.sub(r"\s+", " ", document).casefold()
            if key not in seen:
                seen.add(key)
                documents.append(document)
    if not documents:
        raise ValueError("No non-empty documents remained after preprocessing")
    return documents


def save_documents(documents: Iterable[str], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(documents) + "\n", encoding="utf-8")


def corpus_report(documents: Sequence[str]) -> dict:
    text = "\n\n".join(documents)
    return {"documents": len(documents), "characters": len(text),
            "words": len(re.findall(r"\b[\w'-]+\b", text)),
            "unique_words": len(set(re.findall(r"\b[\w'-]+\b", text.casefold())))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean a UTF-8 corpus for MiniGPT")
    parser.add_argument("--input", nargs="+", required=True, help="One or more .txt files")
    parser.add_argument("--output", default="data/processed/training_data.txt")
    parser.add_argument("--report", default="data/processed/corpus_report.json")
    args = parser.parse_args()
    documents = load_documents(expand_input_paths(args.input))
    save_documents(documents, args.output)
    report = corpus_report(documents)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report['documents']} unique documents / {report['words']} words to {args.output}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
