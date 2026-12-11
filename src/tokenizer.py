"""A small, dependency-free byte-pair encoding (BPE) tokenizer.

Unlike the old character tokenizer, BPE represents frequent byte sequences as
single tokens. It has a lossless UTF-8 byte fallback, so no pretrained
vocabulary or external tokenizer package is needed.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import os
import pickle
import re
from typing import Dict, Iterable, List, Sequence, Tuple


class Tokenizer:
    """Train and use a byte-level BPE tokenizer.

    IDs 0--3 are padding, unknown, beginning-of-document, and
    end-of-document. IDs 4--259 represent raw bytes; later IDs are learned BPE
    merges. ``load`` also reads the old character-tokenizer pickle format so
    existing checkpoint/tokenizer pairs remain usable.
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    FORMAT_VERSION = 2
    _BYTE_OFFSET = 4

    def __init__(self, pad_token: str = PAD_TOKEN, unk_token: str = UNK_TOKEN,
                 bos_token: str = BOS_TOKEN, eos_token: str = EOS_TOKEN,
                 vocab_size: int = 512) -> None:
        if vocab_size < self._BYTE_OFFSET + 256:
            raise ValueError("BPE vocab_size must be at least 260 (4 special + 256 bytes)")
        self.pad_token, self.unk_token = pad_token, unk_token
        self.bos_token, self.eos_token = bos_token, eos_token
        self.target_vocab_size = vocab_size
        self._pad_id, self._unk_id, self._bos_id, self._eos_id = range(4)
        self.mode = "bpe"
        self.merges: List[Tuple[int, int]] = []
        self._token_bytes: List[bytes] = []
        self._merge_to_id: Dict[Tuple[int, int], int] = {}
        self._legacy_vocab: Dict[str, int] | None = None
        self._legacy_inverse: Dict[int, str] | None = None
        self._encode_cache: Dict[bytes, Tuple[int, ...]] = {}
        self._reset_bpe_vocab()

    def _reset_bpe_vocab(self) -> None:
        self._token_bytes = [bytes([value]) for value in range(256)]
        self.merges = []
        self._merge_to_id = {}
        self._encode_cache = {}
        self._refresh_vocab_view()

    def _refresh_vocab_view(self) -> None:
        """Compatibility/introspection view; encoding uses byte tables instead."""
        self._vocab = {self.pad_token: 0, self.unk_token: 1, self.bos_token: 2, self.eos_token: 3}
        self._vocab.update({f"<byte:{value:02x}>": self._BYTE_OFFSET + value for value in range(256)})
        self._vocab.update({f"<merge:{index}>": self._BYTE_OFFSET + 256 + index
                            for index in range(len(self.merges))})

    def build_vocab(self, texts: Sequence[str], vocab_size: int | None = None,
                    max_training_bytes: int | None = 50_000) -> None:
        """Learn BPE merges from training texts only.

        ``max_training_bytes`` bounds the deliberately simple educational BPE
        trainer on multi-megabyte corpora. The sampled documents still must be
        training documents; it never reads validation text.
        """
        if self.mode != "bpe":
            raise RuntimeError("A legacy tokenizer cannot be retrained; create Tokenizer() instead.")
        target = vocab_size if vocab_size is not None else self.target_vocab_size
        if target < self._BYTE_OFFSET + 256:
            raise ValueError("vocab_size must be at least 260")
        self.target_vocab_size = target
        self._reset_bpe_vocab()
        # Documents are independent while counting pairs: no artificial edge.
        sequences: List[List[int]] = []
        remaining = max_training_bytes
        for text in texts:
            if not text or remaining == 0:
                break
            encoded = text.encode("utf-8")
            if remaining is not None:
                encoded = encoded[:remaining]
                remaining -= len(encoded)
            # GPT-style BPE normally does not merge arbitrary adjacent words.
            # Preserving word-ish chunks is also much faster to train and encode.
            for chunk in re.findall(rb"\s*\S+|\s+", encoded):
                if chunk:
                    sequences.append(list(chunk))
        for _ in range(target - self._BYTE_OFFSET - 256):
            counts: Counter[Tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < 2:
                break
            new_id = 256 + len(self.merges)
            self.merges.append(pair)
            self._merge_to_id[pair] = new_id
            updated: List[List[int]] = []
            for sequence in sequences:
                result: List[int] = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                        result.append(new_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                updated.append(result)
            sequences = updated
        self._token_bytes = [bytes([value]) for value in range(256)]
        for left, right in self.merges:
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._refresh_vocab_view()
        print(f"BPE vocabulary built with {self.vocab_size} tokens ({len(self.merges)} learned merges)")

    def _encode_bpe_bytes(self, data: bytes) -> List[int]:
        """Encode word-ish chunks independently and cache repeated chunks."""
        output: List[int] = []
        for chunk in re.findall(rb"\s*\S+|\s+", data):
            cached = self._encode_cache.get(chunk)
            if cached is None:
                cached = tuple(self._encode_bpe_chunk(chunk))
                self._encode_cache[chunk] = cached
            output.extend(cached)
        return output

    def _encode_bpe_chunk(self, data: bytes) -> List[int]:
        ids = list(data)
        # Greedily apply the earliest learned merge available in the sequence.
        while len(ids) > 1:
            candidates = [(self._merge_to_id[(left, right)], index)
                          for index, (left, right) in enumerate(zip(ids, ids[1:]))
                          if (left, right) in self._merge_to_id]
            if not candidates:
                break
            merge_id, _ = min(candidates)
            pair = self.merges[merge_id - 256]
            result: List[int] = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    result.append(merge_id)
                    index += 2
                else:
                    result.append(ids[index])
                    index += 1
            ids = result
        return [token_id + self._BYTE_OFFSET for token_id in ids]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self._bos_id] if add_bos else []
        if self.mode == "legacy_char":
            assert self._legacy_vocab is not None
            ids.extend(self._legacy_vocab.get(character, self._unk_id) for character in text)
        else:
            ids.extend(self._encode_bpe_bytes(text.encode("utf-8")))
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, tokens: Iterable[int]) -> str:
        token_list = [int(token) for token in tokens]
        if self.mode == "legacy_char":
            assert self._legacy_inverse is not None
            return "".join(self._legacy_inverse.get(token, self.unk_token) for token in token_list)
        output: List[str] = []
        buffer = bytearray()
        special = {self._pad_id: self.pad_token, self._unk_id: self.unk_token,
                   self._bos_id: self.bos_token, self._eos_id: self.eos_token}
        for token in token_list:
            if token in special:
                if buffer:
                    # Training text is valid UTF-8, but independently sampled
                    # byte tokens can form an invalid fragment at generation
                    # time. Omit only that fragment instead of displaying �.
                    output.append(bytes(buffer).decode("utf-8", errors="ignore"))
                    buffer.clear()
                output.append(special[token])
            elif self._BYTE_OFFSET <= token < self.vocab_size:
                buffer.extend(self._token_bytes[token - self._BYTE_OFFSET])
            else:
                if buffer:
                    output.append(bytes(buffer).decode("utf-8", errors="replace"))
                    buffer.clear()
                output.append(self.unk_token)
        if buffer:
            output.append(bytes(buffer).decode("utf-8", errors="ignore"))
        return "".join(output)

    def decode_clean(self, tokens: Iterable[int]) -> str:
        ignored = {self._pad_id, self._unk_id, self._bos_id, self._eos_id}
        # A model can sample the UTF-8 bytes that spell the replacement
        # character even though it never appeared in the corpus. It is not
        # meaningful generated text, so suppress it from user-facing output.
        text = self.decode(token for token in tokens if int(token) not in ignored).replace("\ufffd", "")
        # Use terminal-safe dashes in generated text. Some Windows consoles
        # render en/em dashes as the replacement glyph despite valid UTF-8.
        return text.translate(str.maketrans({"–": "-", "—": "-", "−": "-"}))

    @property
    def vocab_size(self) -> int:
        if self.mode == "legacy_char":
            assert self._legacy_vocab is not None
            return len(self._legacy_vocab)
        return self._BYTE_OFFSET + len(self._token_bytes)

    @property
    def pad_id(self) -> int: return self._pad_id
    @property
    def unk_id(self) -> int: return self._unk_id
    @property
    def bos_id(self) -> int: return self._bos_id
    @property
    def eos_id(self) -> int: return self._eos_id

    @property
    def fingerprint(self) -> str:
        payload = repr((self.mode, self.merges, self.vocab_size)).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def metadata(self) -> Dict[str, object]:
        return {"format_version": self.FORMAT_VERSION, "mode": self.mode,
                "vocab_size": self.vocab_size, "fingerprint": self.fingerprint}

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if self.mode == "legacy_char":
            raise RuntimeError("Refusing to rewrite a legacy tokenizer; retrain BPE from source text instead.")
        with open(path, "wb") as handle:
            pickle.dump({"format_version": self.FORMAT_VERSION, "mode": "bpe",
                         "target_vocab_size": self.target_vocab_size, "merges": self.merges,
                         "special_tokens": {"pad": self.pad_token, "unk": self.unk_token,
                                            "bos": self.bos_token, "eos": self.eos_token}}, handle)
        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        special = data.get("special_tokens", {})
        if data.get("format_version") == cls.FORMAT_VERSION and data.get("mode") == "bpe":
            tokenizer = cls(special.get("pad", cls.PAD_TOKEN), special.get("unk", cls.UNK_TOKEN),
                            special.get("bos", cls.BOS_TOKEN), special.get("eos", cls.EOS_TOKEN),
                            data.get("target_vocab_size", 512))
            tokenizer.merges = [tuple(pair) for pair in data["merges"]]
            tokenizer._merge_to_id = {pair: 256 + i for i, pair in enumerate(tokenizer.merges)}
            tokenizer._encode_cache = {}
            tokenizer._token_bytes = [bytes([value]) for value in range(256)]
            for left, right in tokenizer.merges:
                tokenizer._token_bytes.append(tokenizer._token_bytes[left] + tokenizer._token_bytes[right])
            tokenizer._refresh_vocab_view()
            return tokenizer
        # Original project format: keep old model/tokenizer pairs loadable.
        if "vocab" in data:
            tokenizer = cls.__new__(cls)
            tokenizer.pad_token = special.get("pad", cls.PAD_TOKEN)
            tokenizer.unk_token = special.get("unk", cls.UNK_TOKEN)
            tokenizer.bos_token = special.get("bos", cls.BOS_TOKEN)
            tokenizer.eos_token = special.get("eos", cls.EOS_TOKEN)
            tokenizer._legacy_vocab = data["vocab"]
            tokenizer._vocab = tokenizer._legacy_vocab
            tokenizer._legacy_inverse = {value: key for key, value in data["vocab"].items()}
            tokenizer._pad_id = tokenizer._legacy_vocab.get(tokenizer.pad_token, 0)
            tokenizer._unk_id = tokenizer._legacy_vocab.get(tokenizer.unk_token, 1)
            tokenizer._bos_id = tokenizer._legacy_vocab.get(tokenizer.bos_token, 2)
            tokenizer._eos_id = tokenizer._legacy_vocab.get(tokenizer.eos_token, 3)
            tokenizer.target_vocab_size = len(tokenizer._legacy_vocab)
            tokenizer.mode, tokenizer.merges = "legacy_char", []
            tokenizer._merge_to_id, tokenizer._token_bytes = {}, []
            tokenizer._encode_cache = {}
            print("Loaded legacy character tokenizer (for legacy checkpoints only).")
            return tokenizer
        raise ValueError(f"Unrecognised tokenizer format: {path}")

    def __len__(self) -> int: return self.vocab_size

    def __contains__(self, value: str) -> bool:
        if self.mode == "legacy_char":
            return value in (self._legacy_vocab or {})
        return isinstance(value, str)

    def __getitem__(self, value: str) -> int:
        if self.mode == "legacy_char":
            return (self._legacy_vocab or {}).get(value, self._unk_id)
        encoded = self.encode(value)
        return encoded[0] if len(encoded) == 1 else self._unk_id

    def __repr__(self) -> str:
        return f"Tokenizer(mode={self.mode!r}, vocab_size={self.vocab_size}, merges={len(self.merges)})"


def build_tokenizer_from_file(file_path: str, vocab_size: int = 512) -> Tokenizer:
    with open(file_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    tokenizer = Tokenizer(vocab_size=vocab_size)
    tokenizer.build_vocab([text])
    return tokenizer
