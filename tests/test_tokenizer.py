"""
Unit tests for the Tokenizer module.

Tests verify:
1. Vocabulary building from text
2. Encoding text to token IDs
3. Decoding token IDs back to text
4. Round-trip encode/decode consistency
5. Special tokens handling
6. Save/load functionality
"""

import pytest
import os
import tempfile
import torch

# Import from parent directory
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tokenizer import Tokenizer, build_tokenizer_from_file


class TestTokenizer:
    """Test suite for Tokenizer class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sample_texts = [
            "Hello world!",
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning is fascinating."
        ]
        self.tokenizer = Tokenizer()

    def test_build_vocab(self):
        """Test vocabulary building from texts."""
        self.tokenizer.build_vocab(self.sample_texts)

        # Check vocabulary is built
        assert self.tokenizer.vocab_size > 4  # More than just special tokens

        # Check special tokens exist
        assert '<PAD>' in self.tokenizer._vocab
        assert '<UNK>' in self.tokenizer._vocab
        assert '<BOS>' in self.tokenizer._vocab
        assert '<EOS>' in self.tokenizer._vocab

    def test_encode_decode_basic(self):
        """Test basic encoding and decoding."""
        self.tokenizer.build_vocab(self.sample_texts)

        test_text = "Hello world!"
        encoded = self.tokenizer.encode(test_text)
        decoded = self.tokenizer.decode(encoded)

        assert isinstance(encoded, list)
        assert len(encoded) > 0
        assert decoded == test_text

    def test_encode_with_special_tokens(self):
        """Test encoding with BOS and EOS tokens."""
        self.tokenizer.build_vocab(self.sample_texts)

        test_text = "Hello"
        encoded_with_bos = self.tokenizer.encode(test_text, add_bos=True)
        encoded_with_eos = self.tokenizer.encode(test_text, add_eos=True)
        encoded_both = self.tokenizer.encode(test_text, add_bos=True, add_eos=True)

        assert encoded_with_bos[0] == self.tokenizer.bos_id
        assert encoded_with_eos[-1] == self.tokenizer.eos_id
        assert encoded_both[0] == self.tokenizer.bos_id
        assert encoded_both[-1] == self.tokenizer.eos_id

    def test_unknown_character_handling(self):
        """Test handling of unknown characters."""
        self.tokenizer.build_vocab(self.sample_texts)

        # Text with character not in vocabulary
        test_text = "Hello @#$%^&*() World!"
        encoded = self.tokenizer.encode(test_text)

        # Should not raise an error
        assert len(encoded) > 0

        # Check that unknown characters are mapped to UNK
        for token_id in encoded:
            assert token_id < self.tokenizer.vocab_size

    def test_round_trip_consistency(self):
        """Test that encode -> decode is identity."""
        self.tokenizer.build_vocab(self.sample_texts)

        for text in self.sample_texts:
            encoded = self.tokenizer.encode(text)
            decoded = self.tokenizer.decode(encoded)
            assert decoded == text, f"Round trip failed for: {text}"

    def test_decode_omits_invalid_sampled_byte_fragments(self):
        """Generation must not display the replacement character for invalid bytes."""
        self.tokenizer.build_vocab(self.sample_texts)

        assert self.tokenizer.decode([self.tokenizer._BYTE_OFFSET + 0x80]) == ""

    def test_decode_clean_omits_sampled_replacement_character(self):
        self.tokenizer.build_vocab(self.sample_texts)
        replacement = [self.tokenizer._BYTE_OFFSET + value for value in b"\xef\xbf\xbd"]

        assert self.tokenizer.decode_clean(replacement) == ""

    def test_decode_clean_uses_terminal_safe_dashes(self):
        self.tokenizer.build_vocab(self.sample_texts)
        en_dash = [self.tokenizer._BYTE_OFFSET + value for value in "–".encode("utf-8")]

        assert self.tokenizer.decode_clean(en_dash) == "-"

    def test_special_token_properties(self):
        """Test special token IDs are correct."""
        self.tokenizer.build_vocab(self.sample_texts)

        assert self.tokenizer.pad_id == self.tokenizer._pad_id
        assert self.tokenizer.unk_id == self.tokenizer._unk_id
        assert self.tokenizer.bos_id == self.tokenizer._bos_id
        assert self.tokenizer.eos_id == self.tokenizer._eos_id

    def test_save_load_tokenizer(self):
        """Test saving and loading tokenizer."""
        self.tokenizer.build_vocab(self.sample_texts)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name

        try:
            # Save
            self.tokenizer.save(temp_path)
            assert os.path.exists(temp_path)

            # Load
            loaded_tokenizer = Tokenizer.load(temp_path)

            # Verify same vocabulary
            assert loaded_tokenizer.vocab_size == self.tokenizer.vocab_size

            # Verify encoding produces same results
            test_text = "Hello world!"
            encoded1 = self.tokenizer.encode(test_text)
            encoded2 = loaded_tokenizer.encode(test_text)
            assert encoded1 == encoded2

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_vocab_size_property(self):
        """Test vocabulary size property."""
        self.tokenizer.build_vocab(self.sample_texts)

        assert self.tokenizer.vocab_size == len(self.tokenizer._vocab)
        assert hasattr(self.tokenizer, '__len__')
        assert len(self.tokenizer) == self.tokenizer.vocab_size

    def test_contains_and_getitem(self):
        """Test __contains__ and __getitem__ methods."""
        self.tokenizer.build_vocab(self.sample_texts)

        # Test characters that should be in vocab
        sample_char = 'H'  # From "Hello"
        assert sample_char in self.tokenizer
        char_id = self.tokenizer[sample_char]
        assert isinstance(char_id, int)

        # Test unknown character
        unknown_char = '@'
        if unknown_char not in self.tokenizer:
            # Should return UNK token
            assert self.tokenizer[unknown_char] == self.tokenizer.unk_id

    def test_repr(self):
        """Test string representation."""
        self.tokenizer.build_vocab(self.sample_texts)

        repr_str = repr(self.tokenizer)
        assert 'Tokenizer' in repr_str
        assert str(self.tokenizer.vocab_size) in repr_str

    def test_empty_text(self):
        """Test handling of empty text."""
        self.tokenizer.build_vocab([""])

        # Should still have special tokens
        assert self.tokenizer.vocab_size >= 4

        # Encoding empty text should work
        encoded = self.tokenizer.encode("")
        assert encoded == []

    def test_single_character_vocab(self):
        """Byte BPE always contains 256 reversible UTF-8 byte tokens."""
        text = "aaaaaa"
        self.tokenizer.build_vocab([text])

        assert self.tokenizer.vocab_size >= 260  # 4 special + 256 bytes
        assert 'a' in self.tokenizer


class TestTokenizationIntegration:
    """Integration tests for tokenization."""

    def test_build_from_file(self):
        """Test building tokenizer from a file."""
        sample_text = "Hello world! This is a test."

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_path = f.name

        try:
            tokenizer = build_tokenizer_from_file(temp_path)
            assert tokenizer.vocab_size > 4

            encoded = tokenizer.encode(sample_text)
            decoded = tokenizer.decode(encoded)
            assert decoded == sample_text

        finally:
            os.unlink(temp_path)

    def test_mixed_content(self):
        """Test tokenization with mixed content types."""
        mixed_texts = [
            "Hello World!",
            "123 Numbers 456",
            "Special: @#$%^&*()",
            "Unicode: café, naïve, 日本語",
        ]

        tokenizer = Tokenizer()
        tokenizer.build_vocab(mixed_texts)

        for text in mixed_texts:
            encoded = tokenizer.encode(text)
            decoded = tokenizer.decode(encoded)
            assert decoded == text, f"Failed for: {text}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
