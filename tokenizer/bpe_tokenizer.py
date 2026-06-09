"""Byte-level BPE tokenizer: encode, decode and HuggingFace Hub integration."""

import json
import os
from functools import lru_cache
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import SoftTemporaryDirectory

from .utils import WHITESPACE_SPLITTER, bytes_to_unicode


class ByteLevelBPETokenizer:
    """Byte-level BPE tokenizer with encode / decode and Hub push / pull."""

    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        eos_token: str = "[EOS]",
    ):
        """Initialise the tokenizer.

        Args:
            vocab: Mapping from token string to integer id.
            merges: List of merge operations in priority order (earlier =
                higher priority).
            eos_token: String representation of the end-of-sequence token.
        """
        if eos_token not in vocab:
            raise ValueError("There is no EOS token in vocab")
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.token2id = vocab
        self.id2token = {v: k for k, v in self.token2id.items()}
        self.eos_token = eos_token
        self.eos_token_id = self.token2id[eos_token]

        # The closer the pair is to the beginning, the higher the rank
        self.merges = merges
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}

    @lru_cache
    def bpe(self, word: tuple[str, ...]) -> tuple[str, ...]:
        """Apply BPE merges to a word represented as a tuple of base tokens.

        Args:
            word: Tuple of base (byte-level) string tokens.

        Returns:
            Tuple of BPE-merged tokens.
        """
        for top_pair in self.merges:
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and (word[i], word[i + 1]) == top_pair
                ):
                    new_word.append(top_pair[0] + top_pair[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return word

    def encode(self, text: str, add_eos_token: bool = True) -> list[int]:
        """Convert a string to a list of token ids.

        Args:
            text: Input string (may contain multiple words / sentences).
            add_eos_token: Whether to append the EOS token id at the end.

        Returns:
            List of integer token ids.
        """
        words = WHITESPACE_SPLITTER.findall(text)
        idx: list[int] = []
        for word in words:
            tokenized_word = tuple(
                self.id2token[byte] for byte in word.encode("utf-8")
            )
            bbpe_word = self.bpe(tokenized_word)
            idx += [self.token2id[token] for token in bbpe_word]
        if add_eos_token:
            idx.append(self.eos_token_id)
        return idx

    def decode(self, ids: list[int]) -> str:
        """Convert a list of token ids back to a string.

        Args:
            ids: List of token ids (may include a trailing EOS id).

        Returns:
            Decoded text.
        """
        idx = list(ids)
        if idx and idx[-1] == self.eos_token_id:
            idx = idx[:-1]
        tokenized_text = "".join(self.id2token[token] for token in idx)
        text = (
            bytearray(self.byte_decoder[byte] for byte in tokenized_text)
            .decode("utf-8", errors="replace")
        )
        return text

    # ----- HuggingFace Hub integration -----------------------------------

    def push_to_hub(self, repo_id, *, private=None, token=None):
        """Upload the tokenizer files to a HuggingFace Hub repo.

        Args:
            repo_id: HF repository identifier.
            private: Whether the repo should be private.
            token: HF authentication token.

        Returns:
            The URL of the uploaded commit.
        """
        api = HfApi()
        repo_id = api.create_repo(
            repo_id=repo_id, token=token, private=private, exist_ok=True
        ).repo_id

        with SoftTemporaryDirectory() as tmp:
            save_directory = Path(tmp) / repo_id
            save_directory.mkdir(parents=True)
            with open(save_directory / "vocabulary.json", "w") as f_out:
                print(json.dumps(self.token2id, indent=2), file=f_out)
            with open(save_directory / "merges.json", "w") as f_out:
                print(json.dumps({"merges": self.merges}), file=f_out)

            return api.upload_folder(
                repo_id=repo_id, folder_path=save_directory, token=token
            )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, token=None, **model_kwargs):
        """Load a tokenizer from a local path or HuggingFace Hub repo.

        Args:
            pretrained_model_name_or_path: Local directory path or HF repo id.
            token: HF authentication token (needed for private repos).
            **model_kwargs: Additional keyword arguments passed to the
                constructor.

        Returns:
            A ``ByteLevelBPETokenizer`` instance.
        """
        if not os.path.isdir(pretrained_model_name_or_path):
            storage_folder = snapshot_download(
                repo_id=pretrained_model_name_or_path, token=token
            )
        else:
            storage_folder = pretrained_model_name_or_path
        storage_folder = Path(storage_folder)
        with open(storage_folder / "vocabulary.json") as f_in:
            vocab = json.load(f_in)
        with open(storage_folder / "merges.json") as f_in:
            merges = [tuple(it) for it in json.load(f_in)["merges"]]
        return cls(vocab, merges, **model_kwargs)
