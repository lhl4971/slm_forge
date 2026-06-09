"""BPE tokenizer training logic: merge statistics and the main train loop."""

from collections import Counter

from tqdm.auto import tqdm, trange

from .utils import WHITESPACE_SPLITTER, bytes_to_unicode


def merge(
    merge_pair: tuple[str, str],
    pair_frequences: Counter[tuple[str, str]],
    words_by_tokens: Counter[tuple[str, ...]],
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, ...]]]:
    """Merge a given pair of tokens and update corresponding stats.

    Args:
        merge_pair: The pair of tokens to be merged.
        pair_frequences: A counter tracking the frequency of token pairs
            in the dataset.
        words_by_tokens: A counter mapping tokenized words to their
            frequencies.

    Returns:
        Updated pair frequences and word tokenization w.r.t. to new token.
    """
    new_token = merge_pair[0] + merge_pair[1]
    new_pair_frequences: Counter[tuple[str, str]] = Counter()
    new_words_by_tokens: Counter[tuple[str, ...]] = Counter()
    for tokenized_word, frequence in words_by_tokens.items():
        new_tokenized_word: list[str] = []
        i = 0
        while i < len(tokenized_word):
            if (
                i < len(tokenized_word) - 1
                and (tokenized_word[i], tokenized_word[i + 1]) == merge_pair
            ):
                new_tokenized_word.append(new_token)
                i += 2
            else:
                new_tokenized_word.append(tokenized_word[i])
                i += 1
        new_words_by_tokens[tuple(new_tokenized_word)] = frequence

        for j in range(len(new_tokenized_word) - 1):
            pair = (tokenized_word[j], tokenized_word[j + 1])
            new_pair_frequences[pair] += frequence
    return new_pair_frequences, new_words_by_tokens


def train(
    data: list[str],
    vocab_size: int = 1024,
    special_tokens: list[str] | None = None,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Train a Byte-level BPE tokenizer on *data*.

    Args:
        data: List of training documents (strings).
        vocab_size: Size of the target vocabulary (>= 256).
        special_tokens: List of special tokens to add to the vocabulary
            (e.g. ``["[EOS]"]``).

    Returns:
        A tuple ``(vocab, merges)`` where *vocab* maps token strings to
        integer ids and *merges* is the ordered list of merge operations.
    """
    if vocab_size < 256:
        raise ValueError("Vocab size can't be less than 256")
    if special_tokens is None:
        special_tokens = []

    # 1. Initialize vocabulary (using inverse one during training)
    id2token: dict[int, str] = bytes_to_unicode()
    merges: list[tuple[str, str]] = []

    # 2. Load data
    words_by_tokens: Counter[tuple[str, ...]] = Counter()
    for sample in tqdm(data, desc="Loading data"):
        # 2.1 Split into words
        words = WHITESPACE_SPLITTER.findall(sample.strip())
        for word in words:
            # 2.2 Tokenize with base vocabulary
            tokenized_word = tuple(id2token[byte] for byte in word.encode("utf-8"))
            words_by_tokens[tokenized_word] += 1

    # 3. Calculate statistic of token's pairs
    pair_frequences: Counter[tuple[str, str]] = Counter()
    for tokenized_word, frequence in words_by_tokens.items():
        for idx in range(len(tokenized_word) - 1):
            pair = (tokenized_word[idx], tokenized_word[idx + 1])
            pair_frequences[pair] += frequence

    # 4. Build vocabulary
    pbar = trange(
        vocab_size,
        desc="Building vocabulary",
        initial=len(id2token) + len(special_tokens),
    )
    while len(id2token) < vocab_size - len(special_tokens):
        if len(pair_frequences) == 0:
            print("Not enough data to fulfil vocabulary")
            break

        # 4.1 Find the most frequent pair and create new token
        top_pair = pair_frequences.most_common(1)[0][0]
        new_token = top_pair[0] + top_pair[1]
        del pair_frequences[top_pair]

        # 4.2 Add to vocabulary
        if new_token in id2token.values():
            continue
        id2token[len(id2token)] = new_token
        merges.append(top_pair)

        # 4.3 Update stats and merge the top pair in all tokens
        pair_frequences, words_by_tokens = merge(
            top_pair, pair_frequences, words_by_tokens
        )

        pbar.update()
    pbar.close()

    # 5. Add special tokens
    for special_token in special_tokens:
        id2token[len(id2token)] = special_token

    return {v: k for k, v in id2token.items()}, merges
