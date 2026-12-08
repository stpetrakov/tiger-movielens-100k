"""Catalog-constrained beam search for autoregressive semantic IDs.

Constraints remove impossible branches *after* normalizing the complete
position vocabulary.  Keeping the lost probability mass is essential: a
prefix whose model predicts an invalid continuation must not be rewarded.
"""
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

Code = tuple[int, ...]
StepBatch = Callable[[list[Code]], Tensor]


@dataclass(frozen=True)
class BeamEntry:
    """One retained prefix and its cumulative log probability."""

    prefix: Code
    score: float


@dataclass(frozen=True)
class SearchResult:
    """Final ranking plus the post-pruning beam at every token position.

    ``trace[0]`` is the beam after predicting the first token.  The initial
    empty prefix is not included.  ``scores`` corresponds to ``codes``;
    trace contains the whole retained beam, even when ``k < beam_size``.
    """

    codes: list[Code]
    scores: list[float]
    trace: tuple[tuple[BeamEntry, ...], ...]


class CatalogTrie:
    """Immutable catalog prefix index, reusable across recommendation queries."""

    def __init__(self, valid_ids: Iterable[Code]):
        # Sorting also makes catalog insertion order irrelevant to tied scores.
        self.codes = tuple(sorted(set(valid_ids)))
        self.code_length = len(self.codes[0]) if self.codes else 0
        children: dict[Code, set[int]] = {}
        for code in self.codes:
            if not code or len(code) != self.code_length:
                raise ValueError('catalog codes must be nonempty and have equal length')
            if any(not isinstance(token, int) or token < 0 for token in code):
                raise ValueError('catalog tokens must be nonnegative integers')
            for position, token in enumerate(code):
                children.setdefault(code[:position], set()).add(token)
        self.children = {prefix: tuple(sorted(tokens))
                         for prefix, tokens in children.items()}

    def __len__(self) -> int:
        return len(self.codes)

    @torch.inference_mode()
    def search(self, step_batch: StepBatch, beam_size: int, k: int, *,
               return_trace: bool = False) -> list[Code] | SearchResult:
        """Search with one batched decoder call per semantic-code position.

        ``step_batch(prefixes)`` returns ``[len(prefixes), vocabulary_size]``
        logits.  All prefixes in a batch have the same length; vocabulary
        sizes may differ between positions.  Ties use lexical code order.

        A narrow beam is approximate and can return fewer than ``k`` codes.
        The caller may retry with a wider beam, up to the catalog size.
        """
        if beam_size < 0 or k < 0:
            raise ValueError('beam_size and k must be nonnegative')
        if not self.codes or not beam_size or not k:
            return SearchResult([], [], ()) if return_trace else []

        width = min(beam_size, len(self.codes))
        beam = [BeamEntry((), 0.0)]
        trace: list[tuple[BeamEntry, ...]] = []
        for _position in range(self.code_length):
            logits = step_batch([entry.prefix for entry in beam])
            if logits.ndim != 2 or logits.shape[0] != len(beam):
                raise ValueError('step_batch must return logits shaped [batch, vocabulary]')
            if logits.shape[1] == 0:
                raise ValueError('position vocabulary cannot be empty')
            # Do NOT mask logits before softmax, nor renormalize legal tokens.
            log_probs = torch.log_softmax(logits, dim=-1)
            if torch.isnan(log_probs).any():
                raise ValueError('logits must define a valid probability distribution')
            rows = log_probs.tolist()
            candidates = []
            for entry, row in zip(beam, rows, strict=True):
                tokens = self.children[entry.prefix]
                if tokens[-1] >= len(row):
                    raise ValueError('catalog token is outside the position vocabulary')
                candidates.extend(BeamEntry(entry.prefix + (token,), entry.score + row[token])
                                  for token in tokens)
            # Python's explicit secondary key provides deterministic tie breaks;
            # torch.topk does not promise a stable order for equal values.
            candidates.sort(key=lambda entry: (-entry.score, entry.prefix))
            beam = candidates[:width]
            if return_trace:
                trace.append(tuple(beam))

        chosen = beam[:k]
        codes = [entry.prefix for entry in chosen]
        if return_trace:
            return SearchResult(codes, [entry.score for entry in chosen], tuple(trace))
        return codes


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    """Public assignment API; use ``CatalogTrie`` to cache the index for serving."""
    def step_batch(prefixes: list[Code]) -> Tensor:
        return torch.stack([step(prefix) for prefix in prefixes])

    result = CatalogTrie(valid_ids).search(step_batch, beam_size, k)
    assert isinstance(result, list)
    return result
