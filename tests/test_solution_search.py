"""Contract checks with independently enumerated autoregressive probabilities."""
import itertools
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tiger_search import CatalogTrie, SearchResult, beam_search


def test_invalid_probability_mass_is_not_renormalized():
    # Prefix 0 strongly predicts forbidden token 1; prefix 1 should win despite
    # exactly one allowed continuation in both branches.
    logits = {(): [0., 0.], (0,): [0., 8.], (1,): [0., 0.]}
    actual = beam_search(lambda p: torch.tensor(logits[p]), [(0, 0), (1, 0)], 2, 2)
    assert actual == [(1, 0), (0, 0)]


def test_ties_use_lexicographic_order_at_every_position():
    ids = [(2, 2), (0, 2), (1, 1), (0, 0), (2, 0), (1, 0)]
    assert beam_search(lambda _: torch.zeros(3), ids, 2, 10) == [(0, 0), (0, 2)]
    assert beam_search(lambda _: torch.zeros(3), list(reversed(ids)), 2, 10) == [
        (0, 0), (0, 2)]


def test_wide_beam_matches_exhaustive_joint_probability():
    ids = [code for code in itertools.product(range(3), range(4), range(2))
           if (sum(code) % 3) != 0]
    generator = torch.Generator().manual_seed(7)
    sizes = [5, 6, 4]  # Each position also has out-of-catalog tokens.
    logits = {prefix: torch.randn(sizes[len(prefix)], generator=generator, dtype=torch.float64)
              for code in ids for depth in range(3) for prefix in [code[:depth]]}

    # Independent scalar softmax/product oracle, not the search implementation.
    def joint_probability(code):
        result = 1.0
        for depth, token in enumerate(code):
            values = logits[code[:depth]].tolist()
            weights = [math.exp(value - max(values)) for value in values]
            result *= weights[token] / math.fsum(weights)
        return result

    expected = sorted(ids, key=lambda code: (-joint_probability(code), code))
    actual = beam_search(logits.__getitem__, ids, len(ids), len(ids))
    assert actual == expected


def test_narrow_beam_is_pruned_at_intermediate_step():
    # The globally best complete code starts with 1. Width 1 irreversibly
    # removes it at the first token, and width 2 retains it.
    logits = {(): [2., 1.], (0,): [-8., 8.], (1,): [0., 0.]}
    step = lambda p: torch.tensor(logits[p])
    assert beam_search(step, [(0, 0), (1, 0)], 1, 10) == [(0, 0)]
    assert beam_search(step, [(0, 0), (1, 0)], 2, 10) == [(1, 0), (0, 0)]


def test_batched_search_calls_model_once_per_depth_and_traces_survival():
    calls = []
    ids = [(0, 0, 0), (0, 1, 0), (1, 0, 0)]
    trie = CatalogTrie(ids)

    def step(prefixes):
        calls.append(prefixes)
        return torch.zeros(len(prefixes), 2)

    result = trie.search(step, beam_size=2, k=1, return_trace=True)
    assert isinstance(result, SearchResult)
    assert result.codes == [(0, 0, 0)]
    assert result.scores == pytest.approx([-3 * math.log(2)])
    assert calls == [[()], [(0,), (1,)], [(0, 0), (0, 1)]]
    assert [[entry.prefix for entry in beam] for beam in result.trace] == [
        [(0,), (1,)], [(0, 0), (0, 1)], [(0, 0, 0), (0, 1, 0)]]
    # Target (1,0,0) survived precisely the first token.
    target = (1, 0, 0)
    survived = [any(entry.prefix == target[:depth] for entry in beam)
                for depth, beam in enumerate(result.trace, start=1)]
    assert survived == [True, False, False]


@pytest.mark.parametrize('ids,width,k', [([], 3, 5), ([(0,)], 0, 5), ([(0,)], 3, 0)])
def test_empty_result_does_not_invoke_model(ids, width, k):
    def step(_):
        raise AssertionError('No model call should be needed')

    assert beam_search(step, ids, width, k) == []
    assert CatalogTrie(ids).search(step, width, k, return_trace=True) == SearchResult([], [], ())


def test_one_token_catalog_returns_only_existing_codes():
    ids = [(7,), (2,), (5,)]
    assert beam_search(lambda _: torch.zeros(10), ids, 10, 10) == [(2,), (5,), (7,)]


def test_different_vocabulary_size_at_each_position_and_negative_infinity():
    logits = {(): [0., -math.inf], (0,): [0., -1., -2., -3.]}
    assert beam_search(lambda p: torch.tensor(logits[p]), [(0, 3), (0, 0)], 2, 2) == [
        (0, 0), (0, 3)]


@pytest.mark.parametrize('ids', [[()], [(0,), (1, 2)], [(-1,)]])
def test_invalid_catalog_is_rejected(ids):
    with pytest.raises(ValueError):
        CatalogTrie(ids)


def test_missing_vocabulary_entry_is_rejected():
    with pytest.raises(ValueError, match='outside'):
        beam_search(lambda _: torch.zeros(2), [(2,)], 1, 1)
