"""The diagnosis distinguishes pruning from a surviving result below rank ten."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose import summarize_query
from tiger_search import CatalogTrie


class FixedTiger:
    def __init__(self, width):
        self.semantic_ids = {item: (item,) for item in range(12)}
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        self.trie = CatalogTrie(self.semantic_ids.values())
        self.width = width
        self.calls = []

    def search(self, history, k, *, return_trace):
        self.calls.append((history, k, return_trace))
        return self.trie.search(lambda prefixes: torch.zeros(len(prefixes), 12),
                                self.width, k, return_trace=return_trace)


class FixedBert:
    def __init__(self):
        self.calls = []

    def recommend(self, history, k):
        self.calls.append((history, k))
        return list(reversed(range(12)))[:k]


def test_target_surviving_below_top10_is_not_reported_as_pruned():
    tiger, bert = FixedTiger(12), FixedBert()
    history = list(range(25))
    result = summarize_query(tiger, bert, history, target=11)
    assert result['history_last10_item_ids'] == list(range(15, 25))
    assert result['history_length'] == 25
    assert 'history' not in result
    assert result['tiger']['rank_in_top10'] is None
    assert result['tiger']['final_rank_in_beam'] == 12
    assert result['tiger']['last_surviving_step'] == 1
    assert result['tiger']['first_pruned_step'] is None
    assert result['tiger']['outcome'] == 'survived_but_below_top10'
    assert result['tiger']['trace'][0]['candidate_count'] == 12
    assert result['tiger']['trace'][0]['retained_prefix_count'] == 12
    assert result['bert4rec']['rank_in_top10'] == 1
    assert len(tiger.calls) == len(bert.calls) == 1


def test_target_pruned_at_first_step_has_zero_surviving_steps():
    result = summarize_query(FixedTiger(10), FixedBert(), [], target=11)
    assert result['tiger']['rank_in_top10'] is None
    assert result['tiger']['final_rank_in_beam'] is None
    assert result['tiger']['last_surviving_step'] == 0
    assert result['tiger']['first_pruned_step'] == 1
    assert result['tiger']['outcome'] == 'pruned_before_complete_code'
    assert result['tiger']['trace'][0]['rank_in_beam'] is None
    assert result['tiger']['trace'][0]['score'] is None
    assert result['tiger']['trace'][0]['candidate_count'] == 12
    assert result['tiger']['trace'][0]['retained_prefix_count'] == 10


def test_rank_is_one_based_and_measured_in_the_same_top10():
    result = summarize_query(FixedTiger(12), FixedBert(), [1], target=5)
    assert result['tiger']['rank_in_top10'] == 6
    assert result['tiger']['final_rank_in_beam'] == 6
    assert result['tiger']['outcome'] == 'returned_in_top10'
    assert result['bert4rec']['rank_in_top10'] == 7
