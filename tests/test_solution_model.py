"""Independent checks of learning, causality and the public TIGER contract."""
import builtins
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submission import TIGER
from tiger_model import SemanticTransformer
from tiger_tokenizer import (
    RQVAE, make_semantic_ids, residual_quantize, tokenizer_diagnostics,
    train_tokenizer,
)


TINY_CONFIG = dict(
    hidden=16, heads=2, layers=1, decoder_layers=1, max_history=8,
    train_stride=4, batch_size=2, latent_dim=4, levels=2, entries=4,
    tokenizer_epochs=2, beam_size=2, threads=1,
)
CATALOG = {991: [1., 0., 0.], 3: [0., 1., 0.],
           200: [0., 0., 1.], 17: [1., 0., 0.]}
HISTORIES = [[17, 3, 200, 3], [200, 991, 17], [991], []]


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_residual_quantization_uses_residual_and_lowest_index_on_tie():
    features = torch.tensor([[1.], [3.], [-1.]])
    books = torch.tensor([[[0.], [2.]], [[0.], [1.]]])
    codes, quantized = residual_quantize(features, books)
    assert codes.dtype == torch.long
    assert codes.tolist() == [[0, 1], [1, 1], [0, 0]]
    assert quantized.tolist() == [[1.], [3.], [0.]]


def test_residual_quantization_matches_scalar_oracle():
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(13, 5, generator=generator, dtype=torch.float64)
    books = torch.randn(3, 7, 5, generator=generator, dtype=torch.float64)
    expected_codes, expected_values = [], []
    for row in features.tolist():
        residual = row[:]
        total, code = [0.] * len(row), []
        for book in books.tolist():
            winner = min(range(len(book)), key=lambda i: sum(
                (left - right) ** 2 for left, right in zip(residual, book[i])))
            code.append(winner)
            residual = [left - right for left, right in zip(residual, book[winner])]
            total = [left + right for left, right in zip(total, book[winner])]
        expected_codes.append(code)
        expected_values.append(total)
    codes, quantized = residual_quantize(features, books)
    assert codes.tolist() == expected_codes
    torch.testing.assert_close(quantized, torch.tensor(expected_values, dtype=torch.float64))


def test_collision_ordinals_use_numeric_ids_and_are_reversible():
    base = {100: (2, 1), 11: (2, 1), 2: (2, 1), 9: (0, 3)}
    result = make_semantic_ids(base)
    assert result == {2: (2, 1, 0), 11: (2, 1, 1), 100: (2, 1, 2), 9: (0, 3, 0)}
    assert result == make_semantic_ids(dict(reversed(list(base.items()))))
    inverse = {code: item for item, code in result.items()}
    assert len(inverse) == len(base)
    assert all(inverse[code] == item for item, code in result.items())
    assert make_semantic_ids({}) == {}


def test_diagnostics_count_colliding_items_before_ordinal():
    model = RQVAE(2, 2, 2, 2)
    model.encoder = nn.Identity()
    model.decoder = nn.Identity()
    with torch.no_grad():
        model.codebooks.copy_(torch.tensor([[[0., 0.], [2., 0.]],
                                            [[0., 0.], [0., 3.]]]))
    features = torch.tensor([[0., 0.], [0., 0.], [2., 0.], [2., 0.], [0., 3.]])
    diagnostics = tokenizer_diagnostics(model, features)
    assert diagnostics['used_entries'] == [2, 2]
    assert diagnostics['unique_base_codes'] == 3
    assert diagnostics['colliding_items'] == 4
    assert diagnostics['collision_fraction'] == 4 / 5
    assert diagnostics['largest_collision_group'] == 2
    assert diagnostics['reconstruction_mse'] == 0


def _gradient_size(module):
    return sum(float(parameter.grad.abs().sum())
               for parameter in module.parameters() if parameter.grad is not None)


def test_reconstruction_uses_straight_through_without_updating_codebooks():
    torch.manual_seed(7)
    model = RQVAE(3, 4, 2, 4)
    features = torch.tensor([[0., 1., 0.], [1., 0., 1.], [.2, .4, .7]])
    reconstruction, codes, quantization_loss = model(features)
    assert codes.shape == (3, 2) and codes.dtype == torch.long
    assert quantization_loss.ndim == 0
    (reconstruction - features).square().mean().backward()
    assert _gradient_size(model.encoder) > 0
    assert _gradient_size(model.decoder) > 0
    assert model.codebooks.grad is None


def test_quantization_loss_updates_codebooks_and_encoder_not_decoder():
    torch.manual_seed(7)
    model = RQVAE(3, 4, 2, 4)
    features = torch.tensor([[0., 1., 0.], [1., 0., 1.], [.2, .4, .7]])
    _, _, loss = model(features)
    loss.backward()
    assert model.codebooks.grad is not None
    assert float(model.codebooks.grad.abs().sum()) > 0
    assert _gradient_size(model.encoder) > 0
    assert all(parameter.grad is None for parameter in model.decoder.parameters())


def test_codebook_loss_detaches_encoder_when_commitment_is_disabled():
    torch.manual_seed(7)
    model = RQVAE(3, 4, 2, 4)
    model.commitment_weight = 0
    _, _, loss = model(torch.tensor([[0., 1., 0.], [1., 0., 1.]]))
    loss.backward()
    assert _gradient_size(model.encoder) == 0
    assert float(model.codebooks.grad.abs().sum()) > 0


def test_tokenizer_training_is_reproducible_and_preserves_caller_rng():
    features = torch.tensor([[0., 1., 0.], [1., 0., 1.], [.2, .4, .7]])
    torch.manual_seed(901)
    rng_before = torch.random.get_rng_state().clone()
    first, first_codes, first_diagnostics = train_tokenizer(
        features, seed=7, latent_dim=4, entries=4, epochs=3, warmup_epochs=3)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    second, second_codes, second_diagnostics = train_tokenizer(
        features, seed=7, latent_dim=4, entries=4, epochs=3, warmup_epochs=3)
    assert torch.equal(first_codes, second_codes)
    assert first_diagnostics == second_diagnostics
    assert all(torch.equal(value, second.state_dict()[name])
               for name, value in first.state_dict().items())


@pytest.mark.parametrize('length', [0, 1, 2, 4, 8, 9, 10, 17, 25])
def test_windows_supervise_each_nonempty_prefix_target_once(length):
    model = TIGER(**TINY_CONFIG)
    history = [1000 + position * 13 for position in range(length)]
    model.index = {item: position + 1 for position, item in enumerate(history)}
    observed = []
    for sources, targets, selected in model._windows([history]):
        assert len(sources) == len(targets) == len(selected)
        assert 1 <= len(sources) <= TINY_CONFIG['max_history']
        for source, target, supervise in zip(sources, targets, selected):
            assert target == source + 1
            if supervise:
                observed.append(target)
    # Index i denotes original history position i-1; the first item is not a
    # target because training explicitly excludes an empty history.
    assert Counter(observed) == Counter(range(2, length + 1))


def test_windows_do_not_cross_user_boundaries():
    model = TIGER(**TINY_CONFIG)
    model.index = {item: item for item in range(1, 9)}
    windows = model._windows([[1, 2, 3], [], [4], [5, 6, 7, 8]])
    pairs = [(source, target) for inputs, targets, mask in windows
             for source, target, selected in zip(inputs, targets, mask) if selected]
    assert Counter(pairs) == Counter([(1, 2), (2, 3), (5, 6), (6, 7), (7, 8)])


def _transformer():
    torch.manual_seed(31)
    return SemanticTransformer([4, 5, 3], hidden=16, heads=2, layers=1,
                               decoder_layers=1, dropout=.2, max_history=8).eval()


def test_history_encoder_cannot_see_future_items():
    model = _transformer()
    source = torch.tensor([[[0, 1, 2], [1, 3, 0], [2, 1, 1], [3, 2, 0]]])
    changed = source.clone()
    changed[:, 2:] = torch.tensor([[[0, 4, 2], [1, 0, 1]]])
    with torch.inference_mode():
        original = model.encode(source)
        perturbed = model.encode(changed)
        short = model.encode(source[:, :2])
    torch.testing.assert_close(original[:, :2], perturbed[:, :2], rtol=0, atol=1e-6)
    torch.testing.assert_close(original[:, :2], short, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(original[:, 2:], perturbed[:, 2:])


def test_teacher_forcing_cannot_see_future_code_tokens():
    model = _transformer()
    context = torch.randn(2, 16)
    prefix = torch.tensor([[1, 2], [2, 1]])
    changed = prefix.clone()
    changed[:, 1] = torch.tensor([4, 3])
    with torch.inference_mode():
        original = model.decode(context, prefix)
        perturbed = model.decode(context, changed)
        for depth in range(3):
            incremental = model.decode(context, prefix[:, :depth])[-1]
            torch.testing.assert_close(original[depth], incremental, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(original[0], perturbed[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(original[1], perturbed[1], rtol=0, atol=1e-6)
    assert not torch.allclose(original[2], perturbed[2])


@pytest.fixture
def fitted():
    return TIGER(seed=7, **TINY_CONFIG).fit(deepcopy(CATALOG), deepcopy(HISTORIES), epochs=1)


def test_fit_recommend_arbitrary_catalog_empty_history_and_k(fitted):
    assert fitted.train_prefix_count == 5
    assert fitted.training_log[0]['examples'] == 5
    assert len(fitted.semantic_ids) == len(CATALOG)
    assert len(set(fitted.semantic_ids.values())) == len(CATALOG)
    assert all(fitted.item_by_id[code] == item for item, code in fitted.semantic_ids.items())
    for history in [[], [17], [17, 3, 17], list(CATALOG) * 5]:
        for k in [0, 1, 3, 4, 10, 100]:
            recommendations = fitted.recommend(history, k)
            assert isinstance(recommendations, list)
            assert len(recommendations) == min(k, len(CATALOG))
            assert len(set(recommendations)) == len(recommendations)
            assert all(type(item) is int and item in CATALOG for item in recommendations)
        # Previously observed items remain eligible; requesting the catalogue
        # necessarily returns every one of them, including the repeated 17.
        assert set(fitted.recommend(history, 100)) == set(CATALOG)


def test_repeat_fit_is_deterministic_and_does_not_mutate_inputs(fitted):
    catalog, histories = deepcopy(CATALOG), deepcopy(HISTORIES)
    before_model = {name: value.clone() for name, value in fitted.model.state_dict().items()}
    before_tokenizer = {name: value.clone() for name, value in fitted.tokenizer.state_dict().items()}
    before_codes = deepcopy(fitted.semantic_ids)
    before_ranking = fitted.recommend([17, 3], 10)
    assert fitted.fit(catalog, histories, epochs=1) is fitted
    assert catalog == CATALOG and histories == HISTORIES
    assert fitted.semantic_ids == before_codes
    assert fitted.recommend([17, 3], 10) == before_ranking
    assert all(torch.equal(value, fitted.model.state_dict()[name])
               for name, value in before_model.items())
    assert all(torch.equal(value, fitted.tokenizer.state_dict()[name])
               for name, value in before_tokenizer.items())


def test_fit_and_recommend_do_not_read_data_or_checkpoints(monkeypatch, fitted):
    # The fixture has already imported PyTorch's lazily imported optimizer
    # implementation. File access is now forbidden during the actual API calls.
    def forbidden(*args, **kwargs):
        raise AssertionError('fit/recommend must operate on their supplied data')

    with monkeypatch.context() as patch:
        patch.setattr(builtins, 'open', forbidden)
        patch.setattr(Path, 'open', forbidden)
        patch.setattr(torch, 'load', forbidden)
        patch.setattr(torch, 'save', forbidden)
        assert fitted.fit(CATALOG, HISTORIES, epochs=1) is fitted
        assert set(fitted.recommend([], 10)) == set(CATALOG)
        assert len(fitted.recommend([991, 3], 2)) == 2


def test_empty_catalog_and_histories_are_supported():
    empty = TIGER(**TINY_CONFIG)
    assert empty.fit({}, [], epochs=1) is empty
    assert empty.recommend([], 10) == []
    assert empty.recommend([], 0) == []
    model = TIGER(**TINY_CONFIG).fit({41: [1., 0.]}, [[], [41]], epochs=1)
    assert model.recommend([], 10) == [41]
    assert model.recommend([41], 10) == [41]
    assert model.training_log[0]['examples'] == 0


def test_recommend_requires_fitting_and_rejects_negative_k(fitted):
    with pytest.raises(RuntimeError, match='fit'):
        TIGER(**TINY_CONFIG).recommend([], 1)
    with pytest.raises(ValueError, match='nonnegative'):
        fitted.recommend([], -1)
