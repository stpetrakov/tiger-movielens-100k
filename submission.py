"""CPU TIGER: learned residual semantic IDs and autoregressive catalog retrieval.

No dataset paths or checkpoints are read by fit/recommend. Explicit persistence
is separate from training. See SOLUTION.md for the architecture and protocol.
"""
from collections.abc import Iterator
from pathlib import Path
import random
import sys
import time
from typing import Self

import torch
from torch import nn
from torch.nn import functional as F

from tiger_tokenizer import RQVAE, make_semantic_ids, residual_quantize, train_tokenizer
from tiger_search import CatalogTrie, SearchResult, beam_search
from tiger_model import SemanticTransformer

Code = tuple[int, ...]
Seq2Seq = SemanticTransformer


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    """The public helper includes empty prefixes; fit excludes those explicitly."""
    for history in histories:
        for t, target in enumerate(history):
            yield history[:t], target


class TIGER:
    def __init__(self, seed: int = 42, *, hidden: int = 96, heads: int = 4,
                 layers: int = 2, decoder_layers: int = 1, dropout: float = 0.2,
                 max_history: int = 128, train_stride: int = 64,
                 batch_size: int = 16, learning_rate: float = 0.001,
                 weight_decay: float = 0.01, label_smoothing: float = 0.0,
                 latent_dim: int = 32, levels: int = 2, entries: int = 16,
                 tokenizer_epochs: int = 100, beam_size: int = 40,
                 threads: int = 2):
        self.seed = seed
        self.config = dict(hidden=hidden, heads=heads, layers=layers,
                           decoder_layers=decoder_layers, dropout=dropout,
                           max_history=max_history, train_stride=train_stride,
                           batch_size=batch_size, learning_rate=learning_rate,
                           weight_decay=weight_decay, label_smoothing=label_smoothing,
                           latent_dim=latent_dim, levels=levels, entries=entries,
                           tokenizer_epochs=tokenizer_epochs, beam_size=beam_size,
                           threads=threads)
        if not (1 <= train_stride <= max_history):
            raise ValueError('require 1 <= train_stride <= max_history')
        if batch_size < 1 or beam_size < 1 or threads < 1:
            raise ValueError('batch_size, beam_size and threads must be positive')
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.training_log: list[dict] = []
        self.tokenizer_diagnostics: dict = {}
        self.epochs_trained = 0
        self._fitted = False

    def _index_codes(self):
        self.ids = sorted(self.semantic_ids)
        self.index = {item: i + 1 for i, item in enumerate(self.ids)}
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        codes = list(self.semantic_ids.values())
        self.vocab_sizes = [self.config['entries']] * self.config['levels']
        self.vocab_sizes.append(max((c[-1] for c in codes), default=0) + 1)
        self.code_table = torch.zeros((len(self.ids) + 1, len(self.vocab_sizes)), dtype=torch.long)
        for item, idx in self.index.items():
            self.code_table[idx] = torch.tensor(self.semantic_ids[item])
        self.trie = CatalogTrie(codes)

    def _make_network(self):
        names = ('hidden', 'heads', 'layers', 'decoder_layers', 'dropout', 'max_history')
        self.model = SemanticTransformer(self.vocab_sizes, **{n: self.config[n] for n in names})

    def _windows(self, histories):
        """Every nonempty train-prefix target occurs once per epoch.

        Causal attention reuses prefix representations. Windows overlap for
        context, while the labels in the overlap are masked, not duplicated.
        """
        maximum, stride = self.config['max_history'], self.config['train_stride']
        windows = []
        for history in histories:
            mapped = [self.index[item] for item in history]
            for t in range(1, len(mapped), stride):
                end = min(t + stride, len(mapped))
                start = max(0, end - 1 - maximum)
                source = mapped[start:end - 1]
                target = mapped[start + 1:end]
                supervise = [start + j + 1 >= t for j in range(len(source))]
                windows.append((source, target, supervise))
        return windows

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        if epochs < 0:
            raise ValueError('epochs must be nonnegative')
        if any(item not in catalog for h in histories for item in h):
            raise ValueError('history contains an item outside the supplied catalog')
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.config['threads'])
        torch.use_deterministic_algorithms(True)
        self.training_log = []
        self.epochs_trained = 0
        self._fitted = False
        if not catalog:
            self.semantic_ids = {}
            self.item_by_id = {}
            self.tokenizer_diagnostics = {'used_entries': [], 'collision_fraction': 0.0}
            self._fitted = True
            return self
        item_ids = sorted(catalog)
        features = torch.tensor([catalog[item] for item in item_ids], dtype=torch.float32)
        if features.ndim != 2 or features.shape[1] == 0 or not torch.isfinite(features).all():
            raise ValueError('catalog needs equal-length finite nonempty feature vectors')
        start = time.perf_counter()
        self.tokenizer, codes, self.tokenizer_diagnostics = train_tokenizer(
            features, seed=self.seed, latent_dim=self.config['latent_dim'],
            levels=self.config['levels'], entries=self.config['entries'],
            epochs=self.config['tokenizer_epochs'])
        self.tokenizer_seconds = time.perf_counter() - start
        self.semantic_ids = make_semantic_ids({item: tuple(code) for item, code in zip(item_ids, codes.tolist())})
        self._index_codes()
        torch.manual_seed(self.seed + 1)
        self._make_network()
        self._optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config['learning_rate'],
                                           weight_decay=self.config['weight_decay'])
        self._generator = torch.Generator().manual_seed(self.seed + 2)
        self.train_prefix_count = sum(max(0, len(h) - 1) for h in histories)
        self._fitted = True
        return self.train_epochs(histories, epochs)

    def train_epochs(self, histories: list[list[int]], epochs: int) -> Self:
        """Continue the same training run; useful for validation-only checkpoints."""
        if epochs < 0:
            raise ValueError('epochs must be nonnegative')
        if not self.semantic_ids:
            return self
        if not hasattr(self, '_optimizer') or not hasattr(self, '_generator'):
            raise RuntimeError('loaded checkpoints support inference; call fit to start training')
        windows = self._windows(histories)
        expected = sum(max(0, len(h) - 1) for h in histories)
        assert sum(sum(w[2]) for w in windows) == expected
        batch_size = self.config['batch_size']
        for _ in range(epochs):
            start = time.perf_counter()
            self.model.train()
            total_loss, total_examples = 0.0, 0
            order = torch.randperm(len(windows), generator=self._generator).tolist()
            for offset in range(0, len(order), batch_size):
                examples = [windows[i] for i in order[offset:offset + batch_size]]
                width = max(len(row[0]) for row in examples)
                sources = torch.zeros((len(examples), width), dtype=torch.long)
                targets = torch.zeros_like(sources)
                selected = torch.zeros_like(sources, dtype=torch.bool)
                for b, (source, target, mask) in enumerate(examples):
                    sources[b, :len(source)] = torch.tensor(source)
                    targets[b, :len(target)] = torch.tensor(target)
                    selected[b, :len(mask)] = torch.tensor(mask)
                # The causal mask prevents targets leaking through future inputs.
                states = self.model.encode(self.code_table[sources], sources.eq(0))
                context = states[selected]
                target_codes = self.code_table[targets[selected]]
                logits = self.model.decode(context, target_codes[:, :-1])
                loss = sum(F.cross_entropy(out, target_codes[:, d],
                                          label_smoothing=self.config['label_smoothing'])
                           for d, out in enumerate(logits)) / len(self.vocab_sizes)
                self._optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self._optimizer.step()
                n = len(target_codes)
                total_loss += loss.item() * n
                total_examples += n
            assert total_examples == expected
            self.epochs_trained += 1
            row = dict(epoch=self.epochs_trained, loss=total_loss / max(1, total_examples),
                       examples=total_examples, seconds=time.perf_counter() - start)
            self.training_log.append(row)
            print(f'TIGER epoch {row["epoch"]}: loss={row["loss"]:.5f}; '
                  f'prefixes={total_examples}; {row["seconds"]:.2f}s', file=sys.stderr, flush=True)
        self.model.eval()
        return self

    @torch.inference_mode()
    def search(self, history: list[int], k: int, *, return_trace: bool = False):
        if not self._fitted:
            raise RuntimeError('call fit or load before recommend')
        if k < 0:
            raise ValueError('k must be nonnegative')
        wanted = min(k, len(self.semantic_ids))
        if not wanted:
            return SearchResult([], [], ()) if return_trace else []
        self.model.eval()
        mapped = [self.index[item] for item in history if item in self.index]
        mapped = mapped[-self.config['max_history']:]
        if mapped:
            tokens = torch.tensor([mapped])
            context = self.model.encode(self.code_table[tokens], tokens.eq(0))[:, -1]
        else:
            context = self.model.empty_context[None]

        def step_batch(prefixes):
            depth = len(prefixes[0])
            prefix_tensor = torch.tensor(prefixes, dtype=torch.long).reshape(len(prefixes), depth)
            return self.model.decode(context.expand(len(prefixes), -1), prefix_tensor)[-1]

        width = min(len(self.ids), max(self.config['beam_size'], wanted))
        while True:
            result = self.trie.search(step_batch, width, wanted, return_trace=return_trace)
            found = result.codes if return_trace else result
            if len(found) >= wanted or width >= len(self.ids):
                return result
            width = min(len(self.ids), width * 2)

    def recommend(self, history: list[int], k: int) -> list[int]:
        return [self.item_by_id[code] for code in self.search(history, k)]

    def save(self, path: str | Path):
        """Explicit persistence; neither fit nor recommend calls this method."""
        if not self._fitted or not self.semantic_ids:
            raise ValueError('save requires a fitted nonempty model')
        payload = dict(version=1, seed=self.seed, config=self.config,
                       semantic_ids=self.semantic_ids, state=self.model.state_dict(),
                       tokenizer_state=self.tokenizer.state_dict(),
                       tokenizer_feature_dim=self.tokenizer.encoder[0].in_features,
                       tokenizer_diagnostics=self.tokenizer_diagnostics,
                       tokenizer_seconds=self.tokenizer_seconds,
                       training_log=self.training_log, epochs_trained=self.epochs_trained,
                       train_prefix_count=self.train_prefix_count)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload['version'] != 1:
            raise ValueError('unsupported checkpoint version')
        instance = cls(seed=payload['seed'], **payload['config'])
        torch.set_num_threads(instance.config['threads'])
        instance.semantic_ids = {int(i): tuple(c) for i, c in payload['semantic_ids'].items()}
        instance._index_codes()
        instance._make_network()
        instance.model.load_state_dict(payload['state'], strict=True)
        instance.model.eval()
        instance.tokenizer = RQVAE(payload['tokenizer_feature_dim'], instance.config['latent_dim'],
                                   instance.config['levels'], instance.config['entries'])
        instance.tokenizer.load_state_dict(payload['tokenizer_state'], strict=True)
        instance.tokenizer.eval()
        for key in ('tokenizer_diagnostics', 'tokenizer_seconds', 'training_log',
                    'epochs_trained', 'train_prefix_count'):
            setattr(instance, key, payload[key])
        instance._fitted = True
        return instance
