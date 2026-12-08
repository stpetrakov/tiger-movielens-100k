"""Causal history Transformer + autoregressive semantic-code Transformer.

All supervised prefixes share one causal pass. One-state cross attention
memory carries each prefix representation into the semantic-ID decoder.
"""
import torch
from torch import nn


class SemanticTransformer(nn.Module):
    def __init__(self, vocab_sizes, hidden=96, heads=4, layers=2,
                 decoder_layers=1, dropout=0.2, max_history=128):
        super().__init__()
        self.vocab_sizes = list(vocab_sizes)
        self.hidden = hidden
        self.code_embeddings = nn.ModuleList(nn.Embedding(v, hidden) for v in vocab_sizes)
        self.fusion = nn.Linear(hidden * len(vocab_sizes), hidden)
        self.history_positions = nn.Embedding(max_history, hidden)
        self.code_positions = nn.Embedding(len(vocab_sizes), hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.output_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.decoder = nn.ModuleList([
            nn.TransformerDecoderLayer(hidden, heads, hidden * 4, dropout,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(decoder_layers)])
        self.decoder_norm = nn.LayerNorm(hidden)
        self.outputs = nn.ModuleList(nn.Linear(hidden, v) for v in vocab_sizes)
        self.bos = nn.Parameter(torch.empty(hidden))
        self.empty_context = nn.Parameter(torch.zeros(hidden))
        nn.init.normal_(self.bos, std=0.02)
        for emb in [*self.code_embeddings, self.history_positions, self.code_positions]:
            nn.init.normal_(emb.weight, std=0.02)

    def encode(self, source_codes, padding_mask=None):
        length = source_codes.shape[1]
        embeddings = [emb(source_codes[..., d]) for d, emb in enumerate(self.code_embeddings)]
        x = self.fusion(torch.cat(embeddings, dim=-1))
        positions = torch.arange(length, device=x.device)
        x = self.dropout(self.input_norm(x + self.history_positions(positions)))
        causal = torch.ones((length, length), dtype=torch.bool, device=x.device).triu(1)
        for layer in self.encoder:
            x = layer(x, src_mask=causal, src_key_padding_mask=padding_mask)
        return self.output_norm(x)

    def decode(self, context, prefix):
        """BOS + prefix; a separate full vocabulary for every code position."""
        batch, depth = prefix.shape
        x = [self.bos.expand(batch, -1)]
        x.extend(self.code_embeddings[d](prefix[:, d]) for d in range(depth))
        x = torch.stack(x, dim=1)
        positions = torch.arange(depth + 1, device=x.device)
        x = self.dropout(x + self.code_positions(positions))
        causal = torch.ones((depth + 1, depth + 1), dtype=torch.bool, device=x.device).triu(1)
        for layer in self.decoder:
            x = layer(x, context[:, None], tgt_mask=causal)
        x = self.decoder_norm(x)
        return [self.outputs[d](x[:, d]) for d in range(depth + 1)]
