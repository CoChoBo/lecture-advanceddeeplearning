"""Xia 2023 CNN + Transformer, N/S/V. See reproduction_deviations.md."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CNNEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(1 if i == 0 else 16, 16, 2) for i in range(5)])

    def forward(self, waves, trace=None):
        b, length, samples = waves.shape
        if samples != 280:
            raise ValueError('CNN requires 280 samples')
        x = waves.reshape(b*length, 1, 280)
        if trace is not None:
            trace['input'] = list(x.shape)
        for i, conv in enumerate(self.convs):
            # TensorFlow SAME for an even kernel: zero pad one sample on right.
            x = F.relu(conv(F.pad(x, (0, 1))))
            if trace is not None:
                trace[f'conv{i+1}'] = list(x.shape)
            if i < 4:
                x = F.max_pool1d(x, 2, 2, ceil_mode=True)
                if trace is not None:
                    trace[f'pool{i+1}'] = list(x.shape)
        # Match the length-major flattening of a channels-last CNN.
        x = x.transpose(1, 2).reshape(b, length, -1)
        if x.shape[-1] != 288:
            raise RuntimeError(f'Unexpected embedding shape {x.shape}')
        return x


class ProjectedAttention(nn.Module):
    def __init__(self, d_model=289, heads=8, head_dim=37):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads*head_dim
        self.qkv = nn.Linear(d_model, 3*inner)
        self.output = nn.Linear(inner, d_model)

    def forward(self, x, valid):
        b, length, _ = x.shape
        if not valid.any(dim=1).all():
            raise ValueError('Entirely padded sequence')
        qkv = self.qkv(x).reshape(b, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        score = score.masked_fill(~valid[:, None, None, :], float('-inf'))
        value = score.softmax(dim=-1) @ v
        return self.output(value.transpose(1, 2).reshape(b, length, -1))


class XiaCNNTransformer(nn.Module):
    def __init__(self, dropout=0.1, head_dim=37):
        super().__init__()
        self.cnn = CNNEmbedding()
        self.attention = ProjectedAttention(head_dim=head_dim)
        self.norm1 = nn.LayerNorm(289, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(289, 32), nn.ReLU(), nn.Linear(32, 289), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(289, eps=1e-5)
        self.classifier = nn.Linear(289, 3)
        position = torch.arange(15).float()[:, None]
        freq = torch.exp(torch.arange(0, 289, 2).float()*(-math.log(10000)/289))
        pe = torch.zeros(15, 289)
        pe[:, 0::2] = torch.sin(position*freq)
        pe[:, 1::2] = torch.cos(position*freq[:144])
        self.register_buffer('pe', pe)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, waves, rr, valid, trace=None):
        if waves.shape[1:] != (15, 280) or rr.shape != (*waves.shape[:2], 1):
            raise ValueError('Expected waves (B,15,280), rr (B,15,1)')
        x = torch.cat([self.cnn(waves, trace), rr], dim=-1)
        if trace is not None:
            trace['cnn_output'] = [waves.shape[0], 15, 288]
            trace['combined'] = list(x.shape)
        x = x + self.pe[None, :, :]
        x = self.norm1(x + self.attention(x, valid))
        x = self.norm2(x + self.ffn(x))
        logits = self.classifier(x)
        if trace is not None:
            trace['transformer_output'] = list(x.shape)
            trace['classification_output'] = list(logits.shape)
        return logits


def focal_loss(logits, labels, valid, alpha=0.25, gamma=2.0):
    """Eq14-15: classwise binary-complement focal terms on softmax outputs.

    Reduction across classes is unspecified in the paper: we SUM class terms,
    then average over valid tokens. Scalar alpha applies to every class term.
    """
    mask = valid & labels.ge(0)
    if not mask.any():
        return logits.sum()*0
    prob = logits[mask].softmax(dim=-1).clamp(1e-7, 1-1e-7)
    target = F.one_hot(labels[mask], 3).to(prob.dtype)
    pt = target*prob + (1-target)*(1-prob)
    return (-alpha*(1-pt).pow(gamma)*pt.log()).sum(dim=-1).mean()
