"""Shared CNN and chronological W1--W6-D. No labels are accepted by forward."""
import math
import torch
from torch import nn

MODELS = ('W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W5-T', 'W6-T', 'W5-D', 'W6-D')
UNKNOWN = 3


def model_flags(name):
    if name not in MODELS:
        raise ValueError('Unknown model: ' + name)
    normal = name not in ('W1', 'W3')
    feedback = name in ('W3', 'W4', 'W6', 'W6-T', 'W6-D')
    gru = name.startswith(('W5', 'W6'))
    fusion = 'delta' if name.endswith('-D') else 'token' if name.endswith('-T') else 'late' if gru else 'none'
    return normal, feedback, gru, fusion


class SharedCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = []
        incoming = 1
        kernel = config['cnn_kernel']
        for index, channels in enumerate(config['cnn_channels']):
            layers.extend([nn.Conv1d(incoming, channels, kernel, padding=kernel // 2), nn.ReLU()])
            if index in config['cnn_pool_after']:
                layers.append(nn.MaxPool1d(2))
            incoming = channels
        layers.append(nn.AdaptiveAvgPool1d(1))
        self.convolutions = nn.Sequential(*layers)
        self.projection = nn.Linear(incoming, config['embedding_dim']) if incoming != config['embedding_dim'] else nn.Identity()

    def forward(self, waves):
        if waves.ndim != 2 or waves.shape[-1] != 280:
            raise ValueError('CNN expects (beats, 280)')
        return self.projection(self.convolutions(waves[:, None, :]).squeeze(-1))


class AdaptiveECG(nn.Module):
    def __init__(self, name, config):
        super().__init__()
        self.name, self.config = name, dict(config)
        self.normal, self.feedback, self.use_gru, self.fusion = model_flags(name)
        dim = config['embedding_dim']
        if dim != 128 or config['gru_hidden_size'] != 128 or config['gru_num_layers'] != 1:
            raise ValueError('This controlled family requires embedding/GRU dim128 and one GRUCell')
        self.cnn = SharedCNN(config)
        feature_dim = dim + 1 + (dim + 1 if self.normal else 0)
        if self.feedback:
            self.label_embedding = nn.Embedding(4, config['label_embedding_dim'])
            feature_dim += config['label_embedding_dim']
        self.beat_projection = nn.Linear(feature_dim, dim)
        self.token_types = nn.Embedding(3, dim)  # beat, previous-state, delta
        layer = nn.TransformerEncoderLayer(dim, config['attention_heads'], config['ffn_dim'],
                    config['dropout'], activation='relu', batch_first=True, norm_first=False)
        self.transformer = nn.TransformerEncoder(layer, config['transformer_layers'], enable_nested_tensor=False)
        positions = torch.arange(config['window_size']).float()[:, None]
        frequencies = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.) / dim))
        pe = torch.zeros(config['window_size'], dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(positions * frequencies), torch.cos(positions * frequencies)
        self.register_buffer('position', pe)
        if self.use_gru:
            self.gru_projection = nn.Linear(2 * dim + 2, dim)
            self.gru = nn.GRUCell(dim, dim)
            self.initializer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())
            if self.fusion in ('token', 'delta'):
                self.state_projection = nn.Linear(dim, dim)
            if self.fusion == 'delta':
                self.delta_projection = nn.Linear(dim, dim)
        head_dim = dim + (2 * dim + 2 if self.normal else 0) + (dim if self.fusion == 'late' else 0)
        self.classifier = nn.Sequential(nn.Linear(head_dim, dim), nn.ReLU(), nn.Linear(dim, 3))

    def prototype(self, initial_waves):
        batch, count, samples = initial_waves.shape
        result = self.cnn(initial_waves.reshape(batch * count, samples)).reshape(batch, count, -1).mean(1)
        return result.detach() if self.config['prototype_detach'] else result

    def initial_state(self, prototype):
        return self.initializer(prototype) if self.use_gru else None

    def forward_features(self, embeddings, rr_previous, prototype, normal_rr, feedback, state=None, trace=None):
        batch, length, dim = embeddings.shape
        if length != self.config['window_size'] or rr_previous.shape != (batch, length, 1):
            raise ValueError('Window/RR shape mismatch')
        if normal_rr.shape != (batch, 1) or not torch.isfinite(normal_rr).all() or not (normal_rr > 0).all():
            raise ValueError('Invalid normal RR denominator')
        if not torch.isfinite(rr_previous).all() or (rr_previous < 0).any():
            raise ValueError('Invalid previous RR')
        relative = rr_previous / normal_rr[:, None, :]
        differences = (embeddings - prototype[:, None, :]).abs()
        features = [embeddings, rr_previous]
        if self.normal:
            features += [differences, relative]
        if self.feedback:
            if feedback.shape != (batch, length) or not (feedback[:, -1] == UNKNOWN).all():
                raise ValueError('Current beat feedback must be UNKNOWN')
            features += [self.label_embedding(feedback)]
        tokens = self.beat_projection(torch.cat(features, -1)) + self.position[None] + self.token_types.weight[0]
        previous = state
        current, delta = None, None
        current_features = torch.cat([embeddings[:, -1], differences[:, -1], rr_previous[:, -1], relative[:, -1]], -1)
        if self.use_gru:
            if previous is None:
                previous = self.initial_state(prototype)
            if self.config['state_reset_each_beat_control']:
                previous = self.initial_state(prototype)
            if self.fusion == 'delta':
                current = self.gru(self.gru_projection(current_features), previous)  # exactly once
                delta = current - previous
            if self.fusion in ('token', 'delta'):
                state_token = self.state_projection(previous) + self.token_types.weight[1]
                prefixes = [state_token[:, None]]
                if self.fusion == 'delta':
                    prefixes.append((self.delta_projection(delta) + self.token_types.weight[2])[:, None])
                tokens = torch.cat(prefixes + [tokens], 1)
        hidden = self.transformer(tokens)
        last_beat = hidden[:, -1]  # final BEAT, never the state/delta token
        head = [last_beat]
        if self.fusion == 'late':
            head.append(previous)
        if self.normal:
            head += [prototype, differences[:, -1], rr_previous[:, -1], relative[:, -1]]
        logits = self.classifier(torch.cat(head, -1))
        if self.use_gru and self.fusion != 'delta':
            current = self.gru(self.gru_projection(current_features), previous)  # after classification
            delta = current - previous
        if trace is not None:
            trace.update(tokens=tokens, token_count=tokens.shape[1], last_beat=last_beat,
                         previous_state=previous, current_state=current, delta=delta)
        return logits, current

    def forward(self, waves, rr_previous, initial_waves, normal_rr, feedback, state=None, trace=None):
        batch, length, samples = waves.shape
        embeddings = self.cnn(waves.reshape(batch * length, samples)).reshape(batch, length, -1)
        return self.forward_features(embeddings, rr_previous, self.prototype(initial_waves),
                                     normal_rr, feedback, state, trace)

    def specification(self):
        return dict(model=self.name, normal=self.normal, feedback=self.feedback, gru=self.use_gru, fusion=self.fusion,
                    conv_layers=len(self.config['cnn_channels']), cnn_channels=self.config['cnn_channels'],
                    cnn_kernel=self.config['cnn_kernel'], cnn_pool_after=self.config['cnn_pool_after'],
                    transformer_layers=self.config['transformer_layers'], embedding_dim=128,
                    parameter_count=sum(p.numel() for p in self.parameters()),
                    prototype_detach=self.config['prototype_detach'],
                    token_count=self.config['window_size'] + (2 if self.fusion == 'delta' else 1 if self.fusion == 'token' else 0))
