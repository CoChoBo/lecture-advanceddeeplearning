"""Unchanged shared CNN3 extracted from the existing model."""
from torch import nn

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
