"""Unchanged M1 morphology; only RR dimensions differ."""
import torch
from torch import nn
from .cnn import SharedCNN
from .rr import FEATURES
MODELS=('R0','R1','R2')

class NormalReferenceClassifier(nn.Module):
    def __init__(self,name,config):
        super().__init__()
        self.name=name; self.config=dict(config); self.input_dim=512+len(FEATURES[name])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config['seed']); self.cnn=SharedCNN(config)
            torch.default_generator.manual_seed(config['seed']+1)
            first=nn.Linear(self.input_dim,config['mlp_hidden'])
            torch.default_generator.manual_seed(config['seed']+2)
            last=nn.Linear(config['mlp_hidden'],3)
            self.classifier=nn.Sequential(first,nn.ReLU(),last)

    def encode_references(self,waves):
        if waves.ndim!=4 or waves.shape[1:]!=(5,1,280): raise ValueError('Reference shape')
        return self.cnn(waves.reshape(-1,280)).reshape(len(waves),5,128)

    def classify_embeddings(self,current,normal_embeddings,rr_features,trace=None):
        if current.shape!=(len(current),128) or normal_embeddings.shape!=(len(current),5,128): raise ValueError('Embedding shape')
        if rr_features.shape!=(len(current),len(FEATURES[self.name])) or not torch.isfinite(rr_features).all() or (rr_features<=0).any():
            raise ValueError('Invalid RR features')
        reference=normal_embeddings.mean(1); signed=current-reference
        features=torch.cat([current,reference,signed,signed.abs(),rr_features],-1)
        if trace is not None:
            trace.update(current_embedding=current,normal_embeddings=normal_embeddings,reference=reference,
                mean_reference=reference,signed_difference=signed,difference=signed.abs(),features=features,
                attention_weights=None,head_weights=None)
        return self.classifier(features)

    def forward(self,current_waves,unique_reference_waves,reference_map,rr_features,trace=None):
        if current_waves.ndim!=3 or current_waves.shape[1:]!=(1,280): raise ValueError('Current shape')
        if unique_reference_waves.ndim!=4 or unique_reference_waves.shape[1:]!=(5,1,280): raise ValueError('Normal shape')
        b=len(current_waves); u=len(unique_reference_waves)
        if reference_map.shape!=(b,) or reference_map.min()<0 or reference_map.max()>=u: raise ValueError('Reference map')
        embeddings=self.cnn(torch.cat([current_waves[:,0],unique_reference_waves.reshape(-1,280)]))
        normals=embeddings[b:].reshape(u,5,128)[reference_map]
        if trace is not None: trace['cnn_encoded_waveforms']=b+u*5
        return self.classify_embeddings(embeddings[:b],normals,rr_features,trace)

    def specification(self):
        return dict(model=self.name,cnn_layers=3,cnn_channels=[32,64,128],cnn_kernel=5,cnn_pool_after=[0,1],
            embedding_dim=128,normal_beats=5,prototype='mean',mlp=[self.input_dim,self.config['mlp_hidden'],3],
            dropout=0.,RR_features=FEATURES[self.name],parameter_count=sum(p.numel() for p in self.parameters()),
            initialization='same existing M1 seeds: CNN=seed, first Linear=seed+1, output Linear=seed+2; first-layer shapes differ')
