"""One beat, five fixed normal waveforms; no temporal window or recurrent state."""
import math
import torch
from torch import nn
from .cnn import SharedCNN

MODELS=('M0','M1','M2')


class NormalCrossAttention(nn.Module):
    """Multi-head Q/K weights; original embeddings are the identity-projected values.

    Learned V/O projections would not contribute to the requested original-space
    readout, so they are deliberately absent rather than unused trainable parameters.
    Feature dropout on projected Q/K preserves normalized, nonnegative weights.
    """
    def __init__(self,dim=128,heads=4,dropout=.1):
        super().__init__()
        if dim%heads: raise ValueError('Embedding dimension must divide by heads')
        self.dim,self.heads,self.head_dim=dim,heads,dim//heads
        self.query=nn.Linear(dim,dim,bias=False)
        self.key=nn.Linear(dim,dim,bias=False)
        self.dropout=nn.Dropout(dropout)

    def forward(self,current,normals):
        b,k,d=normals.shape
        q=self.dropout(self.query(current)).reshape(b,self.heads,1,self.head_dim)
        keys=self.dropout(self.key(normals)).reshape(b,k,self.heads,self.head_dim).transpose(1,2)
        scores=torch.matmul(q,keys.transpose(-1,-2)).float()/math.sqrt(self.head_dim)
        head_weights=scores.softmax(-1).squeeze(-2)
        weights=head_weights.mean(1)
        reference=torch.einsum('bk,bkd->bd',weights,normals.float())
        return reference,weights,head_weights


class NormalReferenceClassifier(nn.Module):
    def __init__(self,name,config):
        super().__init__()
        if name not in MODELS: raise ValueError('Only M0/M1/M2 supported')
        self.name,self.config=name,dict(config)
        self.input_dim=130 if name=='M0' else 514
        # Named component seeds make CNN and output layer identical across all models,
        # and the entire MLP identical between M1/M2 despite M0's different first-layer shape.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config['seed']); self.cnn=SharedCNN(config)
            torch.default_generator.manual_seed(config['seed']+1); first=nn.Linear(self.input_dim,config['mlp_hidden'])
            torch.default_generator.manual_seed(config['seed']+2); last=nn.Linear(config['mlp_hidden'],3)
            self.classifier=nn.Sequential(first,nn.ReLU(),last)
            if name=='M2':
                torch.default_generator.manual_seed(config['seed']+3)
                self.attention=NormalCrossAttention(128,config['attention_heads'],config['attention_dropout'])

    def classify_embeddings(self,current,normal_embeddings,rr_features,trace=None):
        if current.ndim!=2 or current.shape[1]!=128:
            raise ValueError('Expected current[B,128]')
        if self.name!='M0' and (normal_embeddings is None or normal_embeddings.shape!=(len(current),5,128)):
            raise ValueError('Expected normals[B,5,128]')
        if rr_features.shape!=(len(current),2) or not torch.isfinite(rr_features).all() or (rr_features<=0).any():
            raise ValueError('Expected positive finite RR_ratio_prev/RR_ratio_normal[B,2]')
        mean=normal_embeddings.mean(1) if normal_embeddings is not None else None
        if self.name=='M0':
            reference,weights,head_weights=None,None,None
        elif self.name=='M2':
            reference,weights,head_weights=self.attention(current,normal_embeddings)
        else:
            reference=mean
            weights=torch.full((len(current),5),.2,device=current.device)
            head_weights=None
        signed=current-reference if reference is not None else None
        difference=signed.abs() if signed is not None else None
        features=torch.cat([current,rr_features],-1) if self.name=='M0' else torch.cat([current,reference,signed,difference,rr_features],-1)
        logits=self.classifier(features)
        if trace is not None:
            trace.update(current_embedding=current,normal_embeddings=normal_embeddings,reference=reference,
                         mean_reference=mean,difference=difference,signed_difference=signed,features=features,
                         attention_weights=weights,head_weights=head_weights)
        return logits

    def encode_references(self,reference_waves):
        if reference_waves.ndim!=4 or reference_waves.shape[1:]!=(5,1,280):
            raise ValueError('Expected references[unique_sessions,5,1,280]')
        u=len(reference_waves)
        return self.cnn(reference_waves.reshape(u*5,280)).reshape(u,5,128)

    def forward(self,current_waves,unique_reference_waves,reference_map,rr_features,trace=None):
        if current_waves.ndim!=3 or current_waves.shape[1:]!=(1,280):
            raise ValueError('Expected current[B,1,280]')
        if self.name=='M0':
            if trace is not None: trace['cnn_encoded_waveforms']=len(current_waves)
            return self.classify_embeddings(self.cnn(current_waves[:,0]),None,rr_features,trace)
        if unique_reference_waves.ndim!=4 or unique_reference_waves.shape[1:]!=(5,1,280):
            raise ValueError('Expected unique references[U,5,1,280]')
        b,u=len(current_waves),len(unique_reference_waves)
        if reference_map.shape!=(b,) or reference_map.min()<0 or reference_map.max()>=u:
            raise ValueError('Invalid sample-to-session map')
        # One shared CNN call: each session's normal set encoded once per batch, with its graph intact.
        all_waves=torch.cat([current_waves[:,0],unique_reference_waves.reshape(u*5,280)],0)
        embeddings=self.cnn(all_waves)
        normal_embeddings=embeddings[b:].reshape(u,5,128)[reference_map]
        if trace is not None: trace['cnn_encoded_waveforms']=b+u*5
        return self.classify_embeddings(embeddings[:b],normal_embeddings,rr_features,trace)

    def specification(self):
        return dict(model=self.name,cnn_layers=3,cnn_channels=[32,64,128],cnn_kernel=5,
                    cnn_pool_after=[0,1],embedding_dim=128,mlp=[self.input_dim,self.config['mlp_hidden'],3],
                    normal_beats=5,attention_heads=self.config['attention_heads'] if self.name=='M2' else 0,
                    attention_layers=1 if self.name=='M2' else 0,
                    value_readout='head-averaged weights times original normal embeddings',
                    learned_value_or_output_projection=False,dropout_location='projected_query_key' if self.name=='M2' else 'none',
                    morphology_reference=self.name!='M0',RR_features=['RR_ratio_prev','RR_ratio_normal'],
                    initialization='component seeds: CNN=seed, MLP1=seed+1, MLP2=seed+2, QK=seed+3',
                    parameter_count=sum(p.numel() for p in self.parameters()))
