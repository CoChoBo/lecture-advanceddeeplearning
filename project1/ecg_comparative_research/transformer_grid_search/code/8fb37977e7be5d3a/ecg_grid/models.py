"""Three NEW models; Xia baseline is never in the experiment registry."""
import math
import torch
from torch import nn


class Sinusoidal(nn.Module):
    def __init__(self,length,dim=128):
        super().__init__()
        positions=torch.arange(length).float()[:,None]
        frequencies=torch.exp(torch.arange(0,dim,2).float()*(-math.log(10000.)/dim))
        pe=torch.zeros(length,dim)
        pe[:,0::2]=torch.sin(positions*frequencies)
        pe[:,1::2]=torch.cos(positions*frequencies)
        self.register_buffer('pe',pe)

    def forward(self,x):
        return x+self.pe[None,:x.shape[1],:]


def encoder(config):
    layer=nn.TransformerEncoderLayer(d_model=128,nhead=8,dim_feedforward=256,
        dropout=config['dropout'],activation='relu',batch_first=True,norm_first=False)
    return nn.TransformerEncoder(layer,num_layers=1,enable_nested_tensor=False)


class ECGTransformer(nn.Module):
    def __init__(self,model='M1',rr_dim=1,sequence_length=15,cls=False,dropout=.1):
        super().__init__()
        if model not in {'M1','M2','M3'} or rr_dim not in {1,2,3} or sequence_length not in {5,10,15}:
            raise ValueError('Unsupported grid condition')
        self.model_name,self.rr_dim,self.length,self.use_cls=model,rr_dim,sequence_length,cls
        channels={'M1':[], 'M2':[32,64,128], 'M3':[16,32,64,96,128]}[model]
        pools={'M1':set(),'M2':{0,1},'M3':{0,1,3}}[model]
        layers=[]; in_channels=1; tokens=280
        for i,out_channels in enumerate(channels):
            layers += [nn.Conv1d(in_channels,out_channels,kernel_size=5,padding=2),nn.ReLU()]
            if i in pools:
                layers.append(nn.MaxPool1d(2,2))
                tokens//=2
            in_channels=out_channels
        self.cnn=nn.Sequential(*layers) if layers else None
        self.sample_projection=nn.Linear(1,128) if model=='M1' else nn.Identity()
        self.intra_position=Sinusoidal(tokens)
        self.intra_transformer=encoder({'dropout':dropout})
        self.rr_projection=nn.Linear(128+rr_dim,128)
        self.inter_position=Sinusoidal(sequence_length+int(cls))
        self.inter_transformer=encoder({'dropout':dropout})
        if cls:
            self.cls_token=nn.Parameter(torch.empty(1,1,128))
            nn.init.normal_(self.cls_token,mean=0,std=.02)
        self.classifier=nn.Linear(256 if cls else 128,3)
        self.intra_tokens=tokens

    def forward(self,waves,rr,valid,trace=None):
        batch,length,samples=waves.shape
        if (length,samples)!=(self.length,280) or rr.shape!=(batch,length,self.rr_dim):
            raise ValueError('Input shape does not match frozen run specification')
        if valid.shape!=(batch,length) or not valid.any(dim=1).all():
            raise ValueError('Invalid/all-padding sequence')
        x=waves.reshape(batch*length,1,280)
        if self.cnn is None:
            x=self.sample_projection(x.transpose(1,2))
        else:
            x=self.cnn(x).transpose(1,2)
        if trace is not None: trace['intra_tokens']=list(x.shape)
        x=self.intra_transformer(self.intra_position(x)).mean(dim=1)
        x=x.reshape(batch,length,128)
        x=self.rr_projection(torch.cat([x,rr],dim=-1))
        if trace is not None: trace['beat_embeddings']=list(x.shape)
        if self.use_cls:
            x=torch.cat([self.cls_token.expand(batch,-1,-1),x],dim=1)
            mask=torch.cat([torch.ones(batch,1,dtype=torch.bool,device=valid.device),valid],dim=1)
        else:
            mask=valid
        x=self.inter_transformer(self.inter_position(x),src_key_padding_mask=~mask)
        if trace is not None: trace['inter_output']=list(x.shape)
        if self.use_cls:
            context=x[:,:1,:].expand(-1,length,-1)
            x=torch.cat([x[:,1:,:],context],dim=-1)
        logits=self.classifier(x)
        if trace is not None: trace['logits']=list(logits.shape)
        return logits

    def specification(self):
        return dict(model=self.model_name,conv_layers=sum(isinstance(m,nn.Conv1d) for m in self.modules()),
            pool_layers=sum(isinstance(m,nn.MaxPool1d) for m in self.modules()),cnn_kernel=5 if self.cnn is not None else None,
            intra_token_count=self.intra_tokens,embedding_dim=128,heads=8,intra_layers=1,inter_layers=1,
            ffn_dim=256,rr_dim=self.rr_dim,sequence_length=self.length,cls=self.use_cls,
            parameter_count=sum(p.numel() for p in self.parameters()))
