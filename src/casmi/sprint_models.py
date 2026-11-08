"""Matched random-init Qwen3 and compact bidirectional peak transformers.

Design credit: sanpier spectrum-candidate kit and our exp_071 v3. Implementation
uses float32 mass features and identical inputs/objectives for both backbones.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class Ranker(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__(); self.cfg=cfg;self.backbone_name=backbone
        d=cfg['width'];self.register_buffer('wavelengths',torch.logspace(
            torch.log10(torch.tensor(cfg['min_wavelength'])),torch.log10(torch.tensor(cfg['max_wavelength'])),cfg['frequencies']))
        self.input=nn.Linear(4*cfg['frequencies']+4,d)
        self.meta=nn.Sequential(nn.Linear(8,d),nn.GELU(),nn.Linear(d,d))
        if backbone=='qwen':
            from transformers import Qwen3Config,Qwen3Model
            self.encoder=Qwen3Model(Qwen3Config(vocab_size=8,hidden_size=d,
                intermediate_size=d*4,num_hidden_layers=cfg['layers'],num_attention_heads=cfg['heads'],
                num_key_value_heads=cfg['heads'],head_dim=d//cfg['heads'],use_cache=False,
                max_position_embeddings=cfg['max_peaks'],attention_dropout=cfg['dropout']))
        elif backbone=='compact':
            layer=nn.TransformerEncoderLayer(d,cfg['heads'],d*4,cfg['dropout'],
                batch_first=True,norm_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,cfg['layers'],enable_nested_tensor=False)
        else:raise ValueError(backbone)
        self.norm=nn.LayerNorm(d)
        self.structure=nn.Sequential(nn.Linear(2048,d*2),nn.GELU(),nn.Linear(d*2,d))
        self.aux=nn.Linear(d,2048)

    def spectrum(self,x,meta):
        # Compute coordinates before mixed precision projections; cache is always float32.
        coords=x[:,:,[0,2]].float();phi=coords.unsqueeze(-1)*(2*torch.pi)/self.wavelengths
        raw=torch.stack([x[:,:,0]/1000,x[:,:,1],x[:,:,2]/1000,x[:,:,3]],dim=-1)
        features=torch.cat([raw,phi.sin().flatten(2),phi.cos().flatten(2)],-1)
        mask=x[:,:,3]>0
        if not mask.any(dim=1).all():raise ValueError('empty spectrum')
        tokens=self.input(features)+self.meta(meta)[:,None,:]
        if self.backbone_name=='qwen':
            h=self.encoder(inputs_embeds=tokens,attention_mask=mask.long()).last_hidden_state
        else:h=self.encoder(tokens,src_key_padding_mask=~mask)
        h=self.norm((h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None])
        return F.normalize(h,dim=-1),self.aux(h)

    def candidates(self,fp):return F.normalize(self.structure(fp),dim=-1)

    def scores(self,z,fp):
        return torch.einsum('bd,bkd->bk',z,self.candidates(fp))/self.cfg['temperature']

    def forward(self,x,meta,fp):
        z,p=self.spectrum(x,meta);return self.scores(z,fp),p
