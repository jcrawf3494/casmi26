"""Matched numeric encoders and candidate-aware compact/pretrained Qwen scorers."""
import torch
from torch import nn
from torch.nn import functional as F


class Peaks(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        self.register_buffer('waves', torch.logspace(-1.7,3.3,cfg['frequencies']))
        self.proj=nn.Linear(4+4*cfg['frequencies'],width)
        self.meta=nn.Linear(8,width)

    def forward(self,x,meta):
        phi=x[...,[0,2]].float().unsqueeze(-1)*2*torch.pi/self.waves
        raw=x.clone();raw[...,[0,2]]=raw[...,[0,2]]/1000
        return self.proj(torch.cat([raw,phi.sin().flatten(-2),phi.cos().flatten(-2)],-1))+self.meta(meta).unsqueeze(-2)


class CandidateModel(nn.Module):
    def __init__(self,cfg,kind,asset=None):
        super().__init__();self.cfg=cfg;self.kind=kind
        d=cfg['width'];self.peaks=Peaks(cfg,d)
        self.fp=nn.Linear(128,d);self.fp_pos=nn.Parameter(torch.randn(16,d)*.02)
        self.cls=nn.Parameter(torch.zeros(1,1,d));self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,1)
        self.structure=nn.Sequential(nn.Linear(2048,d*2),nn.GELU(),nn.Linear(d*2,d))
        if kind.startswith('pretrained'):
            from transformers import AutoModel,AutoTokenizer
            self.tokenizer=AutoTokenizer.from_pretrained(asset,local_files_only=True)
            dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
            self.llm=AutoModel.from_pretrained(asset,local_files_only=True,torch_dtype=dtype,
                attn_implementation='sdpa')
            for p in self.llm.parameters():p.requires_grad=False
            if kind=='pretrained_lora':
                from peft import LoraConfig,get_peft_model
                with torch.random.fork_rng(devices=[]):
                    self.llm=get_peft_model(self.llm,LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],
                        lora_dropout=cfg['dropout'],target_modules=['q_proj','v_proj']))
            self.llm.config.use_cache=False
            if cfg.get('gradient_checkpointing'):self.llm.gradient_checkpointing_enable()
            hidden=self.llm.config.hidden_size
            self.project=nn.Linear(d,hidden);self.readout=nn.Linear(hidden,1)
        elif kind.startswith('qwen_'):
            from transformers import Qwen3Config,Qwen3Model
            qc=Qwen3Config(vocab_size=8,hidden_size=d,intermediate_size=d*4,
                num_hidden_layers=cfg['layers'],num_attention_heads=cfg['heads'],
                num_key_value_heads=cfg['heads'],head_dim=d//cfg['heads'],use_cache=False,
                attention_dropout=cfg['dropout'])
            qc._attn_implementation='eager'
            self.encoder=Qwen3Model(qc)
        else:
            layer=nn.TransformerEncoderLayer(d,cfg['heads'],d*4,cfg['dropout'],
                batch_first=True,norm_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,cfg['layers'],enable_nested_tensor=False)

    def encode(self,tokens,mask):
        if self.kind.startswith('qwen_'):
            b,n=mask.shape
            allowed=mask[:,None,None,:].expand(b,1,n,n)
            if self.kind=='qwen_causal':
                allowed=allowed & torch.ones(n,n,device=tokens.device,dtype=torch.bool).tril()[None,None]
            additive=torch.zeros_like(allowed,dtype=tokens.dtype).masked_fill(~allowed,torch.finfo(tokens.dtype).min)
            return self.encoder(inputs_embeds=tokens,attention_mask=additive,use_cache=False).last_hidden_state
        return self.encoder(tokens,src_key_padding_mask=~mask)

    def forward(self,x,meta,fp,smiles=None):
        # x: candidate-batch x spectra x peaks x 4; candidate structures never use labels.
        b,s,p,_=x.shape;tokens=self.peaks(x,meta);mask=x[...,3]>0
        if self.kind.startswith('pretrained'):
            # Eight numerical tokens per measured spectrum; preserve CE/adduct metadata.
            count=self.cfg['prefix_tokens_per_spectrum'];step=(p+count-1)//count
            prefix=[];pm=[]
            for i in range(count):
                t=tokens[:,:,i*step:min((i+1)*step,p)];m=mask[:,:,i*step:min((i+1)*step,p)]
                prefix.append((t*m[...,None]).sum(2)/m.sum(2).clamp_min(1)[...,None]);pm.append(m.any(2))
            prefix=self.project(torch.stack(prefix,2).flatten(1,2))
            prefix_mask=torch.stack(pm,2).flatten(1,2)
            text=self.tokenizer(smiles,return_tensors='pt',padding=True,truncation=True,
                max_length=self.cfg['smiles_tokens']).to(x.device)
            embedding=self.llm.get_input_embeddings()(text.input_ids)
            # Final EOS sees all numerical and candidate-SMILES evidence even with causal attention.
            end_ids=torch.full((b,1),self.tokenizer.eos_token_id,device=x.device,dtype=torch.long)
            end=self.llm.get_input_embeddings()(end_ids)
            h=self.llm(inputs_embeds=torch.cat([prefix.to(embedding.dtype),embedding,end],1),
                attention_mask=torch.cat([prefix_mask,text.attention_mask.bool(),torch.ones(b,1,device=x.device,dtype=torch.bool)],1),
                use_cache=False).last_hidden_state[:,-1].float()
            return self.readout(h).squeeze(-1)
        tokens=tokens.flatten(1,2);mask=mask.flatten(1,2)
        if self.kind=='compact_cross':
            ft=self.fp(fp.reshape(b,16,128))+self.fp_pos
            tokens=torch.cat([self.cls.expand(b,-1,-1),tokens,ft],1)
            mask=torch.cat([torch.ones(b,1,device=x.device,dtype=torch.bool),mask,torch.ones(b,16,device=x.device,dtype=torch.bool)],1)
            return self.head(self.norm(self.encode(tokens,mask)[:,0])).squeeze(-1)
        h=self.encode(tokens,mask)
        z=F.normalize(self.norm((h*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]),dim=-1)
        c=F.normalize(self.structure(fp),dim=-1)
        return (z*c).sum(-1)/self.cfg['temperature']

    def trainable_state(self):
        names={n for n,p in self.named_parameters() if p.requires_grad}
        return {n:v for n,v in self.state_dict().items() if n in names or not self.kind.startswith('pretrained')}
