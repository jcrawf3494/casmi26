"""Random-init formula/fingerprint-conditioned autoregressive character-level SMILES decoder.

Training and calibration data are restricted to predeclared training-key partitions.
"""
from __future__ import annotations
import numpy as np
from .metric import smiles_to_inchikey14,dedupe_candidates
from .formula_model import parse_formula,to_formula,ELEMENTS

TOKENS=['<pad>','<bos>','<eos>','<unk>']+list('#%()+-./0123456789=@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]\\abcdefghijklmnopqrstuvwxyz')
STOI={s:i for i,s in enumerate(TOKENS)}
PAD,BOS,EOS,UNK=0,1,2,3


def encode_smiles(s,max_len):
    chars=[BOS]+[STOI.get(c,UNK) for c in str(s)[:max_len-2]]+[EOS]
    return np.array(chars+[PAD]*(max_len-len(chars)),dtype='int64')


def decode_tokens(tokens):
    return ''.join(TOKENS[int(i)] for i in tokens if int(i)>UNK and int(i)<len(TOKENS))


def randomized_smiles(smiles,seed):
    """Representation augmentation; still one optimization example per molecule/epoch."""
    from rdkit import Chem,rdBase
    mol=Chem.MolFromSmiles(str(smiles))
    if mol is None:return None
    if hasattr(rdBase,'SeedRandomNumberGenerator'):rdBase.SeedRandomNumberGenerator(int(seed))
    return Chem.MolToSmiles(mol,canonical=False,doRandom=True,isomericSmiles=False)


def realistic_corruption(bits,fp_rate,fn_rate,rng):
    bits=np.asarray(bits,dtype='float32').copy()
    fp=np.asarray(fp_rate,dtype=float);fn=np.asarray(fn_rate,dtype=float)
    draw=rng.random(len(bits))
    bits[(bits==0)&(draw<fp)]=1
    bits[(bits==1)&(draw<fn)]=0
    return bits


def error_profile(truth,pred):
    """Use OOF fingerprint predictions exclusively from permitted TRAIN partition."""
    truth=np.asarray(truth,dtype=float);pred=np.asarray(pred,dtype=float)
    if truth.shape!=pred.shape or truth.ndim!=2:raise ValueError('aligned matrices required')
    hard=pred>.5
    fp=np.sum((truth==0)&hard,axis=0)/np.maximum((truth==0).sum(0),1)
    fn=np.sum((truth==1)&~hard,axis=0)/np.maximum((truth==1).sum(0),1)
    return fp.clip(0,.95).astype('float32'),fn.clip(0,.95).astype('float32')


def torch_decoder(cfg):
    import torch
    from torch import nn
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed=nn.Embedding(len(TOKENS),cfg['embed'],padding_idx=PAD)
            self.cond=nn.Linear(cfg['fp_bits']+len(ELEMENTS),cfg['hidden'])
            self.gru=nn.GRU(cfg['embed']+cfg['hidden'],cfg['hidden'],num_layers=cfg['layers'],batch_first=True)
            self.head=nn.Linear(cfg['hidden'],len(TOKENS))
        def forward(self,tokens,fp,formula):
            h=torch.tanh(self.cond(torch.cat([fp,formula],dim=-1)))
            x=self.embed(tokens)
            c=h[:,None,:].expand(-1,x.shape[1],-1)
            y,_=self.gru(torch.cat([x,c],dim=-1),h[None].expand(cfg['layers'],-1,-1).contiguous())
            return self.head(y)
        @torch.no_grad()
        def propose(self,fp,formula,beam_width,max_len,temperature):
            """Capped deterministic beam; no oracle answer or true formula inserted."""
            import torch.nn.functional as F
            beams=[([BOS],0.,False)]
            for _ in range(max_len-1):
                candidates=[]
                for toks,score,done in beams:
                    if done:
                        candidates.append((toks,score,True));continue
                    seq=torch.tensor([toks],device=fp.device)
                    logits=self(seq,fp,formula)[0,-1]/temperature
                    vals,ids=torch.topk(F.log_softmax(logits,dim=-1),min(beam_width,len(TOKENS)))
                    candidates.extend([(toks+[int(i)],score+float(v),int(i)==EOS)
                                       for i,v in zip(ids,vals) if int(i) not in (PAD,BOS,UNK)])
                if not candidates:break
                beams=sorted(candidates,key=lambda z:(-z[1],z[0]))[:beam_width]
                if all(b[2] for b in beams):break
            return [(decode_tokens(t),s) for t,s,_ in beams]
    return Decoder()


def proposals_by_formula(decoder,fp,hypotheses,cfg,device):
    """Return structurally valid, formula-consistent ranked proposals with no truth access."""
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    out={}
    f=torch.tensor(np.asarray(fp,dtype='float32')[None],device=device)
    for hyp in hypotheses[:cfg['n_formulas']]:
        target=str(hyp['formula']);comp=parse_formula(target)
        if comp is None:continue
        z=torch.tensor((comp/np.array([60,130,15,40,8,6,10,8,4]))[None],dtype=torch.float32,device=device)
        for s,score in decoder.propose(f,z,cfg['beam'],cfg['max_len'],cfg['temperature']):
            mol=Chem.MolFromSmiles(s) if s else None
            if mol is None:continue
            observed=parse_formula(rdMolDescriptors.CalcMolFormula(mol))
            if observed is None or not np.array_equal(observed,comp):continue
            k=smiles_to_inchikey14(s)
            if k is None:continue
            # Compare formula priors with a length-normalized sequence score rather than
            # letting long SMILES accumulate an arbitrarily large negative log-likelihood.
            val=float(score)/max(len(s),1)+float(hyp['score'])
            if k not in out or val>out[k][1]:out[k]=(s,val)
    return sorted(out.values(),key=lambda t:(-t[1],t[0]))[:cfg['proposal_cap']]


def evaluate_proposals(candidates,truth):
    from rdkit import Chem
    valid=[s for s,_ in candidates if Chem.MolFromSmiles(s) is not None]
    unique=dedupe_candidates(valid,max_n=len(valid)) if valid else []
    truth_key=smiles_to_inchikey14(truth)
    hit=any(smiles_to_inchikey14(s)==truth_key for s in unique)
    return dict(proposed=len(candidates),valid=len(valid)/max(len(candidates),1),
                unique=len(unique),proposal_hit=bool(hit))
