"""Random-init formula/fingerprint-conditioned autoregressive character-level SMILES decoder.

Training and calibration data are restricted to predeclared training-key partitions.
"""
from __future__ import annotations
import numpy as np
import re
from .metric import smiles_to_inchikey14,dedupe_candidates
from .formula_model import parse_formula,to_formula,ELEMENTS

TOKENS=['<pad>','<bos>','<eos>','<unk>']+list('#%()+-./0123456789=@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]\\abcdefghijklmnopqrstuvwxyz')
STOI={s:i for i,s in enumerate(TOKENS)}
PAD,BOS,EOS,UNK=0,1,2,3


def encode_smiles(s,max_len):
    if len(str(s))>max_len-2:raise ValueError('SMILES exceeds max_len; never train on truncated structures')
    if any(c not in STOI for c in str(s)):raise ValueError('unsupported SMILES character')
    chars=[BOS]+[STOI[c] for c in str(s)]+[EOS]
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
    original=np.asarray(bits,dtype='float32');bits=original.copy()
    fp=np.asarray(fp_rate,dtype=float);fn=np.asarray(fn_rate,dtype=float)
    draw=rng.random(len(bits))
    bits[(original==0)&(draw<fp)]=1
    bits[(original==1)&(draw<fn)]=0
    return bits


def soft_error_profile(truth, probabilities, quantiles=33):
    """Empirical per-bit probability distributions, conditioned on the true bit.

    Fit only to train-fold OOF predictions. Sampling this approximation keeps
    continuous probabilities at train and inference; it does not model joint errors.
    """
    y=np.asarray(truth);p=np.asarray(probabilities)
    if y.shape!=p.shape or y.ndim!=2:raise ValueError('aligned OOF matrices required')
    profile=np.empty((2,y.shape[1],quantiles),dtype=np.float32)
    q=np.linspace(0,1,quantiles)
    for bit in range(y.shape[1]):
        for label in (0,1):
            values=p[y[:,bit]==label,bit]
            profile[label,bit]=np.quantile(values,q) if len(values) else float(label)
    return profile


def sample_soft_fingerprint(bits,profile,rng):
    bits = np.asarray(bits, dtype=int)
    positions = np.arange(len(bits))
    last = profile.shape[-1] - 1
    u = rng.random(len(bits)) * last
    lo = u.astype(int)
    hi = np.minimum(lo + 1, last)
    return (profile[bits, positions, lo] * (1 - (u - lo)) +
            profile[bits, positions, hi] * (u - lo)).astype('float32')


def formula_prefix_allowed(text, target):
    """Conservative heavy-atom budget for character prefixes; EOS is checked by RDKit.

    A trailing C/B may become Cl/Br, so defer that atom until the next character.
    Explicit bracket H and implicit H are checked only on completed molecules.
    """
    if text.count(']')>text.count('[') or text.count(')')>text.count('('):return False
    if text.count('[')-text.count(']')>1:return False
    # Remove unfinished bracket (e.g. '[N' can still become '[Na+]').
    open_bracket=text.rfind('[')>text.rfind(']')
    complete=text[:text.rfind('[')] if open_bracket else text
    pending=complete[-1:] if not open_bracket and complete[-1:] in ('C','B') else ''
    if pending:complete=complete[:-1]
    atoms=re.findall(r'\[[^\]]+\]|Cl|Br|[A-Z]|[cnospb]',complete)
    counts=np.zeros(len(ELEMENTS),dtype=int)
    for atom in atoms:
        if atom.startswith('['):
            match=re.match(r'\[\d*([A-Z][a-z]?|[cnospb])',atom)
            if not match:return False
            atom=match.group(1)
        atom=atom.capitalize()
        if atom not in ELEMENTS:return False
        if atom!='H':counts[ELEMENTS.index(atom)]+=1
    if np.any(counts>target):return False
    if pending:
        choices=('C','Cl') if pending=='C' else ('Br',)
        if not any(counts[ELEMENTS.index(e)]<target[ELEMENTS.index(e)] for e in choices):return False
    return True


def formula_matches(smiles, counts):
    return completion_status(smiles,counts)[1]


def completion_status(smiles,counts):
    from rdkit import Chem
    from rdkit import rdBase
    from rdkit.Chem import rdMolDescriptors
    with rdBase.BlockLogs():mol=Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:return False,False
    observed=parse_formula(rdMolDescriptors.CalcMolFormula(mol))
    return True,observed is not None and np.array_equal(observed,counts)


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
        def propose(self,fp,formula,beam_width,max_len,temperature,counts=None):
            """Batched beam with heavy-atom budgets and formula-valid EOS.

            Finished sequences are kept separately, so short completions cannot
            occupy every live slot. Unfinished max-length strings are never emitted.
            """
            import torch.nn.functional as F
            beams=[([BOS],0.)];finished=[]
            self.proposal_diagnostics=dict(eos_attempts=0,parseable_eos=0,formula_eos=0)
            for _ in range(max_len-1):
                if not beams:break
                seq=torch.tensor([t for t,_ in beams],device=fp.device)
                logits=self(seq,fp.expand(len(beams),-1),formula.expand(len(beams),-1))[:,-1]/temperature
                score=F.log_softmax(logits,dim=-1).cpu().numpy()
                score+=np.array([v for _,v in beams])[:,None]
                score[:,[PAD,BOS,UNK]]=-np.inf
                live=[]
                # Equal-length live sequences can be ordered by raw log probability.
                for ix in np.argsort(-score.ravel(),kind='stable'):
                    row,token=divmod(int(ix),len(TOKENS));value=float(score[row,token])
                    if not np.isfinite(value):break
                    toks=beams[row][0]+[token];text=decode_tokens(toks)
                    if token==EOS:
                        parsed,matched=completion_status(text,counts) if counts is not None else (True,True)
                        self.proposal_diagnostics['eos_attempts']+=1
                        self.proposal_diagnostics['parseable_eos']+=int(parsed)
                        self.proposal_diagnostics['formula_eos']+=int(matched)
                        if matched:finished.append((text,value))
                    elif counts is None or formula_prefix_allowed(text,counts):
                        live.append((toks,value))
                    if len(live)>=beam_width:break
                beams=live
            return sorted(finished,key=lambda x:(-x[1]/max(len(x[0]),1),x[0]))[:beam_width]
    return Decoder()


def proposals_by_formula(decoder,fp,hypotheses,cfg,device,return_diagnostics=False):
    """Return structurally valid, formula-consistent ranked proposals with no truth access."""
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    out={};raw_count=0;valid_count=0;formula_count=0
    search_stats=dict(eos_attempts=0,parseable_eos=0,formula_eos=0)
    f=torch.tensor(np.asarray(fp,dtype='float32')[None],device=device)
    for hyp in hypotheses[:cfg['n_formulas']]:
        target=str(hyp['formula']);comp=parse_formula(target)
        if comp is None:continue
        z=torch.tensor((comp/np.array([60,130,15,40,8,6,10,8,4]))[None],dtype=torch.float32,device=device)
        for s,score in decoder.propose(f,z,cfg['beam'],cfg['max_len'],cfg['temperature'],counts=comp):
            raw_count+=1
            mol=Chem.MolFromSmiles(s) if s else None
            if mol is None:continue
            valid_count+=1
            observed=parse_formula(rdMolDescriptors.CalcMolFormula(mol))
            if observed is None or not np.array_equal(observed,comp):continue
            formula_count+=1
            k=smiles_to_inchikey14(s)
            if k is None:continue
            # Compare formula priors with a length-normalized sequence score rather than
            # letting long SMILES accumulate an arbitrarily large negative log-likelihood.
            val=float(score)/max(len(s),1)+float(hyp['score'])
            if k not in out or val>out[k][1]:out[k]=(s,val)
        for key in search_stats:search_stats[key]+=decoder.proposal_diagnostics[key]
    result=sorted(out.values(),key=lambda t:(-t[1],t[0]))[:cfg['proposal_cap']]
    diagnostic=dict(returned_sequences=raw_count,parseable_sequences=valid_count,
                    formula_consistent_sequences=formula_count,unique_before_cap=len(out),
                    nonempty=bool(result),max_returned_sequences=cfg['beam']*min(len(hypotheses),cfg['n_formulas']),
                    **search_stats)
    return (result,diagnostic) if return_diagnostics else result


def evaluate_proposals(candidates,truth):
    from rdkit import Chem
    valid=[s for s,_ in candidates if Chem.MolFromSmiles(s) is not None]
    unique=dedupe_candidates(valid,max_n=len(valid)) if valid else []
    truth_key=smiles_to_inchikey14(truth)
    hit=any(smiles_to_inchikey14(s)==truth_key for s in unique)
    return dict(proposed=len(candidates),valid=len(valid)/max(len(candidates),1),
                unique=len(unique),proposal_hit=bool(hit))


def prepare_records(groups,cfg,progress=lambda x:x):
    """Reject unsupported/overlong labels explicitly instead of truncating SMILES."""
    from . import ownweights as ow
    records=[];excluded=dict(formula=0,fingerprint=0,length_or_tokens=0)
    for key,g in progress(groups):
        smiles=str(g.iloc[0].normalized_smiles)
        comp=parse_formula(g.iloc[0].molecular_formula)
        if comp is None:excluded['formula']+=1;continue
        fp=ow.fingerprint(smiles,cfg['fp_bits'],cfg['radius'])
        if fp is None:excluded['fingerprint']+=1;continue
        try:encode_smiles(smiles,cfg['max_len'])
        except ValueError:excluded['length_or_tokens']+=1;continue
        records.append(dict(key=key,smiles=smiles,fp=fp,formula=comp.astype('float32')))
    return records,excluded


FORMULA_SCALE=np.array([60,130,15,40,8,6,10,8,4],dtype=np.float32)


def decoder_batch(records,cfg,device,profile=None,rng=None,predicted=None):
    import torch
    smiles=[];fps=[]
    for row in records:
        s=row['smiles']
        if rng is not None:
            augmented=randomized_smiles(s,int(rng.integers(2**30)))
            if augmented and len(augmented)<=cfg['max_len']-2:s=augmented
        smiles.append(encode_smiles(s,cfg['max_len']))
        if predicted is not None:f=predicted[row['key']]
        elif profile is not None and rng.random()>=cfg['clean_fraction']:
            f=sample_soft_fingerprint(row['fp'],profile,rng)
        else:f=row['fp']
        fps.append(f)
    tokens=torch.tensor(np.stack(smiles),device=device)
    # Trim batch padding, keeping EOS; max_len is a safety bound, not work per step.
    length=max(int((t!=PAD).sum()) for t in smiles);tokens=tokens[:,:length]
    fp=torch.tensor(np.stack(fps),device=device,dtype=torch.float32)
    formula=torch.tensor(np.stack([r['formula'] for r in records])/FORMULA_SCALE,device=device)
    return tokens,fp,formula


def validation_loss(model,records,predictions,cfg,device):
    """Fixed held-out canonical strings, equal clean/predicted objectives."""
    import torch
    model.eval();total=0.;tokens_seen=0
    with torch.no_grad():
        for off in range(0,len(records),cfg['batch_size']):
            batch=records[off:off+cfg['batch_size']]
            for pred in (None,predictions):
                tok,fp,formula=decoder_batch(batch,cfg,device,predicted=pred)
                logits=model(tok[:,:-1],fp,formula)
                total+=float(torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),
                    tok[:,1:].reshape(-1),ignore_index=PAD,reduction='sum').item())
                tokens_seen+=int((tok[:,1:]!=PAD).sum())
    return total/max(tokens_seen,1)


def fit_decoder(records,calibration,cal_predictions,profile,cfg,out,device,progress=lambda x:x):
    """Own decoder selected by fold-4 validation, with durable epoch checkpoints."""
    import torch,time,os
    import pandas as pd
    from pathlib import Path
    from . import ownweights as ow
    if not records or not calibration:raise ValueError('training and calibration records required')
    if {r['key'] for r in records}&{r['key'] for r in calibration}:raise ValueError('decoder split overlap')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model=torch_decoder(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(cfg['seed']);last=out/'decoder_last.ckpt';best=out/'decoder_best.ckpt'
    start=0;best_loss=float('inf');log=[]
    if last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        if state['config']!=cfg:raise ValueError('decoder checkpoint configuration mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        ow.restore_rng(torch,rng,state['rng']);start=state['epoch']+1;best_loss=state['best_loss']
        if (out/'train_log.csv').exists():log=pd.read_csv(out/'train_log.csv').to_dict('records')
    def save(epoch):
        ow.atomic_torch(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
            config=cfg,epoch=epoch,best_loss=best_loss,rng=ow.rng_state(torch,rng)),last)
    for epoch in progress(range(start,cfg['epochs'])):
        model.train();order=rng.permutation(len(records));losses=[];since=time.monotonic()
        for off in progress(range(0,len(order),cfg['batch_size'])):
            batch=[records[int(i)] for i in order[off:off+cfg['batch_size']]]
            tok,fp,formula=decoder_batch(batch,cfg,device,profile,rng)
            logits=model(tok[:,:-1],fp,formula)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),
                                                   tok[:,1:].reshape(-1),ignore_index=PAD)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad']);optimizer.step()
            losses.append(float(loss.item()))
            if time.monotonic()-since>=cfg['checkpoint_seconds']:save(epoch-1);since=time.monotonic()
        val=validation_loss(model,calibration,cal_predictions,cfg,device)
        if val<best_loss:
            best_loss=val;ow.atomic_torch(dict(model=model.state_dict(),config=cfg,epoch=epoch,validation_loss=val),best)
        save(epoch)
        log.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=val,examples=len(records)))
        tmp=out/'train_log.tmp.csv';pd.DataFrame(log).to_csv(tmp,index=False);os.replace(tmp,out/'train_log.csv')
        print(f'decoder epoch {epoch+1}: train={np.mean(losses):.4f}, validation={val:.4f}, best={best_loss:.4f}')
    return best
