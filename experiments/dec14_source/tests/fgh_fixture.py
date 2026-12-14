"""Run only inside a temporary copy of the embedded worker."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model
from casmi import fgh_rank as ranker, fgh_run as engine, sprint_data as sd
from casmi import formula_model as fm
from casmi.sprint_models import Ranker
from casmi.edit_pilot import LiveJudge, MODELS
from casmi.qwen_generator import Generator

torch.set_num_threads(2)
torch.manual_seed(42)
rng=np.random.default_rng(42)


class Tokenizer:
    eos_token_id=1
    pad_token_id=0

    def __call__(self,strings,**kwargs):
        from types import SimpleNamespace
        if isinstance(strings,str):
            return SimpleNamespace(input_ids=[2+ord(c)%60 for c in strings])
        return SimpleNamespace(input_ids=[[2+ord(c)%60 for c in s] for s in strings])

    def batch_decode(self,items,**kwargs):
        # Deliberately force one new isomer to exercise admission and deduplication.
        return ["CCCOCCC"]*len(items)


base=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
    num_attention_heads=2,num_key_value_heads=2,head_dim=8,num_hidden_layers=1,
    max_position_embeddings=256,bos_token_id=2,eos_token_id=1,pad_token_id=0))
base=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj"],task_type="CAUSAL_LM"))
gen=Generator(base,Tokenizer(),dict(prefix_tokens=2,prefix_hidden=8,temperature=.8,top_p=.9,max_new_tokens=3),"cpu")
gen.base.eval()
gen.prefix.eval()
items=[(rng.random(2048,dtype=np.float32),"C6H14O",None,s) for s in ["CCCCCCO","CC(C)CCCO","C"]]
assert np.allclose(ranker.token_logp(gen,items),[-gen.loss([item]).item() for item in items],atol=1e-5)
print("Likelihood matches target-only loss for three unequal lengths")
pool=Path("pool")
pool.mkdir()
structures=["C"*i for i in range(1,37)]+["CCCCCCO","CC(C)CCCO","CCC(O)CCC"]
values=sorted([sd.chemistry(s) for s in structures],key=lambda x:x[2])
pd.DataFrame([v[:4] for v in values],columns=["key","smiles","mass","formula"]).to_parquet(pool/"pool.parquet")
np.save(pool/"fingerprints.npy",np.stack([v[-1] for v in values]))
for name in MODELS:
    folder=Path("judge")/name
    folder.mkdir(parents=True)
    settings=dict(width=16,heads=2,layers=1,dropout=0.,max_peaks=16,min_peaks=2,
                  frequencies=4,min_wavelength=.1,max_wavelength=100.,temperature=.07,
                  backbone=name.split("_")[0],spectrum_batch=4)
    model=Ranker(settings,settings["backbone"])
    torch.save(model.state_dict(),folder/"best.pt")
    (folder/"config.json").write_text(json.dumps(settings))
mass=sd.chemistry("CCCCCCO")[2]
df=pd.DataFrame([dict(molecule_id="m_01",precursor_mz=mass+1.007276466812,adduct="[M+H]+",
                      ionization_mode="positive",instrument_type="timsTOF",collision_energy_ev=[ce],
                      ms2_mzs=[37.,44.,55.,58.,67.,70.,73.,80.],ms2_normalized_intensities=[1.]*8)
                 for ce in (10.,30.)])
df.assign(normalized_smiles="CCCCCCO").to_parquet("train.parquet")
cfg=json.load(open("207.json"))
refs=ranker.references("train.parquet",{"m_01":df},cfg)
assert refs["m_01"]["CCCCCCO"]>.99
judge=LiveJudge(Path("."),df,"cpu",32)
fcfg=dict(formula_ppm=10.,tims_precursor_offset_mda={"positive":0.,"negative":0.},
          max_nodes=3000,formula_infer_candidates=50,formula_top_k=3,max_peaks=80,
          min_loss_da=3.,max_loss_da=130.,null_offset_da=.2,loss_tol_da=.005,
          max_loss_matches=8,element_bounds=dict(C=10,H=30,O=4,N=2,S=0,P=0,Cl=0,Br=0,F=0))
formula=fm.scorer_model(8,fm.feature_width()).eval()
pc=Path("proposals")
pc.mkdir()
k=engine.key("CCOCCCC")
(pc/"m_01.json").write_text(json.dumps(dict(centers=[mass],pubchem=[[dict(key=k,prob=.6)]],structures={k:"CCOCCCC"})))
for i in (207,208,209):
    cfg=json.load(open(f"{i}.json"))
    cfg.update(deadline=time.monotonic()+300,reserve_seconds=0,draws=[2,2,2])
    output=Path(str(i))
    output.mkdir()
    stats=engine.run(cfg,judge,gen,formula,fcfg,df,refs if i!=209 else {},pc,output)
    row=json.loads((output/"evidence.jsonl").read_text())
    assert len(set(row["after"]))==25
    assert stats["scored_duels"]==(i!=208)
    assert stats["protected"]==(i!=209)
    assert stats["novel"]==(i!=207)
    if i==209:
        assert row["decision"]["duels"][1]["fragment"]
print("All three arms passed the reduced CPU run")
