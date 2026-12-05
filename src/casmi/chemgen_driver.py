"""Offline subprocess adapters for the published FRIGID and MS-GPT decoders."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import frigid_driver


class Frigid:
    def __init__(self, settings, device):
        from dlm.sampler import Sampler
        from mist.models.checkpoint import load_mist_checkpoint

        self.settings = settings
        self.device = str(device)
        self.encoder = load_mist_checkpoint(settings["mist_checkpoint"], device=self.device)
        self.encoder.eval()
        self.decoder = Sampler(settings["dlm_checkpoint"])

    @torch.inference_mode()
    def generate(self, job):
        from dlm.utils.benchmark_utils import (
            binarize_fingerprint, generate_with_formula_filter, normalize_formula,
        )

        cfg = self.settings
        formula = normalize_formula(job["formula"])
        fps, views = frigid_driver._fingerprints(
            np, torch, self.encoder, job, formula, Path(cfg["work"]), cfg, self.device, binarize_fingerprint,
        )
        if not fps:
            return [], views
        result = generate_with_formula_filter(
            sampler=self.decoder, fingerprint_array=fps[0], target_formula=formula, target_smiles=None,
            n_required=cfg["n_required"], max_attempts=cfg["max_attempts"], batch_size=cfg["batch_size"],
            softmax_temp=cfg["softmax_temp"], randomness=cfg["randomness"],
            fp_radius=cfg["fp_radius"], fp_bits=cfg["fp_bits"],
        )
        return list(result[0]), views


class MSGPT:
    def __init__(self, settings, device):
        from omegaconf import OmegaConf
        from ms_gpt.data.mlm_pretraining_dataset import load_molecule_tokenizer
        from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel, normalize_mlm_checkpoint_state_dict
        from ms_gpt.models.mist_official_encoder import MIST

        self.settings = settings
        self.device = device
        self.config = OmegaConf.load(settings["ms_gpt_config"])
        self.tokenizer = load_molecule_tokenizer(settings["tokenizer"])
        self.encoder = MIST(settings["mist_checkpoint"]).to(device).eval()
        self.decoder = ConditionalMoleculeLanguageModel.from_config(self.config, len(self.tokenizer), dropout=0.0)
        state = torch.load(settings["decoder_checkpoint"], map_location="cpu", weights_only=True)
        self.decoder.load_state_dict(normalize_mlm_checkpoint_state_dict(state), strict=True)
        self.decoder = self.decoder.to(device).eval()

    @torch.inference_mode()
    def generate(self, job):
        import safe
        from mist.utils.spectra_utils import get_output_dict
        from ms_gpt.data.mist_inputs import prepare_mist_batch
        from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec
        from ms_gpt.data.posterior_queries import construct_queries

        cfg, device = self.settings, self.device
        formula = job["formula"]
        records = []
        for i, spectrum in enumerate(job["spectra"]):
            peaks = np.column_stack((spectrum["mz"], spectrum["inten"]))
            annotated = get_output_dict(f"s{i}", peaks, formula, "ppm", cfg["mass_ppm"], spectrum["ion"])
            table = annotated.get("output_tbl")
            if table and table["formula"]:
                records.append({"formula": formula, "adduct": spectrum["ion"],
                                "peak_formula": {"formula": table["formula"], "inten": table["ms2_inten"]}})
        if not records:
            return [], 0
        batch = prepare_mist_batch(records, max_peaks=cfg["max_peaks"], device=device)
        posterior = self.encoder.predict(batch).mean(0).float().cpu().numpy()
        queries = construct_queries(
            "density_calibrated_band", posterior, num_queries=cfg["queries"],
            threshold_low=cfg["threshold_low"], threshold_high=cfg["threshold_high"],
        )
        compositions = np.repeat(formula_str_to_vec(formula)[None, :], len(queries), axis=0)
        eos = self.tokenizer.eos_token_id
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            sequences = self.decoder.generate(
                fingerprint=torch.tensor(queries, dtype=torch.float32, device=device),
                formula_vec=torch.tensor(compositions, dtype=torch.float32, device=device),
                max_len=self.config.model.max_seq_len, temperature=cfg["softmax_temp"], top_k=cfg["top_k"],
                top_p=cfg["top_p"], bos_token_id=self.tokenizer.bos_token_id, eos_token_id=eos,
                num_samples=cfg["samples_per_query"],
            )
        structures = []
        for ids in sequences.cpu().tolist():
            if eos in ids:
                ids = ids[:ids.index(eos)]
            notation = self.tokenizer.decode(ids, skip_special_tokens=True)
            smiles = safe.decode(notation, ignore_errors=True)
            if isinstance(smiles, str) and smiles:
                structures.append(smiles)
        return structures, len(records)


def main(mode, settings_path):
    from rdkit import rdBase

    cfg = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected RDKit 2026.03.3, found {rdBase.rdkitVersion}")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "probe":
        from dlm.sampler import Sampler
        from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel
        from ms_gpt.models.mist_official_encoder import MIST
        from mist.utils.spectra_utils import get_output_dict
        print("Offline generator imports verified", flush=True)
        return
    model = {"frigid": Frigid, "ms_gpt": MSGPT}[mode](cfg, device)
    jobs = [json.loads(line) for line in Path(cfg["jobs"]).read_text(encoding="utf-8").splitlines() if line]
    with Path(cfg["output"]).open("w", encoding="utf-8") as output:
        for i, job in enumerate(jobs, 1):
            smiles, views = model.generate(job)
            output.write(json.dumps({"molecule_id": job["molecule_id"], "formula": job["formula"],
                                     "smiles": smiles, "views": views}) + "\n")
            output.flush()
            print(f"{mode} {i}/{len(jobs)} {job['molecule_id']} {job['formula']} · {len(smiles)} proposals", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
