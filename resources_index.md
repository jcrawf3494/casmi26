# resources_index.md — Literature & Resource Index (CASMI 2026)
> **Purpose and limits (rules.md §9): these are IDEA FUEL, not law.** Nothing in any paper
> here is a rule or required practice of this project. Consult this index mainly when we
> hit a dead end — a plateaued metric, an exhausted approach, a blocked idea — and mine it
> for candidate ideas. Anything adopted from a paper enters through the front door:
> new `ideas.md` entry (source cited) → eligibility check (rules.md §5) for any
> code/weights/data → experiment with hypothesis. Published numbers do NOT transfer to our
> data; a paper's SOTA is a hypothesis to test, not a result we own.

**Legend:** `[PDF]` direct PDF link (auto-downloaded by the script below) · `[link]` webpage
· `[cite]` citation only — search by title. **⚠ NIST** = the published models/benchmarks use
NIST20; the *ideas* are usable but pretrained weights from these papers are presumed
**banned** (rules.md §5.4) unless provenance proves otherwise.

| ✓ | Have PDF? | ID |
|---|-----------|-----|
| fill after running the downloader | | |

---

## 1. Competition & meta
- `[link]` **Kaggle competition page** — https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview
- `[link]` **Enveda launch announcement** — https://www.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify
- `[link]` **NVIDIA: Winning a Kaggle competition with generative-AI-assisted coding** — https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/ — workflow inspiration, matches our Claude Code setup.

## 2. Benchmark & surveys (problem framing — read first when lost)
- `[PDF]` **MassSpecGym: A benchmark for the discovery and identification of molecules** (Bushuiev et al., NeurIPS 2024) — https://arxiv.org/pdf/2410.23326 · code: https://github.com/pluskal-lab/MassSpecGym — the field's standard for exactly our three sub-tasks (de novo, retrieval, simulation); calibrates expectations (retrieval hit@1 ~14.6%, de novo near zero at top-1).
- `[link]` **Survey: De Novo Structure Prediction from Tandem Mass Spectra — Algorithms, Benchmarks, and Limitations** (2026) — https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/ (also https://www.mdpi.com/1420-3049/31/5/769) — current taxonomy of every method family; fastest map of the landscape.

## 3. Spectral similarity & library matching → Layer A
- `[cite]` **Spectral entropy similarity** — Li et al., "Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification", Nature Methods 2021 — basis for idea_003.
- `[link]` **matchms** — https://github.com/matchms/matchms — Apache-2.0; cleaning, curation, modified cosine and friends.
- `[cite]` **Spec2Vec** (Huber et al., PLoS Comput Biol 2021) and **MS2DeepScore** (Huber et al., J Cheminformatics 2021) — learned spectral similarity; potential Layer A upgrades. Verify weight licenses before use.

## 4. Spectrum encoders, fingerprints & retrieval → Layer B
- `[cite]` **MIST** — Goldman et al., "Annotating metabolite mass spectra with domain-inspired chemical formula transformers", Nature Machine Intelligence 2023 — the peak-set transformer with neutral-loss modeling; the encoder design most later work reuses (basis for idea_008).
- `[cite]` **CSI:FingerID** — Dührkop et al., PNAS 2015 — the original fingerprint-prediction + database-ranking paradigm. Paradigm: yes. Software: see SIRIUS warning (idea_013).
- `[PDF]` **One Small Step with Fingerprints…** (2025) — https://arxiv.org/pdf/2508.04180 — MIST encoder + pretrained fingerprint→SMILES decoder as a simple, strong two-stage pipeline; very buildable.

## 5. Formula inference (feeds Layer B candidate generation)
- `[cite]` **MIST-CF** — Goldman et al., J Chem Inf Model 2023 — learned formula annotation without fragmentation trees (idea_007).
- `[cite]` **SIRIUS 4** — Dührkop et al., Nature Methods 2019 — the reference rule-based formula/tree approach. ⚠ License restricts commercial use + needs internet: ideas only (see ideas.md idea_013).

## 6. De novo generation → Layer C
- `[PDF]` **DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra** (Bohde et al., 2025) — https://arxiv.org/pdf/2502.09571 — formula-constrained discrete graph diffusion; decoder pretrained on 2.8M fingerprint–structure pairs; current open SOTA (idea_011).
- `[PDF]` **FlowMS: Flow Matching for De Novo Structure Elucidation** (2026) — https://arxiv.org/pdf/2603.18397 — discrete flow matching alternative to diffusion, same MIST-encoder recipe.
- `[PDF]` **MARLIN: De Novo Elucidation without a Ground-Truth Formula** (2026) — https://arxiv.org/pdf/2607.04774 — relevant because our formulas are inferred, not given.
- `[PDF]` **MS-GPT: Spectrum-Induced Posterior Querying of a Molecule-Language Model** (2026) — https://arxiv.org/pdf/2607.23607 — LM-based angle; its references are a goldmine of 2025–26 methods.
- `[link]` **MSNovelist: de novo structure generation from mass spectra** (Stravs et al., Nature Methods 2022) — https://link.springer.com/article/10.1038/s41592-022-01486-3 (open: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9262714/) — fingerprint → RNN decoder; 26% correct on CASMI 2016; depends on CSI:FingerID fingerprints (see §5 warning).
- `[cite]` Citation-only leads from the above papers' reference lists (search arXiv by ID/title): MS-BART (Han 2025) · FRIGID, arXiv:2604.16648 · flow-matching elucidation, arXiv:2602.19912 · MSAnchor (AAAI 2026) · iterative-optimization elucidation, arXiv:2602.07709 · test-time-tuned LMs, arXiv:2510.23746 · MADGEN.

## 7. Forward spectrum simulation & candidate reranking (orthogonal signal, idea_012)
- `[PDF]` **SCARF: Prefix-Tree Decoding for Predicting Mass Spectra from Molecules** (Goldman et al., NeurIPS 2023) — https://arxiv.org/pdf/2303.06470 — formula-level forward prediction. ⚠ NIST benchmarks.
- `[PDF]` **ICEBERG v1** (Goldman et al., 2023/24) — https://arxiv.org/abs/2304.13136 · code: https://github.com/samgoldman97/ms-pred — fragment-level forward prediction. ⚠ NIST.
- `[PDF]` **ICEBERG (improved): Neural Spectral Prediction for Structure Elucidation** (2025) — https://www.biorxiv.org/content/10.1101/2025.05.28.656653.full.pdf — the elucidation-by-reranking workflow we'd imitate: rank candidates by predicted-vs-observed spectrum similarity. ⚠ Headline numbers are on NIST'20; any weights trained on NIST are banned for us — retrain on eligible data if we go this way.
- `[PDF]` **FraGNNet: Deep Probabilistic Tandem Spectrum Prediction** (2024) — https://arxiv.org/pdf/2404.02360 — ⚠ NIST20 training.

## 8. Self-supervised pretraining & data resources
- `[cite]` **DreaMS** — Bushuiev et al., "Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS", Nature Biotechnology 2025 — pretrained spectrum embeddings (idea_010; license check pending).
- `[link]` **GeMS corpus + DreaMS artifacts** — https://zenodo.org/records/10997887
- `[link]` **MassIVE** (unannotated spectra at repository scale) — https://massive.ucsd.edu/
- `[link]` **FragHub** (harmonised open libraries; overlaps train.parquet) — https://github.com/eMetaboHUB/FragHub

## 9. Tools & databases (eligibility-safe defaults per rules.md §5)
- RDKit (BSD, pin 2026.03.3) · PubChem (public domain) · COCONUT natural-products DB (open; verify current terms at first download) · GNPS (CC0) · MassBank (CC BY) · MoNA.

---

## Downloader — builds resources.zip (run in any Colab cell; CPU is fine)
Downloads every `[PDF]` entry above into `DRIVE_ROOT/resources/`, zips them, and prints a
manifest to paste into the checklist table at the top. `[link]`/`[cite]` entries are
portal pages or paywalled — save those manually if wanted.

```python
import urllib.request, zipfile, pathlib
DEST = pathlib.Path('/content/drive/MyDrive/casmi26/resources'); DEST.mkdir(parents=True, exist_ok=True)
PDFS = {
  'massspecgym_2024.pdf':        'https://arxiv.org/pdf/2410.23326',
  'diffms_2025.pdf':             'https://arxiv.org/pdf/2502.09571',
  'flowms_2026.pdf':             'https://arxiv.org/pdf/2603.18397',
  'marlin_2026.pdf':             'https://arxiv.org/pdf/2607.04774',
  'msgpt_2026.pdf':              'https://arxiv.org/pdf/2607.23607',
  'fingerprints_pipeline_2025.pdf': 'https://arxiv.org/pdf/2508.04180',
  'scarf_2023.pdf':              'https://arxiv.org/pdf/2303.06470',
  'iceberg_v1_2023.pdf':         'https://arxiv.org/pdf/2304.13136',
  'iceberg_improved_2025.pdf':   'https://www.biorxiv.org/content/10.1101/2025.05.28.656653.full.pdf',
  'fragnnet_2024.pdf':           'https://arxiv.org/pdf/2404.02360',
}
ok, fail = [], []
for name, url in PDFS.items():
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        (DEST / name).write_bytes(urllib.request.urlopen(req, timeout=60).read())
        ok.append(name); print('OK  ', name)
    except Exception as e:
        fail.append(name); print('FAIL', name, '->', e)
with zipfile.ZipFile(DEST.parent / 'resources.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in DEST.glob('*.pdf'): z.write(p, f'resources/{p.name}')
print(f'\nzip: {DEST.parent/"resources.zip"} · {len(ok)} ok · {len(fail)} failed: {fail}')
print('ran downloader cell')
```

## Reading order when stuck
Dead end in **Layer A** → §3 (entropy similarity, learned similarity). Dead end in
**Layer B** → §4 + §2 benchmark baselines. **Class 3 scoring zero** → §6, starting with
DiffMS. **Ranking plateau with good candidates** → §7 reranking. **Encoder underfits** →
§8 pretraining. Completely lost → §2 survey, then back to ideas.md with new entries.
