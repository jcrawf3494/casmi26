"""Prepare, validate and open the shared offline generator bundle."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tarfile

from . import frigid_bridge as fb


PRETRAINED_SLUG = "casmi26-chemgen-pretrained-v1"
OWN_SLUG = "casmi26-mass-lm-v1"
BUNDLE_NAME = "exp169_pretrained_bundle.tar"
CONTRACT = "exp169_package.json"
PYTHON = "3.10"
REQUIREMENTS_NAME = "exp169_requirements.txt"
WHEELS_NAME = "exp169_wheels.tar"
PYTHON_NAME = "exp169_python.tar.gz"
FRIGID_SOURCE_NAME = "exp169_frigid_source.tar.gz"
MSGPT_SOURCE_NAME = "exp169_msgpt_source.tar.gz"
TOKENIZER_NAME = "exp169_msgpt_tokenizer.tar"
MIST_NAME = "exp169_mist_msg_real_only.ckpt"
FRIGID_NAME = "exp169_frigid_decoder.ckpt"
MSGPT_NAME = "exp169_ms_gpt_mlm_msg_50m.pt"
MSGPT_REF = "ec032f87dcaa54c6380176c2f959e11335440ae5"
FRIGID_REF = "5adba44b643e444b5b28e54645ce8dde11df2437"
MIST_URL = "https://zenodo.org/records/23303289/files/mist_msg_noaug.ckpt"
FRIGID_URL = "https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz"
MS_GPT_WEIGHTS_TERMS = "https://github.com/VIKI623/MS-GPT/issues/1#issuecomment-5130759988"


def extract(source, destination):
    with tarfile.open(source) as archive:
        archive.extractall(destination, filter="data")


def interpreter_command(cmd, *, cwd=None, env=None):
    if not env:
        env = fb._child_env()
    subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, check=True)


def source_revision(url, revision, target):
    return fb._download(f"https://codeload.github.com/{url}/tar.gz/{revision}", target)


def transferred_decoder(source, target):
    with tarfile.open(source) as archive:
        members = [m for m in archive.getmembers() if m.isfile() and Path(m.name).name == "DLM.ckpt"]
        if len(members) != 1:
            raise ValueError("Expected one official FRIGID DLM.ckpt in the published archive")
        staged = target.with_suffix(".tmp")
        with archive.extractfile(members[0]) as original, staged.open("wb") as copy:
            shutil.copyfileobj(original, copy)
        staged.replace(target)


def prepare(cfg, drive, scratch, out):
    """Build the public releases into one attached offline input in Colab."""
    drive, scratch, out = Path(drive), Path(scratch), Path(out)
    models = set(cfg["models"])
    if not models or not models <= {"frigid", "ms_gpt"}:
        raise ValueError("Choose frigid, ms_gpt, or both")
    for model in models:
        if not cfg[f"{model}_review"]:
            raise ValueError(f"Record the exact {model} weight license and permitted training data in CONFIG first")
    upstream = drive / cfg["ms_gpt_release_dir"]
    decoder = upstream / "checkpoints" / "mlm" / "ms_gpt_mlm_msg_50m.pt"
    tokenizer = upstream / "checkpoints" / "safe_gpt_base_msg_50m"
    required = (decoder, tokenizer / "tokenizer.json")
    missing = [str(p) for p in required if not p.is_file()]
    if "ms_gpt" in models and missing:
        raise FileNotFoundError("Extract the official MS-GPT release under the configured Drive path. Missing "
                                + ", ".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    output = out / BUNDLE_NAME
    if output.is_file():
        review_bundle(output, models)
        print(f"Using existing complete package {output}", flush=True)
        return output
    frigid_source = source_revision("coleygroup/FRIGID", FRIGID_REF, scratch / FRIGID_SOURCE_NAME)
    msgpt_source = source_revision("VIKI623/MS-GPT", MSGPT_REF, scratch / MSGPT_SOURCE_NAME)
    extract(frigid_source, scratch)
    requirements = (scratch / f"FRIGID-{FRIGID_REF}" / "env" / "requirements.txt").read_text(encoding="utf-8")
    # Keep the pinned FRIGID ABI except for SAFE and transformers, shared by both models.
    pins = [line for line in requirements.splitlines() if not line.startswith(("safe-mol==", "transformers=="))]
    pins.extend(["safe-mol==0.1.14", "transformers==4.57.6", "setuptools<81", "rdkit==2026.03.3"])
    requirements_file = scratch / REQUIREMENTS_NAME
    requirements_file.write_text("\n".join(pins) + "\n", encoding="utf-8")
    interpreter_command([sys.executable, "-m", "pip", "install", f"uv=={cfg['uv_version']}"])
    interpreter_command([sys.executable, "-m", "uv", "python", "install", PYTHON])
    interpreter = Path(subprocess.check_output(
        [sys.executable, "-m", "uv", "python", "find", "--managed-python", PYTHON], text=True,
    ).strip())
    venv = scratch / "venv"
    interpreter_command([interpreter, "-m", "venv", venv])
    python = venv / "bin" / "python"
    wheels = scratch / "wheels"
    wheels.mkdir(exist_ok=True)
    interpreter_command([python, "-m", "pip", "wheel", "-w", wheels, "-r", requirements_file])
    for path, payload, method, name in (
        (scratch / PYTHON_NAME, interpreter.resolve().parents[1], "w:gz", "python"),
        (scratch / WHEELS_NAME, wheels, "w", "wheels"),
    ):
        with tarfile.open(path, method) as archive:
            archive.add(payload, arcname=name)
    # Copy only decoder-paired tokenizer metadata and vocabulary, not the warm-start model.
    if "ms_gpt" in models:
        tokenizer_files = [p for p in tokenizer.iterdir() if p.is_file()
                           and p.name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                          "added_tokens.json", "vocab.json", "merges.txt", "config.json")]
        with tarfile.open(scratch / TOKENIZER_NAME, "w") as archive:
            for path in tokenizer_files:
                archive.add(path, arcname=f"tokenizer/{path.name}")
    mist_path = fb._download(MIST_URL, scratch / MIST_NAME)
    frigid_path = scratch / FRIGID_NAME
    if "frigid" in models and not frigid_path.is_file():
        transferred_decoder(fb._download(FRIGID_URL, scratch / "exp169_upstream_frigid.tar.gz"), frigid_path)
    info = {"python": PYTHON, "models": sorted(models), "frigid_revision": FRIGID_REF, "ms_gpt_revision": MSGPT_REF,
            "mist_origin": MIST_URL, "frigid_origin": FRIGID_URL, "ms_gpt_decoder": decoder.name,
            "ms_gpt_weights_statement": MS_GPT_WEIGHTS_TERMS,
            "ms_gpt_review": cfg["ms_gpt_review"], "frigid_review": cfg["frigid_review"]}
    (scratch / CONTRACT).write_text(json.dumps(info, indent=2), encoding="utf-8")
    staged = output.with_suffix(".tmp")
    with tarfile.open(staged, "w") as archive:
        for path in [frigid_source, msgpt_source, mist_path, requirements_file,
                     *(scratch / name for name in (PYTHON_NAME, WHEELS_NAME, CONTRACT))]:
            archive.add(path, arcname=path.name)
        if "frigid" in models:
            archive.add(frigid_path, arcname=FRIGID_NAME)
        if "ms_gpt" in models:
            archive.add(scratch / TOKENIZER_NAME, arcname=TOKENIZER_NAME)
            archive.add(decoder, arcname=MSGPT_NAME)
    # Install from the same wheelhouse Kaggle will use. This catches ABI/package mismatches before upload.
    settings = offline_environment(staged, scratch / "offline_check")
    run_driver(settings, "probe", {"seed": cfg["seed"]}, scratch / "exp169_probe.json", 900)
    staged.replace(output)
    print(f"Ready to upload {output}", flush=True)
    return output


def find_one(roots, filename):
    matches = sorted({path.resolve() for root in roots for path in Path(root).rglob(filename)})
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} in the attached dataset, found {matches}")
    return matches[0]


def review_bundle(bundle, models):
    with tarfile.open(bundle) as archive:
        with archive.extractfile(CONTRACT) as manifest:
            info = json.load(manifest)
    if (info["frigid_revision"], info["ms_gpt_revision"]) != (FRIGID_REF, MSGPT_REF):
        raise ValueError("Generator package source revisions differ from the notebook")
    reviews = {"frigid": info["frigid_review"], "ms_gpt": info["ms_gpt_review"]}
    for model in set(models) & reviews.keys():
        if model not in info["models"] or not isinstance(reviews[model], str) or not reviews[model].strip():
            raise ValueError(f"Record the exact {model} checkpoint eligibility in the Colab packaging notebook")
    return info


def offline_environment(bundle, scratch):
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    ready = scratch / "exp169_environment_ready.json"
    if not ready.is_file():
        print("Opening the attached offline model and wheel archives", flush=True)
        extract(bundle, scratch)
        for name in (PYTHON_NAME, WHEELS_NAME, FRIGID_SOURCE_NAME, MSGPT_SOURCE_NAME, TOKENIZER_NAME):
            if name == TOKENIZER_NAME and not (scratch / name).is_file():
                continue
            extract(scratch / name, scratch)
            # Each extracted archive can be large. The original remains on the read-only input.
            (scratch / name).unlink()
        interpreter = scratch / "python" / "bin" / f"python{PYTHON}"
        venv = scratch / "venv"
        interpreter_command([interpreter, "-m", "venv", venv])
        interpreter_command([venv / "bin" / "python", "-m", "pip", "install", "--no-index",
                             "--find-links", scratch / "wheels", "-r", scratch / REQUIREMENTS_NAME])
        ready.write_text("{}", encoding="utf-8")
    return {"python": scratch / "venv" / "bin" / "python", "work": scratch,
            "frigid": scratch / f"FRIGID-{FRIGID_REF}", "ms_gpt": scratch / f"MS-GPT-{MSGPT_REF}"}


def run_driver(environment, mode, settings, settings_path, timeout):
    scratch = environment["work"]
    settings = {**settings, "mist_checkpoint": str(scratch / MIST_NAME),
                "dlm_checkpoint": str(scratch / FRIGID_NAME),
                "decoder_checkpoint": str(scratch / MSGPT_NAME), "tokenizer": str(scratch / "tokenizer"),
                "ms_gpt_config": str(environment["ms_gpt"] / "configs" / "mlm_msg_50m.yaml")}
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    driver = Path(__file__).with_name("chemgen_driver.py")
    env = fb._child_env(PYTHONPATH=os.pathsep.join(str(environment[k] / "src") for k in ("frigid", "ms_gpt")),
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    subprocess.run([str(environment["python"]), str(driver), mode, str(settings_path)],
                   cwd=environment["frigid"], env=env, timeout=timeout, check=True)
