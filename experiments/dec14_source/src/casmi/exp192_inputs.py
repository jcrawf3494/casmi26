"""Locate a mounted Exp_192 package without hiding archive failures."""
from pathlib import PurePosixPath
from shutil import copyfileobj
from zipfile import BadZipFile, ZipFile


def package_root(inputs, work, manifest, dataset):
    """Use a loose manifest or extract only the archive that contains it."""
    loose = sorted(inputs.rglob(manifest))
    if len(loose) > 1:
        raise ValueError(f"Multiple copies of {manifest} are mounted: {loose}")
    if loose:
        return loose[0].parent

    archives = sorted(inputs.rglob("*.zip"))
    errors = []
    for path in archives:
        try:
            archive = ZipFile(path)
        except (BadZipFile, OSError) as exc:
            errors.append(f"{path.relative_to(inputs)}: {exc}")
            continue
        with archive:
            manifests = [name for name in archive.namelist() if PurePosixPath(name).name == manifest]
            if not manifests:
                continue
            if len(manifests) != 1:
                raise ValueError(f"{path} contains multiple copies of {manifest}")
            folder = work / dataset
            extract_package(archive, manifests[0], folder)
            return folder
    nearby = [str(p.relative_to(inputs)) for p in archives if
              any(word in str(p).lower() for word in ("qwen", "exp123", "exp192", "edit-pilot"))]
    message = f"Kaggle input {dataset} must contain {manifest} as a file or inside a ZIP."
    if nearby:
        message += " Related archives mounted: " + ", ".join(nearby[:8]) + "."
    relevant_errors = [error for error in errors if any(error.startswith(path + ":") for path in nearby)]
    if relevant_errors:
        message += " Archive errors: " + "; ".join(relevant_errors[:4])
    raise FileNotFoundError(message)


def extract_package(archive, manifest_path, folder):
    prefix = PurePosixPath(manifest_path).parent
    folder.mkdir()
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in member.filename or ":" in member.filename:
            raise ValueError(f"Unsafe ZIP path: {member.filename}")
        if member.is_dir() or not path.is_relative_to(prefix):
            continue
        destination = folder / path.relative_to(prefix)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open("xb") as output:
            copyfileobj(source, output)
