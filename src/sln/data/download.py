"""Fetch and extract the official RadioML 2016 archives.

DeepSig puts the files behind a contact form, so there is no fixed URL to download from.
Either pass the link you receive from them, or place the archive in data/raw yourself.
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

FORM = "https://opendata.deepsig.io/datasets/2016.10"
DATASETS: dict[str, dict[str, str]] = {
    "2016.10a": {"archive": "RML2016.10a.tar.bz2", "pickle": "RML2016.10a_dict.pkl"},
    "2016.10b": {"archive": "RML2016.10b.tar.bz2", "pickle": "RML2016.10b.dat"},
}


def _fetch(url: str, dest: Path) -> None:
    """Stream to a .part file, so an interrupted download is never mistaken for a full one."""
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        if r.headers.get_content_type() == "text/html":
            raise OSError("the link returned a web page, not the archive")
        total = int(r.headers.get("Content-Length") or 0)
        with tqdm(total=total or None, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    if total and part.stat().st_size != total:
        raise OSError(f"Incomplete download of {url}: {part.stat().st_size} of {total} bytes")
    part.replace(dest)


def download(name: str, raw_dir: Path, url: str | None = None) -> Path:
    """Get the archive (from `url` unless already in raw_dir) and extract its pickle."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Options: {sorted(DATASETS)}")
    info = DATASETS[name]
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / info["pickle"]
    if target.exists():
        print(f"Already present: {target}")
        return target

    archive = raw_dir / info["archive"]
    if not archive.exists():
        if url is None:
            raise FileNotFoundError(
                f"{archive} not found. Request it at {FORM}/{info['archive']}, then either save "
                "it at that path or run `sln download --url <link you received>`."
            )
        _fetch(url, archive)

    # Copy out only the one file we need; its path inside the archive is never used.
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == info["pickle"]:
                src = tar.extractfile(member)
                assert src is not None
                part = target.with_name(target.name + ".part")
                with src, part.open("wb") as f:
                    shutil.copyfileobj(src, f)
                part.replace(target)
                print(f"Extracted {target}")
                return target
    raise FileNotFoundError(f"{info['pickle']} not found inside {archive}")
