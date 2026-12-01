"""Install the four versioned release assets using only the Python standard library."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matches(path, record):
    return path.is_file() and path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]


def repository_name(value):
    if not value:
        try:
            value = subprocess.check_output(
                ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            raise ValueError("For a source ZIP, add --repo OWNER/REPOSITORY or --assets-dir PATH.") from None
    for prefix in ("https://github.com/", "git@github.com:", "ssh://git@github.com/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    value = value.strip("/").removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
        raise ValueError("Use --repo OWNER/REPOSITORY for the GitHub repository containing this release.")
    return value


def install(archive, asset):
    if not matches(archive, asset):
        raise ValueError(f"Size or SHA-256 mismatch: {archive.name}. Download the v2.0.0 archive again.")
    with ZipFile(archive) as z:
        if set(asset["members"]) != set(z.namelist()) or len(z.infolist()) != len(asset["members"]):
            raise ValueError(f"Unexpected contents: {archive.name}")
        for member, record in asset["members"].items():
            target = (ROOT / member).resolve()
            if not target.is_relative_to(ROOT) or z.getinfo(member).file_size != record["bytes"]:
                raise ValueError(f"Unexpected member: {member}")
            if matches(target, record):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                h = hashlib.sha256()
                with z.open(member) as reader, temp_path.open("wb") as writer:
                    for block in iter(lambda: reader.read(1024 * 1024), b""):
                        h.update(block)
                        writer.write(block)
                if h.hexdigest() != record["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {member}")
                os.replace(temp_path, target)
            finally:
                temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--assets-dir", type=Path, help="local directory containing the four release ZIP files")
    source.add_argument("--repo", help="GitHub OWNER/REPOSITORY (default: git origin)")
    source.add_argument("--verify-only", action="store_true", help="verify installed files without downloading")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "weights_manifest.json").read_text(encoding="utf-8"))
    repo = None
    try:
        for asset in manifest["assets"]:
            name = asset["file"]
            if args.verify_only or not args.assets_dir:
                if all(matches(ROOT / p, info) for p, info in asset["members"].items()):
                    print(f"Verified {name}", flush=True)
                    continue
                if args.verify_only:
                    raise ValueError(f"Missing or changed files from {name}. Run setup_weights.py to repair.")
            if args.assets_dir:
                archive = args.assets_dir / name
                print(f"Installing {name}", flush=True)
                install(archive, asset)
            else:
                repo = repo or repository_name(args.repo)
                url = f"https://github.com/{repo}/releases/download/{manifest['version']}/{name}"
                print(f"Downloading {name} ({asset['bytes'] / 1e9:.2f} GB)", flush=True)
                request = Request(url, headers={"User-Agent": "PepFusion-PFN/2.0"})
                with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                    archive = Path(folder) / name
                    with urlopen(request, timeout=120) as response, archive.open("wb") as f:
                        shutil.copyfileobj(response, f, length=1024 * 1024)
                    install(archive, asset)
        print("All PepFusion-PFN weights verified.")
    except (OSError, URLError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Weight installation failed: {exc}\n")


if __name__ == "__main__":
    main()
