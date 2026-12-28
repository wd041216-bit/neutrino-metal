#!/usr/bin/env python3
"""Prepare a validated local Neutrino-2 (+ optional Inkling-2-Mini vision) model root.

This script downloads only missing files from their upstream repositories:
  - Vision tower bundle (Apache-2.0): wd01216-bit/Neutrino-2-Vision-Metal
  - DFlash2 draft (Apache-2.0):       incoai/Inkling-2-Mini-DFlash2
  - Neutrino-2 target (FCL 1.1):      FermionResearch/Neutrino-2

It never writes into ~/.fermion/models (reused read-only when present) and never
redistributes Fermion weights.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

DEFAULT_VISION_REPO = "wd01216-bit/Neutrino-2-Vision-Metal"
DEFAULT_VISION_REV = "780b0014380b579642651e594a092da03fe5bc1b"
DEFAULT_TARGET_REPO = "FermionResearch/Neutrino-2"
DEFAULT_TARGET_REV = "1c3d929300a9c4629a469b33ca6c247f81939990"
DEFAULT_DRAFT_REPO = "incoai/Inkling-2-Mini-DFlash2"
DEFAULT_DRAFT_REV = "4f9088ea66c21f2b99ed657d1941c306b03e84d2"

VISION_FILES = {
    "vision/model.safetensors": "4e8e71842b9de5cc1ba55bdccdb6ea2a1afcf8e844b34c6107d4febe0611391d",
    "vision_config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "processor_config.json": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
    "tensor_mapping.json": "a2d351e3d4d1ed899fc2414dc2588413ca253cfa8c62f60c7bb07d09a1b26e33",
}

TARGET_FILES = {
    "neutrino-2-mac.weights": "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
    "config.json": "8bc6694442fbda6f4e33da961aee5f016512979fdf49b50b85d3cec38770ec49",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template.jinja": "e0246c3b9a0cc37fc74a1f00fbd80179010692700c8bb5c514bc8f9466b00c23",
}

DRAFT_FILES = {
    "config.json": "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
    "model.safetensors": "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
}

IMAGE_TOKEN = "<|unused_200054|>"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str, *, skip: bool) -> None:
    if skip:
        return
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def try_hf_hub_download(
    repo: str, revision: str, filename: str, *, local_files_only: bool
) -> Path | None:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError:
        return None
    try:
        return Path(
            hf_hub_download(
                repo_id=repo,
                filename=filename,
                revision=revision,
                local_files_only=local_files_only,
            )
        )
    except Exception:
        return None


def download_file(repo: str, revision: str, filename: str, dest: Path) -> Path:
    hub_offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    cached = try_hf_hub_download(
        repo, revision, filename, local_files_only=hub_offline
    )
    if cached is not None:
        return cached
    if hub_offline:
        raise RuntimeError(
            f"HF_HUB_OFFLINE is set and {repo}@{revision}:{filename} is not cached."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/{repo}/resolve/{revision}/{filename}"
    headers: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}", flush=True)
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def link_into(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    dst.symlink_to(src.resolve())


def find_local_file(
    source_dir: Path,
    rel: str,
    allow_alt_names: dict[str, tuple[str, ...]] | None,
) -> Path | None:
    cand = source_dir / rel
    if cand.is_file():
        return cand
    if allow_alt_names and rel in allow_alt_names:
        for alt in allow_alt_names[rel]:
            alt_path = source_dir / alt
            if alt_path.is_file():
                return alt_path
    return None


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def stage_component(
    *,
    name: str,
    repo: str,
    revision: str,
    files: dict[str, str],
    local_dir: Path | None,
    stage_dir: Path,
    offline: bool,
    skip_sha256: bool,
    license_note: str | None = None,
    allow_alt_names: dict[str, tuple[str, ...]] | None = None,
) -> Path:
    if local_dir is not None:
        source_dir = local_dir.expanduser().resolve()
        for rel, digest in files.items():
            src = find_local_file(source_dir, rel, allow_alt_names)
            if src is None:
                raise RuntimeError(f"Missing {name} file: {source_dir / rel}")
            verify_sha256(src, digest, skip=skip_sha256)
            link_into(src, stage_dir / rel)
        return stage_dir

    if offline:
        for rel, digest in files.items():
            src = find_local_file(stage_dir, rel, allow_alt_names)
            if src is None:
                cached = try_hf_hub_download(repo, revision, rel, local_files_only=True)
                if cached is None:
                    raise RuntimeError(
                        f"Offline mode: missing {name} file {stage_dir / rel} (and not in HF cache)"
                    )
                src = cached
            verify_sha256(src, digest, skip=skip_sha256)
            if src.resolve() != (stage_dir / rel).resolve():
                link_into(src, stage_dir / rel)
        return stage_dir

    rev_marker = stage_dir / ".revision"
    expected_marker = f"{repo}@{revision}\n"
    stale_rev = rev_marker.is_file() and rev_marker.read_text() != expected_marker

    if license_note:
        print(license_note, flush=True)
    for rel, digest in files.items():
        dst = stage_dir / rel
        if stale_rev and (dst.is_symlink() or dst.exists()):
            dst.unlink()
        if not dst.is_file():
            got = download_file(repo, revision, rel, dst)
            if got.resolve() != dst.resolve():
                link_into(got, dst)
        try:
            verify_sha256(dst, digest, skip=skip_sha256)
        except RuntimeError:
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            raise
    write_bytes_atomic(rev_marker, expected_marker.encode())
    return stage_dir


def resolve_engine_repo(explicit: Path | None) -> Path:
    if explicit is not None:
        repo = explicit.expanduser().resolve()
    else:
        script_root = Path(__file__).resolve().parents[1]
        if (script_root / "install/local.py").is_file():
            repo = script_root
        else:
            raise RuntimeError(
                "Pass --engine-repo /path/to/neutrino-metal when running outside the engine checkout."
            )
    if not (repo / "install/local.py").is_file():
        raise RuntimeError(f"Not a neutrino-metal checkout: {repo}")
    return repo


def detect_default_vision_dir(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    here = Path(__file__).resolve().parent
    if (here / "vision/model.safetensors").is_file() and (
        here / "processor_config.json"
    ).is_file():
        return here
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Assemble a validated local Neutrino-2 (+ Inkling-2-Mini vision) model root."
    )
    parser.add_argument(
        "--engine-repo",
        type=Path,
        default=None,
        help="Path to built neutrino-metal checkout (auto-detected when run via bin/neutrino-prepare).",
    )
    parser.add_argument(
        "--vision-dir",
        type=Path,
        default=None,
        help="Local directory containing the Apache-2.0 vision bundle (auto-detected when beside stage_bundle.py).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Local directory containing FermionResearch/Neutrino-2 files (read-only).",
    )
    parser.add_argument(
        "--draft-dir",
        type=Path,
        default=None,
        help="Local directory containing incoai/Inkling-2-Mini-DFlash2 files (read-only).",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--use-fermion-cache",
        action="store_true",
        help="Reuse ~/.fermion/models read-only when present (default when --target-dir is omitted).",
    )
    cache_group.add_argument(
        "--no-fermion-cache",
        action="store_true",
        help="Do not auto-reuse ~/.fermion/models.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/neutrino-metal/bundle",
        help="Cache directory for downloaded upstream files.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Destination directory for resolved model assemblies (default: <engine-repo>/install/models).",
    )
    parser.add_argument(
        "--vision-repo",
        default=DEFAULT_VISION_REPO,
        help=f"Hugging Face repo ID for the vision bundle (default: {DEFAULT_VISION_REPO}).",
    )
    parser.add_argument(
        "--vision-rev",
        default=DEFAULT_VISION_REV,
        help=f"Revision for --vision-repo (default: {DEFAULT_VISION_REV}).",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Prepare text-only Neutrino-2 + DFlash2 without the vision tower.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification (for local experimentation only).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Fail instead of downloading missing files.",
    )
    args = parser.parse_args()

    engine_repo = resolve_engine_repo(args.engine_repo)
    cache_dir = args.cache_dir.expanduser().resolve()
    models_dir = (
        args.models_dir.expanduser().resolve()
        if args.models_dir is not None
        else (engine_repo / "install/models")
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_local = args.target_dir
    if target_local is None and (args.use_fermion_cache or not args.no_fermion_cache):
        fermion_cache = Path.home() / ".fermion/models"
        if all((fermion_cache / rel).is_file() for rel in TARGET_FILES):
            print(f"Reusing local Fermion cache read-only: {fermion_cache}", flush=True)
            target_local = fermion_cache
        elif args.use_fermion_cache:
            raise RuntimeError(
                f"--use-fermion-cache requested, but required files are missing in {fermion_cache}"
            )

    target_dir = stage_component(
        name="Neutrino-2 target",
        repo=DEFAULT_TARGET_REPO,
        revision=DEFAULT_TARGET_REV,
        files=TARGET_FILES,
        local_dir=target_local,
        stage_dir=cache_dir / "target",
        offline=args.offline,
        skip_sha256=args.skip_sha256,
        license_note=(
            "Note: Fetching FermionResearch/Neutrino-2 directly from Hugging Face. "
            "Those weights are governed by Fermion Community License 1.1 "
            '(display "Powered by Neutrino, Fermion Research" where users see it).'
        ),
    )

    draft_dir = stage_component(
        name="DFlash2 draft",
        repo=DEFAULT_DRAFT_REPO,
        revision=DEFAULT_DRAFT_REV,
        files=DRAFT_FILES,
        local_dir=args.draft_dir,
        stage_dir=cache_dir / "draft",
        offline=args.offline,
        skip_sha256=args.skip_sha256,
    )

    vision_dir: Path | None = None
    if not args.text_only:
        vision_local = detect_default_vision_dir(args.vision_dir)
        vision_dir = stage_component(
            name="Inkling-2-Mini vision bundle",
            repo=args.vision_repo,
            revision=args.vision_rev,
            files=VISION_FILES,
            local_dir=vision_local,
            stage_dir=cache_dir / "vision",
            offline=args.offline,
            skip_sha256=args.skip_sha256,
            allow_alt_names={
                "vision/model.safetensors": ("model.safetensors",),
                "vision_config.json": ("tower/config.json",),
            },
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(engine_repo))
    from install import local, models, paths, upstream  # noqa: E402

    neutrino_bin = engine_repo / "build/neutrino"
    if not paths.BINARY.is_file():
        raise RuntimeError(
            f"Engine binary not found at {neutrino_bin}. Build first with: make -j all"
        )

    if args.text_only:
        built = local.prepare_local_model(
            target_dir, draft=draft_dir, language_only=True, models_dir=models_dir
        )
    else:
        assert vision_dir is not None
        meta = json.loads((target_dir / "config.json").read_bytes())
        vision_cfg_doc = json.loads((vision_dir / "vision_config.json").read_bytes())
        if "vision_config" not in vision_cfg_doc:
            raise RuntimeError(
                f"Malformed vision_config.json (missing 'vision_config' key): {vision_dir / 'vision_config.json'}"
            )
        meta["vision_config"] = vision_cfg_doc["vision_config"]
        processor = json.loads((vision_dir / "processor_config.json").read_bytes())
        if processor.get("image_token") != IMAGE_TOKEN:
            raise RuntimeError(
                f"Unexpected image_token in processor_config.json: {processor.get('image_token')!r}"
            )
        if "image_processor" not in processor:
            raise RuntimeError(
                f"Malformed processor_config.json (missing 'image_processor' key): {vision_dir / 'processor_config.json'}"
            )
        merged_config = cache_dir / "vision-config.json"
        content = models.json_bytes(meta)
        if not merged_config.is_file() or merged_config.read_bytes() != content:
            write_bytes_atomic(merged_config, content)
        tower_weights = vision_dir / "vision/model.safetensors"
        with tempfile.TemporaryDirectory(prefix="neutrino-prepare-") as tmp:
            source, text = local._inspect(target_dir, None, True, Path(tmp))
            files = {k: source.paths[v] for k, v in text.files.items()}
            files["config.json"] = merged_config
            files["vision/model.safetensors"] = tower_weights
            family = text.family
            upstream._validate_processor(processor["image_processor"], family)
            visual = replace(
                text,
                config=merged_config,
                vision_format="safetensors",
                files={f: f for f in files},
            )
            upstream.check_vision(visual, files, Path(tmp))
            draft_repo = local._draft(family, draft_dir)
            files.update(upstream.draft_files(draft_repo, visual))
            record = upstream.assembly_record(str(target_dir), visual, source, draft_repo)
            link = models.local_selection_link(
                models_dir, target_dir, draft_dir, tower_weights, False, None
            )
            built = upstream.publish(models_dir, link, record, files)

    print(f"\nPrepared model root:\n  {built}")
    print("\nStart server:")
    print(f"  {engine_repo}/bin/neutrino-serve --model-root {built} --port 8088 --kv-format q4rot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
