"""Download full offline Turkey vector map (Protomaps PMTiles), glyphs, and sprites.

Usage:
    python scripts/download_offline_map.py
    python scripts/download_offline_map.py --maxzoom 14
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.parse
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFLINE_MAP_DIR = PROJECT_ROOT / "data" / "raw" / "offline_map"
TOOLS_DIR = OFFLINE_MAP_DIR / ".tools"

# Bounding box covering all of Turkey with comfortable maritime/border margin
TURKEY_BBOX = "25.4,35.6,45.0,42.3"
BUILDS_METADATA_URL = "https://build-metadata.protomaps.dev/builds.json"
PROTOMAPS_BASE_URL = "https://build.protomaps.com"
ASSETS_BASE_URL = "https://protomaps.github.io/basemaps-assets"
GO_PMTILES_VERSION = "1.31.2"

FONT_STACKS = (
    "Noto Sans Regular",
    "Noto Sans Medium",
    "Noto Sans Italic",
)

# Covers Basic Latin, Turkish (Latin Extended-A/B), Greek, Cyrillic, Arabic, Punctuation
GLYPH_RANGES = (
    "0-255",
    "256-511",
    "512-767",
    "768-1023",
    "1024-1279",
    "1280-1535",
    "1536-1791",
    "7680-7935",
    "8192-8447",
    "8448-8703",
)

SPRITE_THEMES = ("white", "light", "dark")
SPRITE_SUFFIXES = (".json", ".png", "@2x.json", "@2x.png")


def _curl_download(url: str, destination: Path, *, quiet: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    cmd = ["curl.exe" if platform.system() == "Windows" else "curl", "-fL", "--retry", "3"]
    if quiet:
        cmd.append("-sS")
    cmd.extend(["-o", str(tmp_path), url])
    subprocess.run(cmd, check=True)
    tmp_path.replace(destination)


def _curl_text(url: str) -> str:
    cmd = [
        "curl.exe" if platform.system() == "Windows" else "curl",
        "-fsSL",
        url,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return result.stdout


def _ensure_pmtiles_cli() -> Path:
    existing_on_path = shutil.which("pmtiles")
    if existing_on_path:
        return Path(existing_on_path)

    exe_name = "pmtiles.exe" if platform.system() == "Windows" else "pmtiles"
    local_bin = TOOLS_DIR / exe_name
    if local_bin.exists():
        return local_bin

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    machine = platform.machine().lower()

    if system == "Windows":
        arch = "arm64" if "arm" in machine else "x86_64"
        archive_name = f"go-pmtiles_{GO_PMTILES_VERSION}_Windows_{arch}.zip"
    elif system == "Darwin":
        arch = "arm64" if "arm" in machine else "x86_64"
        archive_name = f"go-pmtiles_{GO_PMTILES_VERSION}_Darwin_{arch}.tar.gz"
    else:
        arch = "arm64" if "arm" in machine or "aarch64" in machine else "x86_64"
        archive_name = f"go-pmtiles_{GO_PMTILES_VERSION}_Linux_{arch}.tar.gz"

    url = (
        f"https://github.com/protomaps/go-pmtiles/releases/download/"
        f"v{GO_PMTILES_VERSION}/{archive_name}"
    )
    archive_path = TOOLS_DIR / archive_name
    print(f"[1/4] Downloading go-pmtiles CLI ({archive_name})...")
    _curl_download(url, archive_path)

    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.infolist():
                if Path(member.filename).name == exe_name:
                    with zf.open(member) as src, local_bin.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break
    else:
        import tarfile

        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if Path(member.name).name == exe_name:
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, local_bin.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    break
        local_bin.chmod(0o755)

    archive_path.unlink(missing_ok=True)
    if not local_bin.exists():
        raise RuntimeError(f"Could not extract {exe_name} from {archive_name}")
    return local_bin


def _latest_protomaps_build_key() -> str:
    builds = json.loads(_curl_text(BUILDS_METADATA_URL))
    if not isinstance(builds, list) or not builds:
        raise RuntimeError("Protomaps builds metadata returned an empty list.")
    return str(builds[-1]["key"])


def download_fonts_and_sprites(target_dir: Path, *, force: bool = False) -> None:
    fonts_dir = target_dir / "fonts"
    sprites_dir = target_dir / "sprites" / "v4"

    print("[2/4] Downloading offline Noto Sans font glyphs (Turkish & regional scripts)...")
    downloaded_fonts = 0
    for stack in FONT_STACKS:
        encoded_stack = urllib.parse.quote(stack)
        for glyph_range in GLYPH_RANGES:
            dest = fonts_dir / stack / f"{glyph_range}.pbf"
            if dest.exists() and not force:
                continue
            url = f"{ASSETS_BASE_URL}/fonts/{encoded_stack}/{glyph_range}.pbf"
            _curl_download(url, dest, quiet=True)
            downloaded_fonts += 1
    print(f"      Fonts ready ({downloaded_fonts} downloaded, {len(FONT_STACKS) * len(GLYPH_RANGES)} total).")

    print("[3/4] Downloading offline Protomaps v4 map sprites...")
    downloaded_sprites = 0
    for theme in SPRITE_THEMES:
        for suffix in SPRITE_SUFFIXES:
            dest = sprites_dir / f"{theme}{suffix}"
            if dest.exists() and not force:
                continue
            url = f"{ASSETS_BASE_URL}/sprites/v4/{theme}{suffix}"
            _curl_download(url, dest, quiet=True)
            downloaded_sprites += 1
    print(f"      Sprites ready ({downloaded_sprites} downloaded).")


def download_turkey_pmtiles(
    target_dir: Path,
    *,
    maxzoom: int = 15,
    bbox: str = TURKEY_BBOX,
    force: bool = False,
) -> Path:
    dest = target_dir / "turkey.pmtiles"
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[4/4] Offline Turkey PMTiles already exists ({size_mb:.1f} MB): {dest}")
        return dest

    pmtiles_bin = _ensure_pmtiles_cli()
    build_key = _latest_protomaps_build_key()
    remote_url = f"{PROTOMAPS_BASE_URL}/{build_key}"
    tmp_dest = target_dir / "turkey.pmtiles.part"
    tmp_dest.unlink(missing_ok=True)

    print(
        f"[4/4] Extracting Turkey ({bbox}, maxzoom={maxzoom}) from Protomaps {build_key}...\n"
        f"      This streams only Turkey's tiles into a single offline archive."
    )
    cmd = [
        str(pmtiles_bin),
        "extract",
        remote_url,
        str(tmp_dest),
        f"--bbox={bbox}",
        f"--maxzoom={maxzoom}",
    ]
    subprocess.run(cmd, check=True)
    tmp_dest.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Done! Saved offline Turkey map ({size_mb:.1f} MB) to {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download offline Turkey Protomaps PMTiles, glyphs, and sprites."
    )
    parser.add_argument(
        "--maxzoom",
        type=int,
        default=15,
        help="Maximum vector tile zoom to extract (14 = streets/roads, 15 = full detail + buildings).",
    )
    parser.add_argument(
        "--bbox",
        default=TURKEY_BBOX,
        help=f"Bounding box west,south,east,north (default: {TURKEY_BBOX}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download existing files.",
    )
    args = parser.parse_args()

    OFFLINE_MAP_DIR.mkdir(parents=True, exist_ok=True)
    download_fonts_and_sprites(OFFLINE_MAP_DIR, force=args.force)
    download_turkey_pmtiles(
        OFFLINE_MAP_DIR,
        maxzoom=args.maxzoom,
        bbox=args.bbox,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
