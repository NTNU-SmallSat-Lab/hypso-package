"""``hypso-calibration``: the calibration coefficient files, ahead of first use.

    hypso-calibration fetch  [--sensor hypso2] [--release V3.1 | --all] [--to DIR]
    hypso-calibration where  [--sensor hypso2] [--release V3.1 | --all]
    hypso-calibration upload [--sensor hypso2] [--dry-run]

fetch: download the files of a release (default: each sensor's default release; ``--all``: every file)
into the cache, or into ``DIR/<sensor>/`` for a machine without internet (then set
HYPSO_CALIBRATION_DIR=DIR there). where: where each file is found, or "not available locally".
upload (maintainers, from a git checkout (calibration_data/), with the GitHub CLI ``gh`` logged in): add the checkout's files
that the sensor's GitHub release ``calibration-<sensor>`` lacks; existing assets are never replaced (a
changed file needs a new name).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from hypso.calibration import catalog, store


def _files(sensor: str, release: str | None, every: bool) -> list[str]:
    if every:
        return sorted(store.manifest(sensor))
    return catalog.release_files(sensor, release or catalog.load(sensor)["default_release"])


def fetch(sensors, release=None, every=False, to=None) -> int:
    for sensor in sensors:
        for name in _files(sensor, release, every):
            if to is None:
                path = store.locate(sensor, name)
            else:
                target = Path(to).expanduser() / sensor / name
                if target.is_file() and store.sha256_file(target) == store.manifest(sensor)[name]:
                    path = target
                else:
                    source = store.locate(sensor, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path = Path(shutil.copyfile(source, target))
            print(f"{sensor} {name}: {path}")
    return 0


def where(sensors, release=None, every=False) -> int:
    for sensor in sensors:
        for name in _files(sensor, release, every):
            try:
                print(f"{sensor} {name}: {store.locate(sensor, name, fetch=False)}")
            except store.CalibrationFileError:
                print(f"{sensor} {name}: not available locally")
    return 0


def upload(sensors, dry_run=False) -> int:
    status = 0
    for sensor in sensors:
        folder = store.checkout_dir(sensor)
        if folder is None:
            print(f"{sensor}: no git checkout data folder; upload from a checkout", file=sys.stderr)
            return 1
        tag = store.RELEASE_TAG.format(sensor=sensor)
        view = subprocess.run(["gh", "release", "view", tag, "--json", "assets"], cwd=folder, capture_output=True, text=True)
        if view.returncode != 0:
            print(f"{sensor}: creating the release {tag}")
            if not dry_run:
                subprocess.run(["gh", "release", "create", tag, "--title", f"Calibration coefficients: {sensor}",
                                "--notes", f"Every {sensor} calibration coefficient file, downloaded by hypso on first "
                                "use (hypso.calibration.store). Files are added, never replaced; their SHA-256 are "
                                f"in hypso/calibration/catalogs/{sensor}/coefficients_manifest.yaml.",
                                "--latest=false"], cwd=folder, check=True)
            have = set()
        else:
            have = {a["name"] for a in json.loads(view.stdout)["assets"]}
        missing = [name for name in sorted(store.manifest(sensor)) if Path(name).name not in have]
        for name in missing:
            if store.sha256_file(folder / name) != store.manifest(sensor)[name]:
                print(f"{sensor} {name}: differs from the manifest; run the manifest update first", file=sys.stderr)
                status = 1
                continue
            print(f"{sensor}: uploading {name}")
            if not dry_run:
                subprocess.run(["gh", "release", "upload", tag, str(folder / name)], cwd=folder, check=True)
        if not missing:
            print(f"{sensor}: the release {tag} has every file")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hypso-calibration", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "where", "upload"):
        sub = commands.add_parser(name)
        sub.add_argument("--sensor", choices=store.SENSORS, action="append", help="default: all")
        if name != "upload":
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--release", help="a release name (default: the sensor's default release)")
            group.add_argument("--all", action="store_true", help="every file of the sensor")
        if name == "fetch":
            sub.add_argument("--to", help="write to DIR/<sensor>/ instead of the cache (for HYPSO_CALIBRATION_DIR)")
        if name == "upload":
            sub.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    sensors = args.sensor or list(store.SENSORS)
    if args.command == "fetch":
        return fetch(sensors, args.release, args.all, args.to)
    if args.command == "where":
        return where(sensors, args.release, args.all)
    return upload(sensors, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
