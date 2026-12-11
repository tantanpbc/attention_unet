"""Clone and verify the pinned Phase 2 model sources."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "configs" / "phase2" / "sources.json"


def git(folder, *args):
    result = subprocess.run(
        ["git", "-C", str(folder), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return result.stdout.strip()


def verify(folder, source):
    if folder.is_symlink() or not (folder / ".git").is_dir():
        raise ValueError(f"{folder} is not a local Git checkout")
    actual_url = git(folder, "config", "--local", "--get", "remote.origin.url")
    if actual_url != source["url"]:
        raise ValueError(f"{folder} has a different upstream URL")
    head = git(folder, "rev-parse", "HEAD")
    if head != source["revision"]:
        raise ValueError(f"{folder} is at {head}, expected {source['revision']}")
    if git(folder, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{folder} has modified tracked files")


def clone(root, source):
    folder = root / source["directory"]
    if folder.exists() or folder.is_symlink():
        verify(folder, source)
        print(f"Verified {folder} at {source['revision']}", flush=True)
        return
    with TemporaryDirectory(prefix=f".{folder.name}-", dir=root) as stage:
        stage = Path(stage)
        git(stage, "init", "--quiet")
        git(stage, "remote", "add", "origin", source["url"])
        git(stage, "fetch", "--no-tags", "--depth", "1", "origin", source["revision"])
        git(stage, "checkout", "--detach", "--quiet", source["revision"])
        verify(stage, source)
        stage.rename(folder)
    print(f"Cloned {folder} at {source['revision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--third-party-root", type=Path, default=REPO / "third_party")
    parser.add_argument("--check", action="store_true", help="Verify existing clones without fetching")
    args = parser.parse_args()
    sources = json.loads(MANIFEST.read_text())
    root = args.third_party_root.resolve()
    if not args.check:
        root.mkdir(exist_ok=True, parents=True)
    failed = []
    for source in sources:
        try:
            if args.check:
                verify(root / source["directory"], source)
                print(f"Verified {source['name']} at {source['revision']}", flush=True)
            else:
                clone(root, source)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", None)
            failed.append(source["name"])
            print(f"Failed to prepare {source['name']}: {detail or error}", flush=True)
    if failed:
        parser.exit(1, f"Model sources requiring attention: {', '.join(failed)}\n")


if __name__ == "__main__":
    main()
