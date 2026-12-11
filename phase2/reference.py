"""Verify or stage the frozen Phase 1 NIH reference weights."""

import argparse
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from .common import ROOT, digest, read_json


def verify_reference(weights_root, donor=None):
    manifest = read_json(ROOT / "configs/phase2/nih_reference.json")
    for record in manifest["fits"]:
        relative = Path(record["archived_path"])
        target = weights_root / relative
        if not target.exists():
            if donor is None:
                raise FileNotFoundError(f"{target} is missing. Run phase2.reference with --archive.")
            source = donor / relative
            if digest(source) != record["sha256"]:
                raise ValueError(f"Wrong reference digest in {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                shutil.copyfile(source, temporary)
                if digest(temporary) != record["sha256"]:
                    raise ValueError(f"Reference changed while copying {source}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        if digest(target) != record["sha256"]:
            raise ValueError(f"Wrong reference digest in {target}")
    return manifest["fits"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, default=ROOT / "weights/nih_reference")
    parser.add_argument("--archive", type=Path, help="Path to the Phase 1 run archive or a shared copy")
    args = parser.parse_args()
    refs = verify_reference(args.weights_root, args.archive)
    print(f"{len(refs)} NIH reference checkpoints verified in {args.weights_root}")


if __name__ == "__main__":
    main()
