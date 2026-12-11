"""Bootstrap cell shared by the three generated NIH Kaggle notebooks."""

from base64 import b64decode
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib


class Tee:
    def __init__(self, visible, log):
        self.visible, self.log = visible, log

    def write(self, message):
        self.visible.write(message)
        self.log.write(message)
        return len(message)

    def flush(self):
        self.visible.flush()
        self.log.flush()


def zip_results(staging, output):
    files = sorted(path for path in staging.rglob("*")
                   if path.is_file() and not any(part.startswith(".") for part in path.relative_to(staging).parts))
    size = sum(path.stat().st_size for path in files)
    if size > 19_000_000_000 or shutil.disk_usage(output.parent).free < size + 256 * 1024**2:
        raise OSError(f"Insufficient output space to package {size:,} bytes")
    with Path("/proc/meminfo").open() as handle:
        memory_kib = int(next(line.split()[1] for line in handle if line.startswith("MemAvailable:")))
    if memory_kib < 128 * 1024:
        raise OSError("Less than 128 MiB available RAM for streaming the archive")

    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for path in files:
            stored = path.stat().st_size > 16 * 1024**2 or path.suffix in (".pt", ".npy")
            archive.write(path, path.relative_to(staging), compress_type=ZIP_STORED if stored else ZIP_DEFLATED)


def command(args, cwd, name, timeout=600, env=None):
    """Capture setup output without a long silent install, clone or library import."""
    start = monotonic()
    position = 0
    with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            while True:
                remaining = timeout - (monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError(f"{name} timed out after {timeout}s")
                try:
                    output, _ = process.communicate(timeout=min(30, remaining))
                except subprocess.TimeoutExpired as error:
                    output = error.output or b""
                    print(f"{name}: active, elapsed {monotonic() - start:.0f}s of {timeout}s guard", flush=True)
                if len(output) > position:
                    print(output[position:].decode(errors="replace"), end="", flush=True)
                    position = len(output)
                if process.returncode is not None:
                    if process.returncode:
                        raise RuntimeError(f"{name} exited with code {process.returncode}")
                    return output.decode(errors="replace")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def clone_project(checkout, snapshot, config):
    """Fetch the published base when reachable, or clone the embedded Phase 2 source."""
    env = {
        **os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "/bin/false",
    }
    init = ["git", "init", "--quiet", "--template=", "--initial-branch=phase2"]
    command(init, checkout, "Initialize project checkout", env=env)
    revision = config["revision"]
    try:
        command(["git", "fetch", "--no-tags", "--depth", "1", config["repository"], revision],
                checkout, "Fetch pinned GitHub commit anonymously", timeout=45, env=env)
        origin = "github"
    except (RuntimeError, TimeoutError):
        print("GitHub checkout unavailable. Cloning the embedded Phase 2 source.", flush=True)
        commit_env = {
            **env,
            "GIT_AUTHOR_NAME": "Phase 2 notebook", "GIT_COMMITTER_NAME": "Phase 2 notebook",
            "GIT_AUTHOR_EMAIL": "phase2@localhost", "GIT_COMMITTER_EMAIL": "phase2@localhost",
            "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
        }
        command(init, snapshot, "Initialize embedded source repository", env=env)
        command(["git", "add", "--all"], snapshot, "Stage embedded project files", env=env)
        command(["git", "commit", "--quiet", "-m", f"Phase 2 source from project base {revision}"],
                snapshot, "Commit embedded project snapshot locally", env=commit_env)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=snapshot,
                                           env=env, text=True, timeout=30).strip()
        command(["git", "fetch", "--quiet", "--no-tags", str(snapshot), revision],
                checkout, "Clone embedded project snapshot", env=env)
        origin = "embedded"
    command(["git", "checkout", "--quiet", "--detach", revision], checkout, "Check out project source", env=env)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout,
                                   env=env, text=True, timeout=30).strip()
    if head != revision:
        raise ValueError("Project checkout differs from the selected source revision")
    return {"origin": origin, "checkout_revision": head, "project_base_revision": config["revision"]}


def configure_environment(checkout, scratch):
    pinned = {package: version(package) for package in ("torch", "torchvision", "torchaudio")}
    numbers = tuple(int(part) for part in pinned["torch"].split(".")[:2])
    if numbers < (2, 6):
        raise RuntimeError("Use a Kaggle image with preinstalled PyTorch 2.6+ for safe resume inspection.")
    lock = scratch / "torch-constraints.txt"
    lock.write_text("".join(f"{package}=={value}\n" for package, value in pinned.items()))
    command([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
             "-c", str(lock), "-r", str(checkout / "requirements-phase2.txt")],
            checkout, "Install Phase 2 dependencies", timeout=720)
    fresh_check = (
        "import importlib.metadata as m, json, torch; "
        f"assert {{p:m.version(p) for p in {list(pinned)!r}}} == {pinned!r}; "
        "assert torch.cuda.is_available() and torch.cuda.device_count() == 2; "
        "assert all('T4' in torch.cuda.get_device_name(i) for i in range(2)); "
        "print(json.dumps({'torch':str(torch.__version__),'cuda':torch.version.cuda,"
        "'cudnn':torch.backends.cudnn.version(),"
        "'gpus':[torch.cuda.get_device_name(i) for i in range(2)],"
        "'packages':{d.metadata['Name']:d.version for d in m.distributions() if d.metadata['Name']}}))"
    )
    runtime = subprocess.check_output([sys.executable, "-c", fresh_check], cwd=checkout, text=True, timeout=60)
    (scratch / "environment.json").write_text(json.dumps({
        "torch_packages": pinned, "python": sys.version,
        "cuda_check": json.loads(runtime.strip().splitlines()[-1]), "cpu_count": os.cpu_count(),
    }, indent=2))


def clone_model(checkout, model):
    directory = {"mednext": "MedNeXt", "segmate": "SegMate", "swin_unetr": "MONAI"}[model]
    bootstrap = (
        "import json; from scripts.bootstrap_models import REPO, MANIFEST, clone; "
        "root=REPO/'third_party'; root.mkdir(exist_ok=True); "
        f"clone(root,next(row for row in json.loads(MANIFEST.read_text()) if row['directory']=={directory!r}))"
    )
    command([sys.executable, "-c", bootstrap], checkout, f"Fetch pinned {directory}", timeout=360)


def launch_kaggle(config, packed_source):
    begun = monotonic()
    working, inputs = Path("/kaggle/working"), Path("/kaggle/input")
    if not working.is_dir() or not inputs.is_dir():
        raise RuntimeError("Open the notebook on Kaggle and attach the Phase 2 NIH dataset.")
    if config["mode"] not in ("probe", "train"):
        raise ValueError("MODE must be probe or train")
    folds = config["folds"]
    if not folds or len(set(folds)) != len(folds) or any(type(fold) is not int or fold not in range(5) for fold in folds):
        raise ValueError("FOLDS must contain distinct frozen fold IDs from 0 through 4")
    result = working / "results.zip"
    if result.exists():
        raise FileExistsError("Download the existing results.zip, then start a fresh session.")
    with TemporaryDirectory(prefix="attention-phase2-") as spool:
        spool = Path(spool)
        status = {"state": "setup", "model": config["model"], "folds": folds, "mode": config["mode"]}
        main_log = spool / "notebook.log"
        (spool / "session-config.json").write_text(json.dumps(config, indent=2))
        try:
            with main_log.open("w", buffering=1) as log, redirect_stdout(Tee(sys.stdout, log)), \
                    redirect_stderr(Tee(sys.stderr, log)):
                try:
                    cards = command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], spool, "Check GPU T4 x2", timeout=30)
                    names = cards.strip().splitlines()
                    if len(names) != 2 or any(not re.search(r"\bT4\b", card) for card in names):
                        raise ValueError("In Kaggle notebook settings choose GPU T4 x2.")
                    if shutil.disk_usage(spool).free < 6 * 1024**3:
                        raise OSError("At least 6 GiB of scratch disk is needed before staging NIH")
                    raw = zlib.decompress(b64decode(packed_source))
                    if sha256(raw).hexdigest() != config["source_sha"]:
                        raise ValueError("Notebook embedded source digest mismatch")
                    overlay = json.loads(raw)
                    arch_code = spool / "source"
                    for name, content in overlay.items():
                        path = arch_code / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(content)
                    with TemporaryDirectory(prefix=".attention-phase2-", dir=working) as folder:
                        checkout = Path(folder)
                        provenance = clone_project(checkout, arch_code, config)
                        (spool / "project-checkout.json").write_text(json.dumps(provenance, indent=2))
                        for name in overlay:
                            path = checkout / name
                            path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(arch_code / name, path)
                        configure_environment(checkout, spool)
                        clone_model(checkout, config["model"])
                        sys.path.insert(0, str(checkout))
                        try:
                            from phase2.kaggle_session import run

                            # Plan for packaging five minutes before the 11.5-hour guard.
                            run(spool, inputs, config, begun + 11.5 * 3600 - 300, zip_results)
                        finally:
                            sys.path.remove(str(checkout))
                    status["state"] = "returned"
                except BaseException as error:
                    status["state"] = "failed"
                    status["error"] = str(error)
                    traceback.print_exc()
                    raise
        finally:
            status["elapsed_seconds"] = monotonic() - begun
            (spool / "session-status.json").write_text(json.dumps(status, indent=2))
            partial = working / ".results-in-progress.zip"
            try:
                zip_results(spool, partial)
                partial.rename(result)
            finally:
                partial.unlink(missing_ok=True)
            print(f"Download {result} ({result.stat().st_size:,} bytes).", flush=True)
