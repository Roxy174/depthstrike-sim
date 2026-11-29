"""Stage a local Win64 Unity build with a relocatable Astra runtime."""

import argparse
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parent.parent


def extended_path(path):
    value = str(path)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def installed_requirements():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    extras = project["optional-dependencies"]
    pending = [*project["dependencies"], *extras["astra"], *extras["arm-runtime"]]
    selected = {}
    for spec in pending:
        requirement = Requirement(spec)
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        package = selected.get(name) or distribution(requirement.name)
        if package.version not in requirement.specifier:
            raise ValueError(f"{requirement} is required, but {package.version} is installed")
        if name not in selected:
            selected[name] = package
            pending.extend(package.requires or ())
    return selected


def package_python(runtime):
    base = Path(sys.base_prefix)
    target = runtime / "python"
    target.mkdir()
    for file in (base / "python.exe", base / "python312.dll"):
        shutil.copy2(file, target)
    for pattern in ("python3.dll", "vcruntime*.dll", "msvcp140*.dll", "LICENSE*txt"):
        for source in base.glob(pattern):
            shutil.copy2(source, target)
    shutil.copytree(base / "Lib", target / "Lib", ignore=shutil.ignore_patterns(
        "site-packages", "test", "tests", "idlelib", "tkinter", "__pycache__", "*.pyc"))
    shutil.copytree(base / "DLLs", target / "DLLs", ignore=shutil.ignore_patterns("_test*", "_tkinter.pyd"))
    for pattern in ("bz2*.dll", "bzip2.dll", "libbz2.dll", "ffi*.dll", "libcrypto*.dll", "libssl*.dll",
                    "sqlite3.dll", "liblzma.dll", "zlib*.dll", "zstd.dll", "expat.dll", "libexpat.dll"):
        for source in (base / "Library/bin").glob(pattern):
            shutil.copy2(source, target)

    packages = installed_requirements()
    site = target / "Lib/site-packages"
    for package in packages.values():
        location = Path(package.locate_file("")).resolve()
        for relative in package.files or ():
            source = Path(package.locate_file(relative)).resolve()
            if not source.is_relative_to(location) or not source.is_file() or source.suffix in {".pyc", ".pth"}:
                continue
            destination = extended_path(site / source.relative_to(location))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extended_path(source), destination)
    # Isolate imports from the developer's registry, Python installs and PYTHONPATH.
    (target / "python312._pth").write_text(".\nDLLs\nLib\nLib/site-packages\n../src\n", encoding="ascii")
    return {name: package.version for name, package in sorted(packages.items())}


def validate_runtime(runtime):
    command = """
import ctypes
from pathlib import Path
import cv2, mediapipe, numpy, onnxruntime, PIL, cv2_enumerate_cameras
from depthstrike import unity_worker
from depthstrike.arm_predictor import ArmPredictor
from depthstrike.config import load_config
from depthstrike.hand import HandEstimator
from depthstrike.pose import PoseEstimator
root = Path.cwd().resolve()
for module in (cv2, mediapipe, numpy, onnxruntime, PIL, cv2_enumerate_cameras, unity_worker):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
pose = PoseEstimator(load_config('configs/intercept.json'))
try:
    hand = HandEstimator(Path('models/hand_landmarker.task'))
    hand.close()
    ArmPredictor(Path('models/astra_elbow_motion'))
    ctypes.CDLL(str(root / '.cache/openni2/OpenNI2.dll'))
finally:
    pose.close()
"""
    system = Path(os.environ["SystemRoot"])
    env = {**os.environ, "PATH": os.pathsep.join(map(str, (system / "System32", system))),
           "PYTHONHOME": str(runtime / "no-python-home"), "PYTHONPATH": str(runtime / "no-python-path")}
    subprocess.run([str(runtime / "python/python.exe"), "-B", "-X", "utf8", "-c", command],
                   cwd=runtime, env=env, check=True, timeout=45)


def package(player, output):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise ValueError("Run this with the project's Windows x64 Python 3.12 environment")
    if not (player / "AngryGroupmates.exe").is_file() or not (player / "AngryGroupmates_Data/Managed/Assembly-CSharp.dll").is_file():
        raise FileNotFoundError("The Win64 Unity player is missing. Build it before packaging.")
    if output.exists() or output.is_relative_to(player) or player.is_relative_to(output):
        raise ValueError("The package destination needs to be a new directory separate from the source build")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="depthstrike-stage-") as stage:
        target = Path(stage) / output.name
        shutil.copytree(player, target, ignore=shutil.ignore_patterns("runtime", "DepthStrikeRuntime.json", "*DoNotShip*"))
        runtime = target / "runtime"
        shutil.copytree(ROOT / "src/depthstrike", runtime / "src/depthstrike",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("configs/intercept.json", "models/pose_landmarker_lite.task", "models/hand_landmarker.task"):
            destination = runtime / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        for folder in ("models/astra_elbow_motion", ".cache/openni2"):
            shutil.copytree(ROOT / folder, runtime / folder)
        versions = package_python(runtime)
        validate_runtime(runtime)
        manifest = {"root": "runtime", "python": "python/python.exe", "packages": versions}
        (target / "DepthStrikeRuntime.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        target.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--player", type=Path, default=ROOT / "outputs/product-player/main")
    args = parser.parse_args()
    package(args.player.resolve(), args.output.resolve())
    print(args.output.resolve() / "AngryGroupmates.exe")


if __name__ == "__main__":
    main()
