"""Inspect a previous Symmetric run's baked geometry without starting Kit or PhysX.

Run with the Isaac Sim Python environment. With no argument, use the newest
Kit log containing the PhysX material-limit error. An explicit Kit log or
geometry.usdc path also works. Only authored schemas in the geometry library
are counted. Environment-root bindings and the live PhysX table are separate.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import sys


ERROR = "PxPhysics::createMaterial: limit of 64K materials reached"
GEOMETRY = re.compile(r"""(/[^'"\s]*?/contact_geometry_[\w-]+/geometry\.usdc)""")


def kit_dir():
    spec = importlib.util.find_spec("isaacsim")
    if spec and spec.origin:
        return Path(spec.origin).parent / "kit"
    return None


def latest_error_log(kit):
    roots = [Path.home() / ".nvidia-omniverse/logs/Kit", Path.home() / ".local/share/ov/logs/Kit"]
    if kit:
        roots.append(kit / "logs/Kit")
    logs = [p for root in roots for p in root.glob("*/*/kit_*.log")]
    for path in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True):
        with path.open(errors="replace") as stream:
            if any(ERROR in line for line in stream):
                return path
    raise SystemExit("No matching Kit log found. Pass the failed run's Kit log or geometry.usdc explicitly.")


def from_log(path):
    print("Kit log:", path)
    versions = {}
    files = set()
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.search(r"\[ext: (isaaclab|omni\.physx|isaacsim\.exp\.base)-([\d.]+)\]", line)
            if match:
                versions[match[1]] = match[2]
            if "contact_geometry_" in line:
                files.update(GEOMETRY.findall(line))
            if ERROR in line:
                print("First material error:", line.strip()[:220])
                break
    print("Logged extensions:", versions, flush=True)
    if len(files) != 1:
        raise SystemExit(f"Expected one geometry library before the error, found {len(files)}. Pass a file explicitly.")
    return Path(files.pop())


def inspect(path):
    from pxr import Sdf

    # Read just this layer, including 'over' prims, without resolving assets.
    layer = Sdf.Layer.OpenAsAnonymous(str(path))
    physical = []
    material_prims = 0

    def visit(key):
        nonlocal material_prims
        if not key.IsPrimPath():
            return
        prim = layer.GetPrimAtPath(key)
        material_prims += int(prim.typeName == "Material")
        if prim.HasInfo("apiSchemas"):
            schemas = set(prim.GetInfo("apiSchemas").GetAppliedItems())
            if schemas.intersection({"PhysicsMaterialAPI", "PhysxMaterialAPI"}):
                physical.append(str(key))

    layer.Traverse("/", visit)
    print("Geometry roots:", len(layer.rootPrims))
    print("Material prims:", material_prims)
    print("Prims with physics material schemas:", len(physical))
    for key in physical[:10]:
        print(" ", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args()
    kit = kit_dir()
    source = args.file or latest_error_log(kit)
    path = from_log(source) if source.suffix == ".log" else source
    if not path.is_file():
        raise SystemExit(f"Missing library {path}. Kit may remove its temporary file at shutdown.")
    if not importlib.util.find_spec("pxr"):
        # The pip distribution exposes USD via a Kit extension. Load only
        # that extension in a fresh interpreter, never import isaacsim.
        libs = [] if not kit else [
            p for pattern in ("data/Kit/*/*/exts/*/omni.usd.libs-*", "../extscache/omni.usd.libs-*")
            for p in kit.glob(pattern) if (p / "pxr/Sdf").is_dir()
        ]
        if not libs or os.environ.get("CONTACT_USD_INSPECT_CHILD"):
            raise SystemExit("No USD bindings found. Use the Isaac Sim Python environment or standalone pxr.")
        usd = max(libs, key=lambda p: p.stat().st_mtime)
        env = dict(os.environ, CONTACT_USD_INSPECT_CHILD="1")
        for name, entries in (("PYTHONPATH", [usd]), ("LD_LIBRARY_PATH", [usd / "bin", kit, kit / "kernel/plugins"])):
            env[name] = os.pathsep.join([str(p) for p in entries] + ([env[name]] if env.get(name) else []))
        os.execve(sys.executable, [sys.executable, "-B", __file__, str(path)], env)
    print("Geometry library:", path, flush=True)
    inspect(path)


if __name__ == "__main__":
    main()
