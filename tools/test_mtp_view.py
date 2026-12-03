#!/usr/bin/env python3
"""scripts/mtp_view.py builds the MTP_DISTILLED=1 checkpoint folder from a snapshot and a finished NVFP4 sidecar.

Checks on tiny fake safetensors files: the 4,634 MTP names come from the sidecar and sort first, every other file of
the snapshot is linked, nothing in the snapshot is touched, a finished folder is reused, and a sidecar tensor of another
shape or a snapshot without an MTP name is refused. The sidecar is made here, so the .pt conversion (torch) never runs.

Usage: tools/test_mtp_view.py        (standard library only; no GPU, no Docker, no download)
"""
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("mtp_view", ROOT / "scripts" / "mtp_view.py")
mv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv)
WANT = mv.expected_keys()


def safetensors(path: Path, tensors: dict) -> None:
    """tensors: name -> (dtype, shape); the data is zeros."""
    head, off = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(head).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(off))


def make_snapshot(snap: Path, names: list) -> dict:
    stock = {n: ("U8", (2, 2)) for n in names}
    other = {"model.language_model.layers.0.mlp.gate.weight": ("BF16", (2, 2))}
    safetensors(snap / "tensors" / "model-00001-of-00002.safetensors", {**stock, **other})
    safetensors(snap / "tensors" / "model-00002-of-00002.safetensors", {"lm_head.weight": ("BF16", (2, 2))})
    wm = {n: "tensors/model-00001-of-00002.safetensors" for n in [*names, *other]}
    wm["lm_head.weight"] = "tensors/model-00002-of-00002.safetensors"
    (snap / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1}, "weight_map": wm}))
    (snap / "config.json").write_text("{}")
    return stock


def run(snap: Path, side: Path, view: Path) -> subprocess.CompletedProcess:
    # the .pt arguments are never read while the sidecar holds every name
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "mtp_view.py"), str(snap), "body.pt", "w3exp.pt",
                           str(side), str(view)], capture_output=True, text=True)


def main() -> int:
    fails = []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            fails.append(what)

    check(len(WANT) == 26 + 512 * 9, f"{len(WANT)} names: the 26 body tensors and 512 experts' three projections with scales")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        snap, view = tmp / "hub" / "snap", tmp / "tensorfold-qwen38" / "view"
        stock = make_snapshot(snap, WANT)
        side = tmp / "tensorfold-qwen38" / "mtp" / "mtp-distilled-nvfp4.safetensors"
        safetensors(side, stock)
        before = sorted(str(p.relative_to(snap)) for p in snap.rglob("*"))
        index_before = (snap / "model.safetensors.index.json").read_text()

        r = run(snap, side, view)
        check(r.returncode == 0, f"builds the view ({r.stderr.strip() or r.stdout.strip()})")
        wm = json.loads((view / "model.safetensors.index.json").read_text())["weight_map"]
        rel = "tensors/00-mtp-distilled-nvfp4.safetensors"
        check(all(wm[k] == rel for k in WANT), "every MTP name maps to the sidecar")
        check(wm["lm_head.weight"] == "tensors/model-00002-of-00002.safetensors", "other names keep their stock shard")
        check(sorted(set(wm.values()))[0] == rel, "the sidecar sorts first")
        check((view / rel).resolve() == side.resolve(), "the sidecar is linked")
        check((view / "config.json").resolve() == (snap / "config.json").resolve(), "the snapshot's other files are linked")
        check(sorted(str(p.relative_to(snap)) for p in snap.rglob("*")) == before, "no file added to the snapshot")
        check((snap / "model.safetensors.index.json").read_text() == index_before, "the snapshot's index is unchanged")

        r = run(snap, side, view)
        check(r.returncode == 0 and "already built" in r.stdout, "a finished view is reused")

        bad_side = tmp / "bad" / "mtp-distilled-nvfp4.safetensors"
        safetensors(bad_side, {**stock, WANT[0]: ("U8", (2, 3))})
        r = run(snap, bad_side, tmp / "bad" / "view")
        check(r.returncode != 0 and WANT[0] in r.stderr, "a sidecar tensor of another shape is refused")

        lean = tmp / "lean" / "snap"
        make_snapshot(lean, WANT[1:])
        r = run(lean, side, tmp / "lean" / "view")
        check(r.returncode != 0 and "index has no" in r.stderr, "a snapshot without an MTP name is refused")

    print("all passed" if not fails else f"FAIL {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
