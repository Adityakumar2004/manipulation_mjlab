"""Generate tuned_gen3_gripper_torque.xml with sysid-optimised joint parameters.

Reads best_params.npz and injects per-joint frictionloss, armature, damping
directly onto each joint element, overriding the class defaults.

Usage (from sysid/ directory):
    python cma_es/make_tuned_xml.py
    python cma_es/make_tuned_xml.py --params cma_es/best_params.npz --out cma_es/tuned_gen3_gripper_torque.xml
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_ASSETS_DIR = Path(__file__).parent.parent.parent / "src/kinova_tasks/assets/kinova_gen3"
_SRC_XML    = _ASSETS_DIR / "xmls" / "gen3_gripper_torque.xml"
_DEFAULT_PARAMS = Path(__file__).parent / "best_params.npz"
_DEFAULT_OUT    = _ASSETS_DIR / "xmls" / "tuned_gen3_gripper_torque.xml"

ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default=str(_DEFAULT_PARAMS))
    parser.add_argument("--out",    default=str(_DEFAULT_OUT))
    args = parser.parse_args()

    # ── load params ───────────────────────────────────────────────────────────
    d            = np.load(args.params)
    frictionloss = d["frictionloss"]   # (7,)
    armature     = d["armature"]       # (7,)
    damping      = d["damping"]        # (7,)
    best_score   = float(d["best_score"])

    print(f"Loaded params from {args.params}")
    print(f"  best RMSE: {np.degrees(np.sqrt(best_score)):.4f} deg")
    print(f"\n{'Joint':<10} {'frictionloss':>14} {'armature':>10} {'damping':>10}")
    for j, name in enumerate(ARM_JOINT_NAMES):
        print(f"  {name:<8}  {frictionloss[j]:>14.4f} {armature[j]:>10.4f} {damping[j]:>10.4f}")

    # ── parse XML ─────────────────────────────────────────────────────────────
    ET.register_namespace("", "")
    tree = ET.parse(_SRC_XML)
    root = tree.getroot()

    # ── inject per-joint params ───────────────────────────────────────────────
    # Find every <joint name="joint_N"> element anywhere in worldbody
    joints_patched = 0
    for joint_elem in root.iter("joint"):
        name = joint_elem.get("name", "")
        if name not in ARM_JOINT_NAMES:
            continue
        j = int(name.split("_")[1]) - 1   # "joint_1" → index 0
        joint_elem.set("frictionloss", f"{frictionloss[j]:.6f}")
        joint_elem.set("armature",     f"{armature[j]:.6f}")
        joint_elem.set("damping",      f"{damping[j]:.6f}")
        joints_patched += 1

    if joints_patched != 7:
        raise RuntimeError(f"Expected to patch 7 joints, patched {joints_patched}")

    # ── update model name ─────────────────────────────────────────────────────
    root.set("model", "gen3_gripper_torque_tuned")

    # ── write output ──────────────────────────────────────────────────────────
    ET.indent(tree, space="  ")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out), encoding="unicode", xml_declaration=False)

    print(f"\nWrote tuned XML → {out}")


if __name__ == "__main__":
    main()
