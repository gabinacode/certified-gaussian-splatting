"""Shared frozen scene and source imports for the continuous-camera experiment."""

import os
from pathlib import Path
import sys
import json
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT.parent / "external"
os.environ.setdefault("XDG_DATA_HOME", str(ROOT / "runtime"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime/matplotlib"))
sys.path[:0] = [
    str(EXTERNAL / "vendor"),
    str(EXTERNAL / "upstream"),
    str(EXTERNAL / "upstream/scripts"),
]
from scripts.render_models import GsplatRGB
from scripts.utils_transform import pose_to_matrix

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from auto_LiRPA.perturbations import PerturbationLinear


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_scene(resolution=16, pose_index=0):
    dev = device()
    safe = [
        np.dtype,
        np._core.multiarray.scalar,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(
            EXTERNAL / "assets/scene/mini_line.ckpt",
            map_location="cpu",
            weights_only=True,
        )
    pipeline = ckpt["pipeline"]

    def get(name):
        return (
            pipeline["_model.gauss_params." + name]
            .detach()
            .to(device=dev, dtype=torch.float64)
        )

    scene = dict(
        means=get("means"),
        quats=get("quats"),
        opacities=get("opacities").sigmoid(),
        scales=get("scales").exp(),
        colors=get("features_dc").sigmoid(),
    )
    calibration = json.loads(
        (EXTERNAL / "assets/scene/dataparser_transforms.json").read_text()
    )
    transform = torch.tensor(
        calibration["transform"] + [[0, 0, 0, 1]], dtype=torch.float64, device=dev
    )
    scale = torch.tensor(calibration["scale"], dtype=torch.float64, device=dev)
    data = json.loads((EXTERNAL / "upstream/configs/mini_line/traj.json").read_text())[
        pose_index
    ]["pose"]
    rot = torch.tensor(
        Rotation.from_euler("ZYX", data[3:]).as_matrix(),
        dtype=torch.float64,
        device=dev,
    )
    pose = pose_to_matrix(
        torch.tensor([data[:3]], dtype=torch.float64, device=dev), rot, transform, scale
    )
    camera = dict(
        width=resolution,
        height=resolution,
        fx=216 * resolution / 256,
        fy=216 * resolution / 256,
    )
    # Scale the source's 8-pixel footprint cap with the image intrinsics.
    renderer = GsplatRGB(
        camera,
        scene,
        0.01,
        100.0,
        torch.ones(resolution, resolution, 3, dtype=torch.float64, device=dev),
        8 * resolution / 256,
        64,
    )
    renderer.sort_gauss(pose)
    return renderer, pose, float(scale), len(scene["means"])
