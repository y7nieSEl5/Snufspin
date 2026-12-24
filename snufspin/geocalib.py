"""Optional GeoCalib estimates for fixed-camera video samples."""

from pathlib import Path

import cv2
import numpy as np

from .calibration import Intrinsics
from .tracking import file_sha256


def estimate_intrinsics(frames, device, weights=None, *, radial=False):
    """Return median intrinsics and camera-frame up in decoded pixels and its model provenance."""
    import torch

    try:
        from geocalib import GeoCalib
    except ModuleNotFoundError as error:
        if error.name != "geocalib":
            raise
        raise ValueError("install GeoCalib to estimate intrinsics, or pass --intrinsics") from error

    matrices, directions, coefficients = [], [], []
    model_name = "simple_radial" if radial else "pinhole"
    checkpoint_name = "distorted" if radial else "pinhole"
    # GeoCalib initializes its matrix decomposition from the CPU generator,
    # including when the image is on an accelerator.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        model = GeoCalib(weights=str(weights) if weights is not None else checkpoint_name).to(device).eval()
        for bgr in frames.values():
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255
            result = model.calibrate(image, camera_model=model_name)
            directions.append(result["gravity"].vec3d[0].cpu().numpy())
            if radial:
                coefficients.append(result["camera"].k1[0].item())
            matrices.append(result["camera"].K[0].cpu().numpy())

    checkpoint = weights if weights is not None else Path(torch.hub.get_dir()) / f"geocalib/{checkpoint_name}.tar"
    up = np.median(directions, axis=0)
    distortion = [np.median(coefficients), 0, 0, 0] if radial else None
    return Intrinsics(np.median(matrices, axis=0), distortion), {
        "camera_up": (up / np.linalg.norm(up)).tolist(),
        "intrinsics_method": f"geocalib_{model_name}_median",
        "intrinsics_weights_sha256": file_sha256(checkpoint),
    }
