from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Lens:
    size: tuple
    k: np.ndarray
    d: np.ndarray
    fisheye: bool

    @classmethod
    def from_calibration(cls, cal, size):
        """OpenCV K and distortion for the exact capture/export mode, resized without cropping."""
        shape = cal["image_shape"]
        scale = np.array(size, float) / [shape["width"], shape["height"]]
        k = np.array(cal["K"], float)
        d = np.asarray(cal["dist_coeffs"] or [], float).reshape(-1)
        model = cal["camera_model"]
        lengths = {"pinhole": (0, 4, 5, 8), "fisheye": (4,)}
        if model not in lengths or len(d) not in lengths[model]:
            raise ValueError("Unsupported projection or coefficient count")
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or not np.isfinite(d).all()
            or not np.isfinite(scale).all()
            or min(scale) <= 0
            or min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1]
            or k[1, 0]
            or not np.array_equal(k[2], [0, 0, 1])
        ):
            raise ValueError("Expected finite, zero-skew OpenCV intrinsics")
        k[0, 0] *= scale[0]
        k[1, 1] *= scale[1]
        k[:2, 2] = (k[:2, 2] + 0.5) * scale - 0.5
        return cls(tuple(size), k, d, model == "fisheye")

    def intrinsics(self):
        return dict(
            image_size_px=list(self.size),
            focal_px=self.k.diagonal()[:2].tolist(),
            principal_px=self.k[:2, 2].tolist(),
        )

    def image(self, image):
        if image.shape[:2] != self.size[::-1]:
            raise ValueError("Image size differs from lens profile")
        if self.fisheye:
            return cv2.fisheye.undistortImage(
                image, self.k, self.d, Knew=self.k, new_size=self.size
            )
        return cv2.undistort(image, self.k, self.d) if self.d.size else image

    def points(self, pixels):
        """Project camera rays onto K. Keep indices aligned and mark unusable points with None."""
        if not len(pixels):
            return []
        raw = np.asarray(pixels, float).reshape(-1, 1, 2)
        xy = raw
        if self.d.size:
            inverse = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
            xy = inverse(raw, self.k, self.d, P=self.k)
        valid = ((raw >= 0) & (raw < self.size) & (xy >= 0) & (xy < self.size)).all(axis=(1, 2))
        return [p.tolist() if keep else None for p, keep in zip(xy[:, 0], valid)]

    def path(self, selected):
        points = self.points(list(selected.values()))
        return {i: p for i, p in zip(selected, points) if p is not None}

    def candidates(self, frames, selected):
        if not self.d.size:
            return frames, selected
        pixels = [blob[:2] for frame in frames for blob in frame]
        points = iter(self.points(pixels))
        # Keep native WASB scores and empty frames. Transform the greedy prior too.
        mapped = [
            [[*p, score] for _, _, score in frame if (p := next(points)) is not None]
            for frame in frames
        ]
        return mapped, self.path(selected)
