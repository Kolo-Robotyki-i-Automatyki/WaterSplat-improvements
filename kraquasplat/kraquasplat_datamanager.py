# kraquasplat_datamanager.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple, Type, Literal, Union, Optional

import numpy as np
import torch

from nerfstudio.data.datamanagers.full_images_datamanager import (
    FullImageDatamanager,
    FullImageDataManagerConfig,
)
from nerfstudio.configs.dataparser_configs import AnnotatedDataParserUnion
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.cameras.cameras import Cameras


@dataclass
class KraquasplatDatamanagerConfig(FullImageDataManagerConfig):
    _target: Type = field(default_factory=lambda: KraquasplatDatamanager)
    dataparser: AnnotatedDataParserUnion = field(default_factory=NerfstudioDataParserConfig)

    # Where the precomputed maps live (expected layout: <root>/<split>/<index>.<ext>)
    complexity_map_path: Optional[Path] = None
    complexity_map_ext: str = ".npy"  # e.g., ".npy" or ".pt"
    use_complexity_maps: bool = True
    # dtype/precision for maps once attached to the batch
    map_dtype: Literal["float32", "float16"] = "float32"

class KraquasplatDatamanager(FullImageDatamanager):
    config: KraquasplatDatamanagerConfig

    def __init__(
        self,
        config: KraquasplatDatamanagerConfig,
        device: Union[torch.device, str] = "cpu",
        test_mode: Literal["test", "val", "inference"] = "val",
        world_size: int = 1,
        local_rank: int = 0,
        **kwargs,
    ):
        super().__init__(
            config=config, device=device, test_mode=test_mode, world_size=world_size, local_rank=local_rank, **kwargs
        )
        # lazy caches for maps in cached-image modes
        self._map_cache_train: Dict[int, torch.Tensor] = {}
        self._map_cache_eval: Dict[int, torch.Tensor] = {}

    # -------- internals: load & align precomputed maps --------
    def _map_path_for_index(self, split: Literal["train", "eval"], idx: int) -> Optional[Path]:
        """Resolve <root>/<split>/<idx>.<ext> if configured."""
        root = self.config.complexity_map_path
        if root is None:
            return None
        return (root / split / f"{idx}{self.config.complexity_map_ext}").resolve()

    def _load_precomputed_map(self, split: Literal["train", "eval"], idx: int) -> Optional[torch.Tensor]:
        """Load precomputed map for image idx or return None if missing."""
        path = self._map_path_for_index(split, idx)
        if path is None or not path.exists():
            return None
        if path.suffix == ".npy":
            arr = np.load(path)  # expected shape [H, W] or [H, W, 1]
            t = torch.from_numpy(arr)
        elif path.suffix == ".pt":
            t = torch.load(path, map_location="cpu")
        else:
            # add your own loader if you use .png/.exr etc.
            raise ValueError(f"Unsupported map file extension: {path.suffix}")

        # Keep on CPU for now; we’ll move/convert later
        return t

    def _postprocess_map_to_match_image(self, cmap: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Ensure dtype/device and [H, W] resolution to match the already-undistorted image."""
        # shape to [H, W]
        if cmap.ndim == 3 and cmap.shape[-1] == 1:
            cmap = cmap[..., 0]
        if cmap.ndim == 3 and cmap.shape[0] in (1, 3):  # (C, H, W) -> reduce or pick channel
            cmap = cmap.mean(dim=0)
        if cmap.ndim != 2:
            raise ValueError(f"Complexity map must be 2D; got shape {tuple(cmap.shape)}")

        H, W = int(image.shape[0]), int(image.shape[1])
        if cmap.shape[0] != H or cmap.shape[1] != W:
            # Use nearest (or bilinear if you prefer smoothing)
            cmap = torch.nn.functional.interpolate(
                cmap.unsqueeze(0).unsqueeze(0), size=(H, W), mode="nearest"
            ).squeeze(0).squeeze(0)

        desired_dtype = torch.float16 if self.config.map_dtype == "float16" else torch.float32
        cmap = cmap.to(dtype=desired_dtype, device=image.device, non_blocking=True)
        return cmap

    def _attach_precomputed_map(
        self, split: Literal["train", "eval"], camera: Cameras, data: Dict
    ) -> Tuple[Cameras, Dict]:
        """Attach precomputed map to 'data' as data['complexity_map'] if available."""
        if not self.config.use_complexity_maps:
            return camera, data

        # Prefer index stored by the base class (it sets cam_idx in metadata)
        idx: Optional[int] = None
        if camera.metadata and "cam_idx" in camera.metadata:
            idx = int(camera.metadata["cam_idx"])
        # Fallbacks (depends on dataset): some streams may include image_idx or path in 'data'
        if idx is None and "image_idx" in data:
            idx = int(data["image_idx"])

        if idx is None:
            # Without a stable index we can’t resolve a precomputed file path deterministically.
            # You can extend this to derive idx from data['image_path'] → your own mapping.
            return camera, data

        # Use cache for non-disk modes
        cache = self._map_cache_train if split == "train" else self._map_cache_eval
        if idx in cache:
            data["complexity_map"] = cache[idx]
            return camera, data

        # Load and align to the **already-undistorted/resized** image tensor
        img = data.get("image", None)
        if img is None:
            return camera, data

        cmap = self._load_precomputed_map(split, idx)
        if cmap is None:
            # Silently skip if missing; or raise if you want strict behavior
            return camera, data

        cmap = self._postprocess_map_to_match_image(cmap, img)
        data["complexity_map"] = cmap

        # cache only when images are cached in RAM/GPU (not disk streaming)
        if self.config.cache_images != "disk":
            cache[idx] = cmap
        return camera, data

    # -------- overrides: keep base behavior; just add the map --------
    def next_train(self, step: int) -> Tuple[Cameras, Dict]:
        camera, data = super().next_train(step)
        return self._attach_precomputed_map("train", camera, data)

    def next_eval(self, step: int) -> Tuple[Cameras, Dict]:
        camera, data = super().next_eval(step)
        return self._attach_precomputed_map("eval", camera, data)

    # Disk mode: run in the worker so the map is attached even when streaming from disk.
    # We only *load* precomputed maps (no compute-on-the-fly).
    def custom_image_processor(self, camera: Cameras, data: Dict) -> Tuple[Cameras, Dict]:
        if not self.config.use_complexity_maps or self.config.cache_images != "disk":
            return camera, data
        # In disk mode, ensure an index exists. If not, adjust your ImageBatchStream to include one,
        # or derive idx from file name here.
        idx = None
        if camera.metadata and "cam_idx" in camera.metadata:
            idx = int(camera.metadata["cam_idx"])
        elif "image_idx" in data:
            idx = int(data["image_idx"])

        if idx is None:
            return camera, data

        img = data.get("image", None)
        if img is None:
            return camera, data

        cmap = self._load_precomputed_map("train", idx)  # stream is used for train/eval; adjust split if needed
        if cmap is None:
            return camera, data

        data["complexity_map"] = self._postprocess_map_to_match_image(cmap, img)
        return camera, data
