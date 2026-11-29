"""Optional adapters for upstream recognition checkpoints."""

from pathlib import Path

import numpy as np

from .motion_challenge import file_sha256


def _require_device(device, torch):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA recognition requires a working CUDA build of PyTorch")


def edge_tam_backbone(name, features):
    """Build the upstream backbone without its redundant ImageNet download."""
    from sam2.modeling.backbones.timm import TimmBackbone
    from timm import create_model
    from torch import nn

    backbone = TimmBackbone.__new__(TimmBackbone)
    nn.Module.__init__(backbone)
    backbone.body = create_model(
        name, pretrained=False, features_only=True, in_chans=3,
        out_indices=tuple(int(feature.removeprefix("layer")) for feature in features),
    )
    backbone.channel_list = backbone.body.feature_info.channels()[::-1]
    return backbone


class TapNextModel:
    def __init__(self, checkpoint, device):
        path = Path(checkpoint).resolve(strict=True)
        try:
            import torch
            from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        except ImportError as exc:
            raise RuntimeError("TAPNext++ requires Google's tapnet checkout, torch, torchvision and einops") from exc
        _require_device(device, torch)
        self.model = TAPNextPP.from_checkpoint(path, device=device, input_resolution=256)
        self.metadata = {"checkpoint_sha256": file_sha256(path), "device": device, "resolution": 256}

    def step(self, rgb, query, state):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        return self.model.track_frame(bgr, query_points_xy=query, state=state)


class EdgeTamModel:
    def __init__(self, checkpoint, device):
        path = Path(checkpoint).resolve(strict=True)
        try:
            import torch
            from hydra.errors import HydraException
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("EdgeTAM requires Meta's EdgeTAM sam2 checkout, torch and timm") from exc
        _require_device(device, torch)
        try:
            # The full checkpoint contains the backbone. Keep construction offline.
            model = build_sam2(
                "configs/edgetam.yaml", str(path), device=device, apply_postprocessing=False,
                hydra_overrides_extra=[
                    "model.image_encoder.trunk._target_=depthstrike.recognition_models.edge_tam_backbone",
                ],
            )
        except HydraException as exc:
            raise RuntimeError("EdgeTAM could not initialize its official image model") from exc
        self.torch = torch
        self.predictor = SAM2ImagePredictor(model)
        self.metadata = {"checkpoint_sha256": file_sha256(path), "device": device, "mode": "image_prompt"}

    def predict(self, rgb, prompts):
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
            try:
                masks, scores, _ = self.predictor.predict(
                    point_coords=prompts,
                    point_labels=np.ones(len(prompts), dtype=np.int32),
                    multimask_output=False,
                )
            finally:
                self.predictor.reset_predictor()
        return masks[0], float(scores[0])
