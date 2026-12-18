"""Grad-CAM explainability generator for PyTorch CNN backbones (EfficientNet / ResNet)."""

from __future__ import annotations

from typing import Any

import numpy as np


class GradCAM:
    """Computes class-discriminative localization maps from a target convolutional layer."""

    def __init__(self, model: Any, target_layer: Any) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Any = None
        self.gradients: Any = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: Any, _inputs: Any, output: Any) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: Any, _grad_input: Any, grad_output: Any) -> None:
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: Any, target_index: int) -> np.ndarray:
        """Run forward/backward pass and return a normalized [0, 1] 2D activation map."""
        import torch

        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if logits.ndim == 2 and logits.shape[1] == 1:
            score = logits[0, 0] if target_index == 1 else -logits[0, 0]
        else:
            score = logits[0, target_index]

        score.backward()

        if self.activations is None or self.gradients is None:
            return np.zeros((7, 7), dtype=np.float32)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam)
        cam_np = cam.cpu().numpy().astype(np.float32)

        max_val = float(cam_np.max())
        min_val = float(cam_np.min())
        if max_val - min_val > 1e-8:
            cam_np = (cam_np - min_val) / (max_val - min_val)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()
