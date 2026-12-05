from typing import NamedTuple

import torch
from torch import Tensor


class DatasetOutput(NamedTuple):
    conversation: list | None
    answer: str | None
    image_ff: Tensor | None
    image_ff_org_size: Tensor | None
    waypoints: list[tuple[float, float]] | None
    waypoints_1d: list[tuple[float, float]] | None
    path: str | None
    target_points: list[tuple[float, float]] | None
    speed: float | None
    placeholder_values: dict | None
    measurement_path: str | None
    dataset: str | None
    qa_templates: tuple[str, str] | None = None
    eval_infos: dict | None = None


class LanguageLabel(NamedTuple):
    phrase_ids: Tensor  # [B, max(len(tokens))] int64
    phrase_valid: Tensor  # [B, max(len(tokens))] bool, valid, true => is fed into model
    phrase_mask: Tensor  # [B, max(len(tokens))] bool, mask, true => takes part in loss
    placeholder_values: list
    language_string: list
    loss_masking: Tensor


class DrivingOutput(NamedTuple):
    waypoints: Tensor  # [B, F, 2] float32
    # Auxiliary outputs (MUST be at the end):
    language_tokens: Tensor  # [B, max(len(tokens))]
    trajectory_tokens: Tensor  # [B, F, max(len(tokens))]


class TrainingOutput(NamedTuple):
    loss: Tensor  # [] floating
    loss_averages: dict[str, Tensor]  # [] floating
    loss_values: dict[str, Tensor]  # [B] floating
    loss_counts: dict[str, Tensor]  # [B] int64

    driving_output: DrivingOutput | None = None


class DrivingInput(NamedTuple):
    camera_images: (
        torch.Tensor
    )  # [B, T, N, C, H, W] uint8 [0, 255]  ff, fl ,fr, 2048 x 1280
    image_sizes: torch.Tensor
    camera_intrinsics: torch.Tensor  # [B, N, 3, 3] float32
    camera_extrinsics: torch.Tensor  # [B, N, 4, 4] float32
    vehicle_speed: torch.Tensor  # [B, S] float32 ms
    target_point: torch.Tensor  # [B, 2] float32
    prompt: LanguageLabel
    prompt_inference: LanguageLabel


class DrivingLabel(NamedTuple):
    waypoints: Tensor  # [B, F, 2] 11 future waypoints 0.2s apart
    path: Tensor
    answer: LanguageLabel
    image_ff_org: Tensor
    eval_infos: dict | None = None


class DrivingExample(NamedTuple):
    driving_input: DrivingInput
    driving_label: DrivingLabel
    run_id: list[str]
    qa_templates: tuple[str, str] | None = None
