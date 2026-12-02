"""Teacher-to-student spatial attention KL divergence."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from .base import AdditiveReducer, spatial_sum, softmax_statistics


class KLStatistics(NamedTuple):
    student_maximum: torch.Tensor
    student_exponential_sum: torch.Tensor
    teacher_maximum: torch.Tensor
    teacher_exponential_sum: torch.Tensor
    teacher_log_score_sum: torch.Tensor
    teacher_student_product_sum: torch.Tensor


class AttentionKLDivergenceReducer(AdditiveReducer):
    """Return KL(normalized sigmoid teacher || spatial softmax student).

    Both inputs have identical NCHW shapes. The teacher branch is detached;
    each sample and channel is normalized independently over valid pixels.
    Fully masked samples return zero with zero gradients.
    """

    def __init__(self, teacher_temperature=1.0, accumulator_dtype=None, mask_resize=False, mask_resize_mode="nearest"):
        super().__init__(accumulator_dtype, mask_resize, mask_resize_mode)
        if teacher_temperature <= 0:
            raise ValueError("teacher_temperature must be positive")
        self.teacher_temperature = float(teacher_temperature)

    def compute_tile_statistics(self, *inputs, valid_mask=None):
        student, valid = self._values(inputs, valid_mask, 2)
        if inputs[1].shape != student.shape:
            raise ValueError("Student and teacher logits must have identical shapes")
        teacher_log_score = F.logsigmoid(inputs[1].detach().to(student.dtype) / self.teacher_temperature)
        student_maximum, student_sum, _ = softmax_statistics(student, student, valid)
        teacher_maximum, teacher_sum, teacher_log_sum = softmax_statistics(teacher_log_score, teacher_log_score, valid)
        shifted_teacher = torch.where(valid, teacher_log_score - teacher_maximum, torch.zeros_like(teacher_log_score))
        teacher_weights = torch.where(valid, shifted_teacher.exp(), torch.zeros_like(shifted_teacher))
        return KLStatistics(student_maximum, student_sum, teacher_maximum, teacher_sum,
                            teacher_log_sum, spatial_sum(teacher_weights * student))

    def _merge_statistics(self, left, right):
        left, right = KLStatistics(*left), KLStatistics(*right)
        student_maximum = torch.maximum(left.student_maximum, right.student_maximum)
        teacher_maximum = torch.maximum(left.teacher_maximum, right.teacher_maximum)
        left_student_scale = (left.student_maximum - student_maximum).exp()
        right_student_scale = (right.student_maximum - student_maximum).exp()
        left_teacher_scale = (left.teacher_maximum - teacher_maximum).exp()
        right_teacher_scale = (right.teacher_maximum - teacher_maximum).exp()
        return KLStatistics(
            student_maximum,
            left.student_exponential_sum * left_student_scale + right.student_exponential_sum * right_student_scale,
            teacher_maximum,
            left.teacher_exponential_sum * left_teacher_scale + right.teacher_exponential_sum * right_teacher_scale,
            left.teacher_log_score_sum * left_teacher_scale + right.teacher_log_score_sum * right_teacher_scale,
            left.teacher_student_product_sum * left_teacher_scale + right.teacher_student_product_sum * right_teacher_scale,
        )

    def _replay_statistics(self, tile, global_statistics):
        tile, total = KLStatistics(*tile), KLStatistics(*global_statistics)
        student_scale = (tile.student_maximum - total.student_maximum).exp()
        teacher_scale = (tile.teacher_maximum - total.teacher_maximum).exp()
        return KLStatistics(total.student_maximum, tile.student_exponential_sum * student_scale,
                            total.teacher_maximum, tile.teacher_exponential_sum * teacher_scale,
                            tile.teacher_log_score_sum * teacher_scale,
                            tile.teacher_student_product_sum * teacher_scale)

    def compute_image_result(self, *statistics):
        stats = KLStatistics(*statistics)
        has_valid_pixels = stats.teacher_exponential_sum > 0
        # Empty samples use benign values before division and log. Masking only
        # the final result would leave infinite derivatives in the backward pass.
        student_sum = torch.where(has_valid_pixels, stats.student_exponential_sum, torch.ones_like(stats.student_exponential_sum))
        teacher_sum = torch.where(has_valid_pixels, stats.teacher_exponential_sum, torch.ones_like(stats.teacher_exponential_sum))
        student_maximum = torch.where(has_valid_pixels, stats.student_maximum, torch.zeros_like(stats.student_maximum))
        teacher_maximum = torch.where(has_valid_pixels, stats.teacher_maximum, torch.zeros_like(stats.teacher_maximum))
        teacher_mean_log_ratio = (stats.teacher_log_score_sum - stats.teacher_student_product_sum) / teacher_sum
        student_log_normalizer = student_maximum + student_sum.log()
        teacher_log_normalizer = teacher_maximum + teacher_sum.log()
        divergence = teacher_mean_log_ratio + student_log_normalizer - teacher_log_normalizer
        return torch.where(has_valid_pixels, divergence, torch.zeros_like(divergence))
