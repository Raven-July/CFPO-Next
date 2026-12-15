# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import groupby

import torch


# Scoped to a single language decoder call. A failed forward also clears it.
_cmve_request = ContextVar("qwen3_vl_cmve_request", default=None)


@contextmanager
def cmve_decoder_forward(layer, input_ids, offsets, image_token_id):
    """Record each sample's image spans in the packed decoder sequence."""
    bounds = offsets.tolist()
    if (
        input_ids.ndim != 2
        or input_ids.shape[0] != 1
        or len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != input_ids.shape[-1]
    ):
        raise ValueError("CMVE requires sample offsets matching a single packed token sequence.")
    image_positions = input_ids[0].eq(image_token_id).nonzero().flatten().tolist()
    samples = []
    image_index = 0
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        first = image_index
        while image_index < len(image_positions) and image_positions[image_index] < end:
            image_index += 1
        spans = []
        for _, run in groupby(enumerate(image_positions[first:image_index]), key=lambda item: item[1] - item[0]):
            positions = [position for _, position in run]
            spans.append((positions[0] - start, positions[-1] - start + 1))
        if spans:
            samples.append((start, end, spans))
    token = _cmve_request.set((layer, samples))
    try:
        yield
    finally:
        _cmve_request.reset(token)


def packed_attention_delta(query, key, value, samples, scaling, chunk_size=128):
    """Compute (A * M) @ (mean(V) - V) with per-sample causal normalization.

    The public Qwen2-VL CFPO implementation uses one scalar mean per head,
    across image positions and value features, and a mean + 2*std threshold
    per image span. Keep those definitions for this port.
    """
    correction = torch.zeros_like(query, dtype=torch.float32)
    groups = query.shape[1] // key.shape[1]
    for start, end, spans in samples:
        sample_key = key[0, :, start:end].repeat_interleave(groups, dim=0).float()
        sample_value = value[0, :, start:end].repeat_interleave(groups, dim=0).float()
        image_values = torch.cat([sample_value[:, left:right] for left, right in spans], dim=1)
        mean = image_values.mean(dim=(1, 2), keepdim=True)
        key_positions = torch.arange(end - start, device=query.device)
        cross_modal = [[] for _ in spans]
        for offset in range(spans[0][1], end - start, chunk_size):
            limit = min(offset + chunk_size, end - start)
            query_chunk = query[0, :, start + offset : start + limit].float()
            scores = (query_chunk @ sample_key.transpose(-1, -2)) * scaling
            future = key_positions[None, :] > key_positions[offset:limit, None]
            weights = scores.masked_fill_(future, float("-inf")).softmax(dim=-1)
            for block, (left, right) in zip(cross_modal, spans, strict=True):
                first_query = max(right - offset, 0)
                if offset + first_query < limit:
                    block.append(
                        weights[:, first_query:, left:right].to(
                            dtype=query.dtype, copy=True, memory_format=torch.contiguous_format
                        )
                    )

        for blocks, (left, right) in zip(cross_modal, spans, strict=True):
            if not blocks:
                continue
            weights = torch.cat(blocks, dim=1).float()
            valid = weights[weights > 1e-8]
            if valid.numel() < 2:
                continue
            threshold = valid.mean() + 2 * valid.std()
            selected = weights.masked_fill((weights <= threshold) | (weights <= 1e-8), 0)
            delta = selected @ (mean - sample_value[:, left:right])
            correction[0, :, start + right : end] += delta
    return correction.transpose(1, 2).to(query.dtype)


def patch_qwen3_vl_text_attention():
    """Keep Transformers' original forward for ordinary GRPO and rollout."""
    from transformers.models.qwen3_vl import modeling_qwen3_vl as modeling

    attention_cls = modeling.Qwen3VLTextAttention
    original_forward = attention_cls.forward
    if getattr(original_forward, "_verl_cmve", False):
        return

    @wraps(original_forward)
    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, *args, **kwargs):
        request = _cmve_request.get()
        if request is None or self.layer_idx != request[0] or not request[1]:
            return original_forward(
                self, hidden_states, position_embeddings, attention_mask, past_key_values, *args, **kwargs
            )
        backend = self.config._attn_implementation
        if (
            self.training
            or past_key_values is not None
            or attention_mask is not None
            or args
            or not backend.startswith("flash_attention_")
        ):
            raise ValueError("CMVE requires evaluation mode and packed FlashAttention without a KV cache.")

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query, key = modeling.apply_rotary_pos_emb(query, key, *position_embeddings)
        kwargs.pop("cache_position", None)
        output, weights = modeling.ALL_ATTENTION_FUNCTIONS[backend](
            self, query, key, value, attention_mask, dropout=0.0, scaling=self.scaling, **kwargs
        )
        with torch.autocast(device_type=query.device.type, enabled=False):
            delta = packed_attention_delta(query, key, value, request[1], self.scaling)
        output = output + delta
        return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights

    forward._verl_cmve = True
    attention_cls.forward = forward
