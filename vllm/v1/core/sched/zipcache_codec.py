# SPDX-License-Identifier: Apache-2.0
"""ZipCache channel-separable tokenwise pack.

Copied from ThisisBillhe/ZipCache compress_function.py:
true_channel_separate_mixedprec_tokenwise_compress / decompress,
true_tokenwise_quantize, tokenwise_dequantization, and the 4-bit/2-bit packs.
Demo split: important 4 bit, unimportant 2 bit, unimportant ratio 0.4.
"""

from dataclasses import dataclass

import torch

BIT_IMPORTANT = 4
BIT_UNIMPORTANT = 2
UNIMPORTANT_RATIO = 0.4
HEAD_DIM = 128

_PAGES: dict[tuple[int, int], "PackedBlock"] = {}


class ZipCacheError(ValueError):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__(f"zipcache block shape {shape}")
        self.shape = shape


@dataclass(frozen=True)
class PackedBlock:
    quantized_important: torch.Tensor
    min_important: torch.Tensor
    step_important: torch.Tensor
    quantized_unimportant: torch.Tensor
    min_unimportant: torch.Tensor
    step_unimportant: torch.Tensor
    channel_scale: torch.Tensor
    important_ids: torch.Tensor
    unimportant_ids: torch.Tensor
    dtype: torch.dtype
    shape: tuple[int, int, int, int]


def _transfer_8bit_to_4bit(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.uint8 or values.shape[-1] % 2 != 0:
        raise ZipCacheError(tuple(values.shape))
    width = values.shape[-1] // 2
    packed = values[..., :width] + values[..., width:] * 16
    return packed.clone()


def _transfer_4bit_to_8bit(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.uint8:
        raise ZipCacheError(tuple(values.shape))
    low = values % 16
    high = (values - low) / 16
    return torch.cat((low, high), dim=-1)


def _transfer_8bit_to_2bit(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.uint8 or values.shape[-1] % 4 != 0:
        raise ZipCacheError(tuple(values.shape))
    width = values.shape[-1] // 4
    packed = (
        values[..., :width]
        + values[..., width : 2 * width] * 4
        + values[..., 2 * width : 3 * width] * 16
        + values[..., 3 * width :] * 64
    )
    return packed.clone()


def _transfer_2bit_to_8bit(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.uint8:
        raise ZipCacheError(tuple(values.shape))
    return torch.cat(
        (values & 3, (values >> 2) & 3, (values >> 4) & 3, (values >> 6) & 3),
        dim=-1,
    )


def _pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 4:
        return _transfer_8bit_to_4bit(codes)
    if bits == 2:
        return _transfer_8bit_to_2bit(codes)
    raise ZipCacheError(tuple(codes.shape))


def _unpack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 4:
        return _transfer_4bit_to_8bit(codes)
    if bits == 2:
        return _transfer_2bit_to_8bit(codes)
    raise ZipCacheError(tuple(codes.shape))


def _tokenwise_quantize(values: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = values.shape
    flat = values.permute(0, 2, 1, 3).contiguous().reshape(shape[0], shape[2], shape[1] * shape[3])
    low = flat.min(dim=-1).values.unsqueeze(-1)
    high = flat.max(dim=-1).values.unsqueeze(-1)
    step = (high - low) / (pow(2, bits) - 1)
    constant = step == 0
    step = torch.where(constant, torch.ones_like(step), step)
    codes = ((flat - low) / step).round_()
    codes = torch.where(constant, torch.zeros_like(codes), codes)
    codes = codes.clamp_(0, (1 << bits) - 1).to(torch.uint8)
    return _pack_bits(codes, bits), low, step


def _tokenwise_dequantize(
    codes: torch.Tensor,
    bits: int,
    low: torch.Tensor,
    step: torch.Tensor,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    restored = _unpack_bits(codes, bits).to(dtype) * step + low
    batch, heads, seq, dim = shape
    return restored.reshape(batch, seq, heads, dim).permute(0, 2, 1, 3).contiguous()


def _ids_for(seq: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if seq < 2:
        raise ZipCacheError((seq,))
    unimportant = max(1, int(seq * UNIMPORTANT_RATIO))
    if unimportant >= seq:
        unimportant = seq - 1
    important = seq - unimportant
    unimportant_ids = torch.arange(important, seq, device=device, dtype=torch.long).view(1, -1)
    important_ids = torch.arange(0, important, device=device, dtype=torch.long).view(1, -1)
    return important_ids, unimportant_ids


def _check_block(values: torch.Tensor) -> tuple[int, int, int, int]:
    if (
        values.ndim != 4
        or values.shape[0] != 1
        or values.shape[-1] != HEAD_DIM
        or values.shape[1] < 1
        or values.shape[2] < 2
    ):
        raise ZipCacheError(tuple(values.shape))
    batch, heads, seq, dim = (int(values.shape[0]), int(values.shape[1]), int(values.shape[2]), int(values.shape[3]))
    return batch, heads, seq, dim


def pack(values: torch.Tensor) -> PackedBlock:
    shape = _check_block(values)
    block = values.detach().to(torch.float32)
    batch, heads, seq, dim = shape
    flat = block.permute(0, 2, 1, 3).contiguous().reshape(batch, seq, heads * dim)
    channel_scale = torch.sqrt(torch.abs(flat).reshape(-1, heads * dim).max(dim=0, keepdim=True).values.unsqueeze(0))
    channel_scale = torch.where(channel_scale == 0, torch.ones_like(channel_scale), channel_scale)
    scaled = (flat / channel_scale).reshape(batch, seq, heads, dim).permute(0, 2, 1, 3).contiguous()
    important_ids, unimportant_ids = _ids_for(seq, scaled.device)
    important = torch.gather(scaled, 2, important_ids.unsqueeze(0).unsqueeze(-1).expand(-1, heads, -1, dim))
    unimportant = torch.gather(scaled, 2, unimportant_ids.unsqueeze(0).unsqueeze(-1).expand(-1, heads, -1, dim))
    q_imp, min_imp, step_imp = _tokenwise_quantize(important, BIT_IMPORTANT)
    q_un, min_un, step_un = _tokenwise_quantize(unimportant, BIT_UNIMPORTANT)
    return PackedBlock(
        q_imp,
        min_imp,
        step_imp,
        q_un,
        min_un,
        step_un,
        channel_scale,
        important_ids,
        unimportant_ids,
        torch.float32,
        shape,
    )


def unpack(packed: PackedBlock) -> torch.Tensor:
    batch, heads, _seq, dim = packed.shape
    important_shape = (batch, heads, int(packed.quantized_important.shape[1]), dim)
    unimportant_shape = (batch, heads, int(packed.quantized_unimportant.shape[1]), dim)
    important = _tokenwise_dequantize(
        packed.quantized_important,
        BIT_IMPORTANT,
        packed.min_important,
        packed.step_important,
        important_shape,
        packed.dtype,
    )
    unimportant = _tokenwise_dequantize(
        packed.quantized_unimportant,
        BIT_UNIMPORTANT,
        packed.min_unimportant,
        packed.step_unimportant,
        unimportant_shape,
        packed.dtype,
    )
    restored = torch.zeros(packed.shape, device=important.device, dtype=packed.dtype)
    restored = restored.scatter_(2, packed.important_ids.unsqueeze(0).unsqueeze(-1).expand(-1, heads, -1, dim), important)
    restored = restored.scatter_(2, packed.unimportant_ids.unsqueeze(0).unsqueeze(-1).expand(-1, heads, -1, dim), unimportant)
    flat = restored.permute(0, 2, 1, 3).contiguous().reshape(batch, packed.shape[2], heads * dim)
    flat = flat * packed.channel_scale
    return flat.reshape(batch, packed.shape[2], heads, dim).permute(0, 2, 1, 3).contiguous()


def _row_block(row: torch.Tensor) -> torch.Tensor:
    flat = row.detach().contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    if flat.numel() % HEAD_DIM != 0:
        raise ZipCacheError(tuple(row.shape))
    seq = flat.numel() // HEAD_DIM
    return flat.view(1, 1, seq, HEAD_DIM)


def _on_cpu(packed: PackedBlock) -> PackedBlock:
    return PackedBlock(
        packed.quantized_important.cpu(),
        packed.min_important.cpu(),
        packed.step_important.cpu(),
        packed.quantized_unimportant.cpu(),
        packed.min_unimportant.cpu(),
        packed.step_unimportant.cpu(),
        packed.channel_scale.cpu(),
        packed.important_ids.cpu(),
        packed.unimportant_ids.cpu(),
        packed.dtype,
        packed.shape,
    )


def quantize_gpu_page(row: torch.Tensor) -> bool:
    try:
        current = _row_block(row)
        packed = pack(current)
        restored = unpack(packed)
    except ZipCacheError:
        return False
    if restored.shape != current.shape or not torch.isfinite(restored).all():
        return False
    bound = float(packed.step_unimportant.max() * packed.channel_scale.max())
    if float((restored - current).abs().max()) > bound:
        return False
    encoded = restored.to(device=row.device, dtype=torch.float8_e4m3fn).view(torch.int8)
    if encoded.numel() != row.detach().numel():
        return False
    written = encoded.view(torch.float8_e4m3fn).to(torch.float32)
    if not torch.isfinite(written).all():
        return False
    row.copy_(encoded.reshape(row.shape))
    return True


def fp8_token_regions(tensor: torch.Tensor, block_id: int) -> list[torch.Tensor]:
    """Key and value bytes of one block. The float32 scale pad stays out."""
    if tensor.ndim != 4 or block_id < 0 or block_id >= tensor.shape[0]:
        return []
    content = int(tensor.shape[-1])
    if content % 2 != 0 or tensor.element_size() == 0:
        return []
    if 4 % tensor.element_size() != 0:
        return []
    half = content // 2
    scale_pad = 4 // tensor.element_size()
    head = half - scale_pad
    if head != HEAD_DIM:
        return []
    block = tensor[block_id]
    return [block[..., :head], block[..., half : half + head]]


def store_page(cache_ptr: int, cpu_block: int, row: torch.Tensor) -> None:
    _PAGES[(cache_ptr, cpu_block)] = _on_cpu(pack(_row_block(row)))


def load_page(cache_ptr: int, cpu_block: int, row: torch.Tensor) -> bool:
    packed = _PAGES.get((cache_ptr, cpu_block))
    if packed is None:
        return False
    restored = unpack(packed)
    if not torch.isfinite(restored).all():
        return False
    try:
        current = _row_block(row).to(restored.device)
    except ZipCacheError:
        return False
    if current.shape != restored.shape:
        return False
    bound = float(packed.step_unimportant.max() * packed.channel_scale.max())
    if float((restored - current).abs().max()) > bound:
        return False
    encoded = restored.to(device=row.device, dtype=torch.float8_e4m3fn).view(torch.int8)
    row.copy_(encoded.view_as(row))
    return True
