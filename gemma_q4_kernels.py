"""Optional Triton dequantization for native Gemma TIPO GGUF weights."""
import gguf
import torch
import triton
import triton.language as tl


@triton.jit
def _load_half(data, byte, valid):
    lo = tl.load(data + byte, valid, other=0).to(tl.uint16)
    hi = tl.load(data + byte + 1, valid, other=0).to(tl.uint16)
    return (lo | (hi << 8).to(tl.uint16)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _unpack(data, result, size, kind: tl.constexpr, group_size: tl.constexpr,
            group_bytes: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = index < size
    lane = index % group_size
    base = index // group_size * group_bytes
    if kind == 2:  # Q4_0
        scale = _load_half(data, base, valid)
        packed = tl.load(data + base + 2 + lane % 16, valid, other=0)
        q = ((packed.to(tl.int32) >> (4 * (lane // 16))) & 15) - 8
        value = scale * q.to(tl.float32)
    elif kind == 8:  # Q8_0
        scale = _load_half(data, base, valid)
        q = tl.load(data + base + 2 + lane, valid, other=0).to(tl.int8)
        value = scale * q.to(tl.float32)
    elif kind == 12:  # Q4_K
        group = lane // 32
        slot = group % 4
        scale6 = tl.load(data + base + 4 + slot, valid, other=0).to(tl.int32)
        minimum6 = tl.load(data + base + 8 + slot, valid, other=0).to(tl.int32)
        extra = tl.load(data + base + 12 + slot, valid, other=0).to(tl.int32)
        qs = tl.where(group < 4, scale6 & 63, (extra & 15) | ((scale6 >> 2) & 48))
        qm = tl.where(group < 4, minimum6 & 63, (extra >> 4) | ((minimum6 >> 2) & 48))
        qbyte = base + 16 + (lane // 64) * 32 + lane % 32
        q = (tl.load(data + qbyte, valid, other=0).to(tl.int32) >> (4 * (group % 2))) & 15
        d = _load_half(data, base, valid) * qs.to(tl.float32)
        dm = _load_half(data, base + 2, valid) * qm.to(tl.float32)
        value = d * q.to(tl.float32) - dm
    elif kind == 14:  # Q6_K
        lo_byte = base + (lane // 128) * 64 + lane % 64
        hi_byte = base + 128 + (lane // 128) * 32 + lane % 32
        lo = (tl.load(data + lo_byte, valid, other=0).to(tl.int32) >> (4 * ((lane // 64) % 2))) & 15
        hi = (tl.load(data + hi_byte, valid, other=0).to(tl.int32) >> (2 * ((lane // 32) % 4))) & 3
        q = (lo | (hi << 4)) - 32
        scale = tl.load(data + base + 192 + lane // 16, valid, other=0).to(tl.int8)
        d = _load_half(data, base + 208, valid) * scale.to(tl.float32)
        value = d * q.to(tl.float32)
    tl.store(result + index, value, valid)


@triton.jit
def _scale_at(half_data, byte, valid):
    return tl.load(half_data + byte // 2, valid, other=0).to(
        tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _unpack_grouped(data, half_data, out, blocks,
                   kind: tl.constexpr, width: tl.constexpr, groups: tl.constexpr):
    block = tl.program_id(0) * groups + tl.arange(0, groups)
    valid = block < blocks
    base = block * width
    scale_multiplier = _scale_at(half_data, base + (208 if kind == 14 else 0), valid)
    if kind == 2:
        lanes = tl.arange(0, 16)
        packed = tl.load(data + base[:, None] + 2 + lanes[None, :], valid[:, None], other=0)
        index = block[:, None] * 32 + lanes[None, :]
        low = (packed.to(tl.int32) & 15) - 8
        high = (packed.to(tl.int32) >> 4) - 8
        tl.store(out + index, low.to(tl.float32) * scale_multiplier[:, None], valid[:, None])
        tl.store(out + index + 16, high.to(tl.float32) * scale_multiplier[:, None], valid[:, None])
    elif kind == 12:
        sub = tl.arange(0, 4)
        lanes = tl.arange(0, 32)
        offset = base[:, None] + sub[None, :] * 32
        packed = tl.load(data + offset[:, :, None] + 16 + lanes[None, None, :], valid[:, None, None], other=0)
        min_multiplier = _scale_at(half_data, base + 2, valid)
        low_slot = (sub * 2)[None, :]
        low = (packed.to(tl.int32) & 15).to(tl.float32)
        high = (packed.to(tl.int32) >> 4).to(tl.float32)
        for parity in tl.static_range(2):
            slot = low_slot + parity
            header_index = base[:, None] + slot % 4
            source_scale = tl.load(data + header_index + 4, valid[:, None], other=0).to(tl.int32)
            source_min = tl.load(data + header_index + 8, valid[:, None], other=0).to(tl.int32)
            extra = tl.load(data + header_index + 12, valid[:, None], other=0).to(tl.int32)
            scales = tl.where(slot < 4, source_scale & 63, ((source_scale >> 2) & 48) | (extra & 15))
            mins = tl.where(slot < 4, source_min & 63, ((source_min >> 2) & 48) | (extra >> 4))
            d = (scale_multiplier[:, None] * scales.to(tl.float32))[:, :, None]
            dm = (min_multiplier[:, None] * mins.to(tl.float32))[:, :, None]
            values = (low if parity == 0 else high) * d - dm
            index = block[:, None] * 256 + slot * 32
            tl.store(out + index[:, :, None] + lanes[None, None, :], values, valid[:, None, None])
    elif kind == 14:
        sub = tl.arange(0, 16)
        lanes = tl.arange(0, 16)
        lane = sub[:, None] * 16 + lanes[None, :]
        lo_byte = base[:, None, None] + (lane[None, :, :] // 128) * 64 + lane[None, :, :] % 64
        hi_byte = base[:, None, None] + 128 + (lane[None, :, :] // 128) * 32 + lane[None, :, :] % 32
        lo = (tl.load(data + lo_byte, valid[:, None, None], other=0).to(tl.int32)
              >> (4 * ((sub // 4) % 2))[None, :, None]) & 15
        hi = (tl.load(data + hi_byte, valid[:, None, None], other=0).to(tl.int32)
              >> (2 * ((sub // 2) % 4))[None, :, None]) & 3
        q = (lo | (hi << 4)) - 32
        scales = tl.load(data + base[:, None] + 192 + sub[None, :], valid[:, None], other=0).to(tl.int8)
        d = (scale_multiplier[:, None] * scales.to(tl.float32))[:, :, None]
        tl.store(out + block[:, None, None] * 256 + lane[None, :, :],
                 d * q.to(tl.float32), valid[:, None, None])


_KINDS = {
    gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0,
    gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K,
    gguf.GGMLQuantizationType.BF16,
}


def unpack_cuda(weight, device, dtype, rows, apply_patches):
    kind = weight.qtype
    if (kind not in _KINDS or weight.device != device
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or (apply_patches and weight.patches)
            or (rows is not None and (not isinstance(rows, slice) or rows.step not in (None, 1)))):
        return None
    data = weight.as_subclass(torch.Tensor)
    shape = tuple(weight.shape)
    if data.dtype != torch.uint8 or not data.is_contiguous() or len(shape) != 2:
        return None
    block, width = gguf.GGML_QUANT_SIZES[kind]
    if shape[1] % block or data.numel() != shape[0] * (shape[1] // block) * width:
        return None
    if kind == gguf.GGMLQuantizationType.BF16:
        if rows is not None or data.storage_offset() % 2:
            return None
        return data.view(torch.bfloat16).reshape(shape).to(torch.float32).to(dtype)
    size = shape[0] * shape[1]
    if rows is not None:
        data = data.reshape(shape[0], shape[1] // block * width)[rows]
        shape = (data.shape[0], shape[1])
    result = torch.empty(shape, dtype=dtype, device=device)
    if not result.numel():
        return result

    tile, warps = _grouped_layout(kind, size, rows)
    if tile and not data.storage_offset() % 2:
        blocks = result.numel() // block
        groups = tile // block
        _unpack_grouped[(triton.cdiv(blocks, groups),)](
            data, data.view(torch.int16), result, blocks, int(kind), width, groups,
            num_warps=warps, enable_fp_fusion=False)
    else:
        tile = 1024
        _unpack[(triton.cdiv(result.numel(), tile),)](
            data, result, result.numel(), int(kind), block, width, tile, enable_fp_fusion=False)
    return result


def _grouped_layout(kind, size, rows):
    quant = gguf.GGMLQuantizationType
    if kind == quant.Q4_0:
        return (512, 4) if size >= 1_048_576 else (1024, 1)
    if size >= 1_048_576:
        if kind == quant.Q4_K:
            return 1024, 2
        if kind == quant.Q6_K:
            return (1024, 1) if rows is not None else (1024, 4)
    return None, None
