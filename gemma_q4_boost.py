"""Request-local acceleration for the native Gemma TIPO Q4 path."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import sys
from threading import local

import torch


ACTIVE_BOOST = ContextVar('gemma_tipo_q4_boost', default=None)
_LORA_CACHE = ContextVar('gemma_tipo_q4_lora', default=None)
_CAPTURE_STREAMS = local()


class BoostFailure(RuntimeError):
    """An optional kernel or graph failed. Retry with fresh native state."""


@contextmanager
def cache_lora():
    """Keep device copies for one generation attempt, including eager decode."""
    cache = {}
    token = _LORA_CACHE.set(cache)
    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        # Even if Triton/graphs were unavailable, allow a retry with the
        # original per-layer transfers when cached copies used device memory.
        if cache:
            raise BoostFailure('CUDA out of memory') from exc
        raise
    finally:
        _LORA_CACHE.reset(token)
        cache.clear()


def lora_factors(up, down, x, cast):
    cache = _LORA_CACHE.get()
    key = (up, down, x.device, x.dtype)
    if cache is not None and key in cache:
        return cache[key]
    boost = ACTIVE_BOOST.get()
    if boost is not None and boost.capturing:
        raise BoostFailure('CUDA Graph LoRA placement')
    try:
        result = cast(up, x.device, x.dtype), cast(down, x.device, x.dtype)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if boost is not None:
            raise BoostFailure('CUDA LoRA staging') from exc
        raise
    if cache is not None:
        cache[key] = result
    return result


def failure_reason(error, device):
    """Recognize optional failures, including ones surfaced by ComfyUI cleanup."""
    reason = None
    check_cuda = False
    accelerator_error = getattr(torch, 'AcceleratorError', ())
    while error is not None:
        # ComfyUI cleanup can raise while an interrupt is already in flight.
        if not isinstance(error, Exception):
            raise error
        if isinstance(error, BoostFailure):
            reason = str(error)
        elif device is not None and isinstance(error, torch.cuda.OutOfMemoryError):
            reason = 'CUDA out of memory'
        elif device is not None and isinstance(error, accelerator_error):
            check_cuda = True
            reason = reason or 'CUDA execution'
        error = error.__cause__ or error.__context__
    if check_cuda and torch.cuda.is_initialized():
        # An async error can reach sampling or cleanup. Retrying needs a live context.
        try:
            torch.cuda.synchronize(device)
        except RuntimeError:
            return None
    return reason


def create_boost(clip):
    """Check the backend without loading, patching or moving the model."""
    patcher = getattr(clip, 'patcher', None)
    device = getattr(patcher, 'load_device', None)
    if getattr(device, 'type', None) != 'cuda' or not torch.version.cuda:
        return None
    from .tipo_gguf_ops import GGUFModelPatcher, PackedWeight
    if not isinstance(patcher, GGUFModelPatcher):
        return None
    from comfy import model_management as mm
    try:
        if not mm.is_nvidia() or torch.cuda.get_device_capability(device)[0] < 8:
            return None
        from .gemma_q4_kernels import unpack_cuda
        allocator = getattr(torch.cuda, 'get_allocator_backend', None)
        native_allocator = callable(allocator) and allocator() == 'native'
    except Exception as exc:
        raise BoostFailure('Triton/CUDA initialization') from exc

    transformer = clip.cond_stage_model.gemma4.transformer
    model = transformer.model
    weight = model.embed_tokens.weight
    if not isinstance(weight, PackedWeight):
        return None
    graph_enabled = (getattr(model, 'graph_dynamic_vbar_blocks', False)
        and getattr(model, 'fixed_kv', False)
        and not getattr(mm.args, 'disable_cuda_graphs', False)
        and not getattr(mm.args, 'disable_comfy_compiler', False)
        # cudaMallocAsync cannot safely free captured TIPO allocations in the
        # ComfyUI server. Use the fused decoder without capturing on this path.
        and native_allocator)
    fixed_kv = None
    if graph_enabled:
        try:
            from comfy.text_encoders.llama import FixedKV
        except ImportError:
            pass
        else:
            fixed_kv = FixedKV
    return RequestBoost(unpack_cuda, transformer, device, fixed_kv)


class RequestBoost:
    def __init__(self, unpack_cuda, transformer, device, fixed_kv):
        self.unpack_cuda = unpack_cuda
        self.transformer = transformer
        self.device = device
        self.fixed_kv = fixed_kv
        self.dequantized = False
        self.graph_tokens = 0
        self.capturing = False
        self.decode = None

    def unpack(self, weight, device, dtype, rows, apply_patches):
        if device != self.device:
            return None
        try:
            result = self.unpack_cuda(weight, device, dtype, rows, apply_patches)
        except Exception as exc:
            raise BoostFailure('Triton dequantization') from exc
        if result is not None and weight.qtype.name != 'BF16':
            self.dequantized = True
        return result

    @contextmanager
    def activate(self):
        if self.fixed_kv is not None:
            self.decode = DecodeGraph(self)
        token = ACTIVE_BOOST.set(self)
        try:
            yield
        finally:
            ACTIVE_BOOST.reset(token)
            self.decode = None


class DecodeGraph:
    """Replay the E2B fixed-KV one-token body and tied output projection."""

    def __init__(self, boost):
        self.boost = boost
        self.model = boost.transformer.model
        self.graph = None
        self.output = None
        self.warmed = False
        self.unavailable = False

    def forward(self, native_forward, x, *args, **kwargs):
        embeds = kwargs.get('embeds')
        caches = kwargs.get('past_key_values')
        input_ids = kwargs.get('input_ids')
        if (self.unavailable or x is not None or args or embeds is None or embeds.shape[:2] != (1, 1)
                or embeds.device != self.boost.device or not caches
                or not isinstance(caches[0], self.boost.fixed_kv) or caches[0].index < 1
                or input_ids is None or input_ids.shape != (1, 1)
                or kwargs.get('embeds_info') is not None
                or any(value is not None for key, value in kwargs.items()
                       if key not in ('embeds', 'past_key_values', 'input_ids'))):
            if self.graph is not None:
                self.unavailable = True
            return native_forward(x, *args, **kwargs)

        if not self.warmed:
            self.warmed = True
            # Partial loading, streaming hooks and unknown patch functions are
            # handled by native forward. CPU PLE row lookup stays outside capture.
            self.unavailable = (not self.model.hidden_size_per_layer_input
                or any(p.device != embeds.device for name, p in self.model.named_parameters()
                       if not name.startswith('embed_tokens_per_layer.'))
                or any(buffer.device != embeds.device for buffer in self.model.buffers())
                or any(getattr(m, 'weight_function', None) or getattr(m, 'bias_function', None)
                       or getattr(m, 'weight_lowvram_function', None) is not None
                       or hasattr(m, '_v') for m in self.model.modules()))
            return native_forward(x, *args, **kwargs)

        pos = caches[0].index
        if self.graph is not None and (pos != self.previous_pos + 1
                or embeds.dtype != self.embeds.dtype or len(caches) != len(self.caches)
                or any(a is not b for a, b in zip(caches, self.caches))):
            self.unavailable = True
            return native_forward(x, *args, **kwargs)

        try:
            # ComfyUI may record its own allocator graph for this decode step.
            # The request's graph owns these buffers across steps.
            prefetch = sys.modules.get('comfy.model_prefetch')
            pause_malloc = getattr(prefetch, 'pause_malloc_graph', nullcontext)
            with pause_malloc():
                per_layer_emb = self.model.embed_tokens_per_layer(input_ids)
                if self.graph is None:
                    self.bind(embeds, per_layer_emb, caches)
                self.embeds.copy_(embeds)
                self.per_layer_emb.copy_(per_layer_emb)
                self.position.fill_(pos)
                for capacity, mask in self.masks.items():
                    if self.graph is None:
                        mask[..., :min(pos + 1, capacity)].zero_()
                    elif pos < capacity:
                        mask[..., pos:pos + 1].zero_()
                if self.graph is None:
                    self.capture()
                for kv in self.trackers:
                    kv.prepare(1)
                self.graph.replay()
                for kv in self.active_caches:
                    kv.advance(1)
        except BoostFailure:
            raise
        except Exception as exc:
            raise BoostFailure('CUDA Graph decode') from exc
        self.previous_pos = pos
        self.boost.graph_tokens += 1
        return self.output, None, caches

    def bind(self, embeds, per_layer_emb, caches):
        self.embeds = torch.empty_like(embeds)
        self.per_layer_emb = torch.empty_like(per_layer_emb)
        self.position = torch.empty((1, 1), device=embeds.device, dtype=torch.long)
        self.caches = caches
        self.active_caches = [kv for kv in caches if isinstance(kv, self.boost.fixed_kv)]
        self.trackers = list({id(kv.position): kv for kv in self.active_caches}.values())
        self.masks = {
            capacity: embeds.new_full((1, 1, 1, capacity), torch.finfo(embeds.dtype).min)
            for capacity in {kv.key.shape[2] for kv in self.active_caches}
        }

    def capture(self):
        graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(self.boost.device)
        if not hasattr(_CAPTURE_STREAMS, 'devices'):
            _CAPTURE_STREAMS.devices = {}
        stream = _CAPTURE_STREAMS.devices.get(self.boost.device)
        if stream is None:
            stream = torch.cuda.Stream(device=self.boost.device)
            # Initialize the persistent BLAS workspace before capture.
            with torch.cuda.stream(stream):
                warmup = torch.zeros((2, 2), device=self.boost.device, dtype=self.embeds.dtype)
                torch.mm(warmup, warmup)
            _CAPTURE_STREAMS.devices[self.boost.device] = stream
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                self.capture_body()
            except BaseException:
                # End capture before returning to the caller stream, including
                # cancellation; preserve the original exception if ending fails.
                try:
                    graph.capture_end()
                except Exception:
                    pass
                raise
            else:
                graph.capture_end()
        caller.wait_stream(stream)
        self.graph = graph

    def capture_body(self):
        model = self.model
        layers = model.config.num_hidden_layers
        hidden = model.hidden_size_per_layer_input
        first_shared = layers - model.config.num_kv_shared_layers
        sources = {bool(layer.sliding_attention): i for i, layer in enumerate(model.layers[:first_shared])}
        self.boost.capturing = True
        try:
            x = self.embeds.clone()
            freqs = model.compute_freqs_cis(self.position, x.device, dtype=x.dtype)
            projection = model.per_layer_model_projection(x) * (1.0 / (model.config.hidden_size ** 0.5))
            projection = model.per_layer_projection_norm(projection.reshape(*x.shape[:-1], layers, hidden))
            inputs = (projection + self.per_layer_emb.reshape(1, 1, layers, hidden)) * (0.5 ** 0.5)
            for i, layer in enumerate(model.layers):
                past_kv = self.caches[i]
                shared = i >= first_shared
                kv = self.caches[sources[bool(layer.sliding_attention)]] if shared else past_kv
                kwargs = {'shared_kv': kv} if shared else {}
                result, _, _ = layer(x=x, attention_mask=self.masks[kv.key.shape[2]],
                    freqs_cis=freqs, past_key_value=past_kv, per_layer_input=inputs[:, :, i, :], **kwargs)
                x.copy_(result)
            self.output = model.norm(x) if model.norm is not None else x
            self.output_logits = self.boost.transformer.native_logits(self.output)
        finally:
            self.boost.capturing = False
