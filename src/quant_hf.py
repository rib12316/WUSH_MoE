"""
Register this repo's QuantLinear as a transformers quantizer.

A checkpoint saved with `model.save_pretrained` reloads straight back into `QuantLinear` via
`AutoModelForCausalLM.from_pretrained` -- no manual state-dict surgery. The on-disk format is
metadata-free: `config.json`'s `quantization_config` carries only `{"quant_method": "wush"}`, the dispatch
key that routes `from_pretrained` to `WushHfQuantizer`. Which linears are quantized, the group size, the
scale dtype / format, and the transform shape are all recovered from the stored tensors: the swap converts
exactly the linears whose packed weight `<name>.e2m1` exists in the checkpoint, into a bare `QuantLinear`
skeleton whose buffers the by-name weight loader fills with the checkpoint tensors. The loader is lenient on
buffer SHAPE (it exempts a quantizer's buffers from the shape check) but fills each buffer by CASTING the
checkpoint tensor into the buffer's existing dtype -- so the skeleton's `scale_quant` must be built in the
checkpoint's fp8 dtype (read from the header), else nvfp4 (e4m3) scales would be silently rounded to the
default e8m0 and the forward mis-routed. Every other buffer's dtype is format-invariant (uint8 codes, fp32
scalars) or harmless under the cast (the bf16 transform widens losslessly and is re-cast at use).

Importing this module registers the config + quantizer, so import it before `from_pretrained`. The
checkpoint scan and the linear swap are plain functions that also work without transformers installed.
"""

import torch
from safetensors import safe_open

from quant_module import QuantLinear

try:
    from transformers.quantizers.auto import register_quantization_config, register_quantizer
    from transformers.quantizers.base import HfQuantizer
    from transformers.utils.quantization_config import QuantizationConfigMixin
except ImportError:  # transformers is optional for the scan / swap helpers below
    register_quantization_config = register_quantizer = HfQuantizer = QuantizationConfigMixin = None


QUANT_METHOD: str = 'wush'

SAFETENSORS_FP8_TO_TORCH: dict[str, torch.dtype] = {
    'F8_E8M0': torch.float8_e8m0fnu,
    'F8_E4M3': torch.float8_e4m3fn,
}


def scan_checkpoint_header(checkpoint_files) -> tuple[dict[str, torch.dtype], set[str]]:
    """
    Read the safetensors headers (no tensor data). A linear is quantized iff the checkpoint stores its packed
    fp4 weight '<prefix>.e2m1'; for each such prefix also read the fp8 dtype of its '<prefix>.scale_quant'
    -- the scale's fp8 dtype IS the format tag (e8m0 => mxfp4, e4m3 => nvfp4) and must match the skeleton's
    scale buffer (see the module docstring). A stored '<prefix>.bias' means the quantized linear carries one.

    Returns:
        quant_scale_dtypes: '<prefix>' -> fp8 dtype of its scale_quant
        bias_keys: the set of '<prefix>.bias' keys that exist
    """
    quant_scale_dtypes: dict[str, torch.dtype] = {}
    bias_keys: set[str] = set()
    suffix: str = '.e2m1'
    for path in checkpoint_files or ():
        with safe_open(path, framework='pt') as f:
            keys: list[str] = list(f.keys())
            bias_keys.update(key for key in keys if key.endswith('.bias'))
            for key in keys:
                if key.endswith(suffix):
                    prefix: str = key[:-len(suffix)]
                    st_dtype: str = f.get_slice(f'{prefix}.scale_quant').get_dtype()
                    if st_dtype not in SAFETENSORS_FP8_TO_TORCH:
                        raise ValueError(f"{prefix}.scale_quant has unsupported fp8 dtype {st_dtype!r}; expected one of {sorted(SAFETENSORS_FP8_TO_TORCH)}")
                    quant_scale_dtypes[prefix] = SAFETENSORS_FP8_TO_TORCH[st_dtype]
    return quant_scale_dtypes, bias_keys


def _materialize_meta_from_state_dict(module: torch.nn.Module, state_dict: dict, prefix: str, *_):
    # load_state_dict pre-hook of a meta skeleton: the default loader copies each tensor in-place, which a meta
    # tensor silently ignores (it has no storage), so every meta parameter / buffer gets a real, checkpoint-shaped
    # tensor first. Nothing to do after to_empty, or when the checkpoint lacks the key (left for the strict check).
    # param.data = ... is rejected on a meta Parameter (incompatible tensor type): swap the whole Parameter. A top-level
    # name (no dot) belongs to `module` itself -- get_submodule('') would fail.
    for name, param in list(module.named_parameters()):
        if param.is_meta and f'{prefix}{name}' in state_dict:
            owner: torch.nn.Module = module if '.' not in name else module.get_submodule(name.rpartition('.')[0])
            owner._parameters[name.rpartition('.')[-1]] = torch.nn.Parameter(torch.empty_like(state_dict[f'{prefix}{name}']), requires_grad=param.requires_grad)
    for name, buffer in list(module.named_buffers()):
        if buffer is not None and buffer.is_meta and f'{prefix}{name}' in state_dict:
            owner = module if '.' not in name else module.get_submodule(name.rpartition('.')[0])
            owner._buffers[name.rsplit('.', 1)[-1]] = torch.empty_like(state_dict[f'{prefix}{name}'])


def replace_with_quant_linear(module: torch.nn.Module, quant_scale_dtypes: dict[str, torch.dtype], prefix: str = '', bias_keys: set[str] | None = None) -> None:
    # Recursively swap each nn.Linear whose dotted name is in quant_scale_dtypes for a bare meta QuantLinear
    # skeleton: the loader overwrites each buffer by name from the checkpoint (recovering shape / group size /
    # transform), so the buffer NAMES must match -- and the scale buffer's fp8 DTYPE must match too, since the
    # loader casts into the existing buffer rather than replacing it (hence we pass the checkpoint's scale
    # dtype). Building on meta avoids any real allocation. The recursion walks nested nn.ModuleList / nn.Module
    # children, so e.g. 'model.layers.0.mlp.experts.5.gate_proj' is reached by its full dotted name.
    bias_keys = set() if bias_keys is None else bias_keys
    if not prefix:  # the model root: a fully meta skeleton can then be loaded directly, without to_empty
        module.register_load_state_dict_pre_hook(_materialize_meta_from_state_dict)
    for name, child in list(module.named_children()):
        child_name: str = f'{prefix}{name}'
        if child_name in quant_scale_dtypes and isinstance(child, torch.nn.Linear):
            # A 0-size placeholder (not None) for `transform`: transformers' expected-key set is the model's
            # state_dict, which omits None buffers -- so a None `transform` would make the checkpoint's
            # `<prefix>.transform` an unexpected (dropped) key. As a real buffer it is loaded by name. The
            # same holds for `bias` when the checkpoint has `<prefix>.bias`.
            # scale_dtype builds scale_quant in the checkpoint's fp8 format (e8m0 mxfp4 / e4m3 nvfp4) so the
            # loader's cast-into-buffer is a no-op that preserves the stored scale values + format routing.
            with torch.device('meta'):
                quant_linear: QuantLinear = QuantLinear(
                    transform=torch.empty(0),
                    bias=torch.empty(0) if f'{child_name}.bias' in bias_keys else None,
                    scale_dtype=quant_scale_dtypes[child_name],
                )
            for buffer_name, buffer in list(quant_linear._buffers.items()):
                if buffer is not None and buffer.device.type != 'meta':  # keep the skeleton fully on meta
                    quant_linear._buffers[buffer_name] = buffer.to('meta')
            quant_linear.requires_grad_(False)
            setattr(module, name, quant_linear)
        else:
            replace_with_quant_linear(module=child, quant_scale_dtypes=quant_scale_dtypes, prefix=f'{child_name}.', bias_keys=bias_keys)


if QuantizationConfigMixin is not None:
    @register_quantization_config(QUANT_METHOD)
    class WushQuantConfig(QuantizationConfigMixin):
        # The checkpoint is self-describing, so the only thing config.json must carry is the dispatch key that
        # routes from_pretrained to WushHfQuantizer; everything else is read from the stored tensors. to_dict()
        # (deepcopy of __dict__) therefore emits exactly {'quant_method': 'wush'}, and from_dict replays it.
        def __init__(self, **kwargs) -> None:
            self.quant_method = QUANT_METHOD


if HfQuantizer is not None:
    @register_quantizer(QUANT_METHOD)
    class WushHfQuantizer(HfQuantizer):
        requires_calibration = False

        def _process_model_before_weight_loading(self, model, checkpoint_files=None, **kwargs):
            # quantized iff '<prefix>.e2m1' is stored; scale dtype + bias presence from the header (see scan_checkpoint_header).
            quant_scale_dtypes, bias_keys = scan_checkpoint_header(checkpoint_files)
            replace_with_quant_linear(module=model, quant_scale_dtypes=quant_scale_dtypes, bias_keys=bias_keys)
            return model

        def _process_model_after_weight_loading(self, model, **kwargs):
            model.requires_grad_(False)
            return model

        def is_serializable(self, *args, **kwargs) -> bool:
            return True

        @property
        def is_trainable(self) -> bool:
            return False
