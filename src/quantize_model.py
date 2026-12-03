import dataclasses
import itertools
from typing import Sequence

import torch

from block_transform import apply_block_transform, compute_block_weight_gram, compute_shared_wush_transform
from common_utils import clear_device_cache, to
from quant_module import QuantLinear
from quantize_layer import quantize_layer

# The Triton Hessian accumulator is an optional fast path; without Triton / CUDA HessianWrapper falls back to plain PyTorch.
try:
    from triton_kernels.accumulate_hessian import accumulate_hessian
except ImportError:
    accumulate_hessian = None


def quantize_layers(
        *weights,
        hessian: torch.Tensor,
        quantize_format_name: str,
        force_rtn: bool = False,
        transform_type: str,
        dampen_ratio: float = 1e-2,
        precomputed_transform: torch.Tensor | None = None,
        biases: Sequence[torch.Tensor | None] | None = None,
) -> tuple[list[torch.nn.Module], list[dict]]:
    """
    Quantize the (fused) weight matrices using RTN/GPTQ with a block transform.
    precomputed_transform: a fixed transform shared with other layers (see quantize_layer); every split layer keeps it.
    biases: the original linears' bias tensors (None for none), kept on the QuantLinear layers.
    """
    weight: torch.Tensor = torch.cat(weights, dim=0)
    device: torch.device = weight.device
    weight_quant_result: dict = quantize_layer(
        x=weight,
        hessian=hessian,
        quantize_format_name=quantize_format_name,
        method_name='RTN' if force_rtn else 'GPTQ',
        transform_type=transform_type,
        quantize_side_name='WA',
        dampen_ratio=dampen_ratio,
        round_dtype=None,
        precomputed_transform=precomputed_transform,
    )
    sizes: list[int] = [w.size(0) for w in weights]
    e2m1_splits: tuple = weight_quant_result['e2m1'].split(sizes, dim=0)
    scale_splits: tuple = weight_quant_result['scale_quant'].split(sizes, dim=0)
    biases: list = [None] * len(weights) if biases is None else list(biases)
    quant_layers: list[torch.nn.Module] = [
        QuantLinear(
            bias=False if bias is None else bias,  # weight-only quantization keeps the original linear's bias when it has one
            transform=weight_quant_result['transform'],
            e2m1=e2m1,
            scale_quant=scale_quant,
            weight_global_scale=weight_quant_result['global_scale'],
            activation_scale_scale=weight_quant_result['scale_scale'],  # activation reuses the weight's ss
        ).to(device=device)
        for e2m1, scale_quant, bias in zip(e2m1_splits, scale_splits, biases)
    ]
    quant_results: list[dict] = [
        {
            'transform': weight_quant_result['transform'].cpu(),
            'e2m1': e2m1.cpu(),
            'scale_quant': scale_quant.cpu(),
            'global_scale': weight_quant_result['global_scale'],  # already a python float (rtn_xxfp4 captures it via .item()), not a device tensor -> nothing to move, no .cpu()
        }
        for e2m1, scale_quant in zip(e2m1_splits, scale_splits)
    ]
    return quant_layers, quant_results


def maybe_first_element(x):
    # a transformer block returns either the hidden states tensor or a tuple led by it
    return x[0] if isinstance(x, Sequence) else x


class HessianWrapper:
    def __init__(self, collect_hessian: bool = True):
        self.hessian: torch.Tensor | None = None
        self.num_samples: int = 0
        self.collect_hessian: bool = collect_hessian  # False -> only count the samples (e.g. per-expert Hessians over the memory budget)

    def update(self, inp: torch.Tensor) -> None:
        inp = inp.flatten(end_dim=-2).contiguous()
        if self.collect_hessian:
            if self.hessian is None:
                self.hessian = torch.zeros(inp.size(-1), inp.size(-1), dtype=torch.float32, device=inp.device)
            if accumulate_hessian is not None and inp.device.type == 'cuda':
                accumulate_hessian(mat_hessian=self.hessian, mat_input=inp)  # X^T X
            else:  # no Triton / CUDA: the same sum of outer products in plain PyTorch
                inp = inp.to(dtype=torch.float32)
                self.hessian.add_(inp.t() @ inp)  # X^T X
        self.num_samples += inp.size(0)

    @property
    def mean_hessian(self) -> torch.Tensor:
        # X^T X / (number of rows); the identity when nothing was accumulated (zero hits / all-zero weights), so that quantization never divides by zero
        if self.hessian is None or self.num_samples == 0:
            return torch.eye(self.hessian.size(-1) if self.hessian is not None else 0, dtype=torch.float32)
        return self.hessian / self.num_samples


# ---------------------------------------------------------------------------------------------- #
# Transformer block discovery: where the blocks are and which of their linears play which role.
# ---------------------------------------------------------------------------------------------- #
BLOCKS_PATHS: tuple[str, ...] = ('model.layers', 'model.model.layers', 'model.transformer.h', 'layers', 'model.gpt_neox.layers', 'transformer.h')  # the common layouts, tried in order
ROUTER_NAMES: frozenset[str] = frozenset({'gate', 'router', 'shared_expert_gate'})  # the routing weights: never quantized
ATTENTION_QKV_NAMES: frozenset[str] = frozenset({'q_proj', 'k_proj', 'v_proj', 'qkv_proj', 'q_a_proj', 'q_b_proj', 'kv_a_proj_with_mqa', 'kv_b_proj'})  # read the block input (MLA included)
ATTENTION_OUT_NAMES: frozenset[str] = frozenset({'o_proj', 'out_proj'})
MLP_UP_NAMES: tuple[str, ...] = ('gate_proj', 'up_proj', 'w1', 'w3', 'fc1', 'gate_up_proj')  # read the block input; listed gate first
MLP_DOWN_NAMES: tuple[str, ...] = ('down_proj', 'w2', 'fc2')


def _leaf(name: str) -> str:
    return name.rsplit('.', 1)[-1]


def _join(prefix: str, name: str) -> str:
    return f'{prefix}.{name}' if prefix else name


def _has_attention_and_mlp(module: torch.nn.Module) -> bool:
    # a transformer block: some child / grandchild name mentions the attention and the mlp
    names: list[str] = [name for name, _ in module.named_modules()]
    return any('attn' in n.rsplit('.', 1)[-1] for n in names) and any(n.rsplit('.', 1)[-1] in ('mlp', 'block_sparse_moe', 'moe') for n in names)


def _find_transformer_blocks(model) -> tuple[torch.nn.ModuleList, torch.nn.Module, str]:
    """
    Locate the decoder blocks of any common layout.

    Returns:
        blocks: the nn.ModuleList of transformer blocks
        parent: the module holding it (its other children -- embeddings, rotary, ... -- run before the first block)
        blocks_name: the blocks' attribute name under parent
    """
    modules: dict[str, torch.nn.Module] = dict(model.named_modules())  # by name: one table gives the nested dot paths and, further down, the state-key prefix
    for path in BLOCKS_PATHS:
        blocks: torch.nn.Module | None = modules.get(path)
        if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 0:
            parent_path, _, blocks_name = path.rpartition('.')
            return blocks, modules[parent_path] if parent_path else model, blocks_name
    # unknown layout: the largest nn.ModuleList whose members look like transformer blocks
    candidates: list[tuple[str, torch.nn.ModuleList]] = [
        (name, module) for name, module in modules.items()
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0 and all(_has_attention_and_mlp(block) for block in module)
    ]
    if not candidates:
        raise ValueError('No transformer block list found in the model.')
    full_name, blocks = max(candidates, key=lambda item: len(item[1]))
    parent_path, _, blocks_name = full_name.rpartition('.')
    return blocks, modules[parent_path] if parent_path else model, blocks_name


@dataclasses.dataclass
class ExpertGroup:
    # the routed experts of one block: `experts_name` is the nn.ModuleList's name relative to the block, `mlp_name` its parent (whose input, before routing, is every expert's input distribution)
    experts_name: str
    mlp_name: str
    w13: list[list[str]]  # per expert: the gate / up projection names (relative to the block)
    w2: list[list[str]]  # per expert: the down projection names

    def __len__(self) -> int:
        return len(self.w13)


@dataclasses.dataclass
class BlockModules:
    layer_sequences: list[list[str]]  # the non-expert linears, one inner list per jointly quantized (fused) group
    routers: list[str]  # skipped
    experts: ExpertGroup | None


def _group_by_in_features(names: list[str], linears: dict[str, torch.nn.Linear], fuse: bool) -> list[list[str]]:
    # projections reading the same input share their transform when fused; otherwise each is quantized on its own
    groups: dict[int, list[str]] = {}
    for name in names:
        groups.setdefault(linears[name].in_features, []).append(name)
    return [group for group in groups.values() for group in ([group] if fuse else [[name] for name in group])]


def _discover_block_modules(block: torch.nn.Module, use_fused_layers: bool) -> BlockModules:
    linears: dict[str, torch.nn.Linear] = {name: module for name, module in block.named_modules() if isinstance(module, torch.nn.Linear)}
    routers: list[str] = [name for name in linears if _leaf(name) in ROUTER_NAMES]

    # routed experts: an nn.ModuleList whose children each hold an up- and a down-projection linear directly
    experts: ExpertGroup | None = None
    expert_lists: list[tuple[str, list[list[str]]]] = []  # every nn.ModuleList whose children each hold the up- and down-projection linears directly
    for name, module in block.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            child_linears: list[list[str]] = [[f'{name}.{i}.{leaf}' for leaf, child in expert.named_children() if isinstance(child, torch.nn.Linear)] for i, expert in enumerate(module)]
            if all(any(_leaf(n) in MLP_UP_NAMES for n in names) and any(_leaf(n) in MLP_DOWN_NAMES for n in names) for names in child_linears):
                expert_lists.append((name, child_linears))
    if expert_lists:  # the one literally called 'experts' (a 'shared_experts' list looks the same but is not routed)
        name, child_linears = next(((name, names) for name, names in expert_lists if _leaf(name) == 'experts'), expert_lists[0])
        sort_key = lambda n: (MLP_UP_NAMES + MLP_DOWN_NAMES).index(_leaf(n))  # noqa: E731 -- gate before up, w1 before w3
        experts = ExpertGroup(
            experts_name=name,
            mlp_name=name.rpartition('.')[0],
            w13=[sorted([n for n in names if _leaf(n) in MLP_UP_NAMES], key=sort_key) for names in child_linears],
            w2=[sorted([n for n in names if _leaf(n) in MLP_DOWN_NAMES], key=sort_key) for names in child_linears],
        )
    # attention: the q / k / v (or MLA) projections read the same input -> one group when fused; the output projection stands alone.
    # MLA reads the block input in two stages -- the *_a_proj directly, the *_b_proj through the a-projections' outputs -- so a stage never fuses with the next
    attention: list[list[str]] = []
    for names in ([n for n in linears if _leaf(n) in ATTENTION_QKV_NAMES and 'attn' in n], [n for n in linears if _leaf(n) in ATTENTION_OUT_NAMES and 'attn' in n]):
        for second_stage in (False, True):
            stage_names: list[str] = [n for n in names if _leaf(n).endswith('b_proj') == second_stage]
            for in_features in sorted({linears[n].in_features for n in stage_names}, reverse=True):
                attention += _group_by_in_features([n for n in stage_names if linears[n].in_features == in_features], linears, use_fused_layers)

    # dense mlp + shared expert(s): any module -- outside the routed experts -- holding the up- and down-projection linears directly
    # ('mlp', 'mlp.shared_expert', 'mlp.shared_experts.0', 'block_sparse_moe.shared_experts', ...)
    containers: list[str] = sorted(
        name for name, module in block.named_modules()
        if experts is None or not (name == experts.experts_name or name.startswith(f'{experts.experts_name}.'))  # an expert module looks like an mlp too; it is handled as an expert
        and any(isinstance(child, torch.nn.Linear) and _leaf(child_name) in MLP_UP_NAMES for child_name, child in module.named_children())
        and any(isinstance(child, torch.nn.Linear) and _leaf(child_name) in MLP_DOWN_NAMES for child_name, child in module.named_children())
    )
    mlp: list[list[str]] = []
    for name in containers:
        ups: list[str] = [_join(name, n) for n in MLP_UP_NAMES if _join(name, n) in linears]
        downs: list[str] = [_join(name, n) for n in MLP_DOWN_NAMES if _join(name, n) in linears]
        mlp += _group_by_in_features(ups, linears, use_fused_layers) + [[n] for n in downs]

    return BlockModules(layer_sequences=attention + mlp, routers=routers, experts=experts)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------------------------- #
# nvfp4 activation global scale calibration
# ---------------------------------------------------------------------------------------------- #
LOG2_LO, LOG2_HI, NUM_BINS = -24., 24., 2048  # log2|T x| histogram range (covers ~6e-8 .. 1.7e7) and resolution


def _magnitude_histogram(y: torch.Tensor) -> tuple[torch.Tensor, int]:
    # one log-magnitude histogram of the transformed input (..., d): counts (NUM_BINS,) and the number of elements
    magnitude: torch.Tensor = y.abs().flatten().clamp_min(2. ** LOG2_LO).log2().clamp(LOG2_LO, LOG2_HI)
    return torch.histc(magnitude.to(dtype=torch.float32), bins=NUM_BINS, min=LOG2_LO, max=LOG2_HI).to(dtype=torch.float64), magnitude.numel()


def _quantile_global_scale(counts: torch.Tensor, total: int, scale_scale: torch.Tensor, activation_quantile: float) -> float | None:
    # gs such that the activation_quantile of |T x| lands at the clip threshold (the top 1 - q clips); None when nothing was measured
    if total == 0:
        return None
    target: torch.Tensor = torch.as_tensor(activation_quantile * total, dtype=torch.float64, device=counts.device)
    bin_index: int = min(int(torch.searchsorted(counts.cumsum(dim=0), target).item()), NUM_BINS - 1)
    quantile_magnitude: float = 2. ** (LOG2_LO + (bin_index + 1) * (LOG2_HI - LOG2_LO) / NUM_BINS)  # upper edge of the crossing bin
    clip_divisor: float = torch.finfo(torch.float8_e4m3fn).max * scale_scale.item()  # finfo(e4m3).max * ss == 448 * 6 == 2688
    return quantile_magnitude / clip_divisor


@torch.no_grad()
def calibrate_activation_global_scale(
        block: torch.nn.Module,
        layer_names: list[str],
        input_args: list[tuple],
        input_kwargs: list[dict],
        device: torch.device,
        activation_quantile: float,
        shared_activation_groups: dict[str, list[str]] | None = None,
    pooled_activation_groups: dict[str, list[str]] | None = None,
) -> None:
    """
    Empirically set each nvfp4 QuantLinear's per-tensor activation_global_scale. An element of the activation
    clips iff |T x| > finfo(e4m3).max * scale_scale * gs, so we run the calibration data through the (already
    quantized) block and, per layer, accumulate a log-magnitude histogram of the TRANSFORMED input |T x| (exactly
    what the QuantLinear quantizes), then size gs so the activation_quantile of that magnitude lands at the clip
    threshold (the top 1 - q clips). A full-pass histogram -- not the Hessian -- is required because activations
    are heavy-tailed: the scale must track the real peaks, which the variance cannot predict. mxfp4 layers are
    skipped (they keep the inherited weight gs), and so is a layer that saw no activation (a zero-hit expert: no
    measurement, inherited gs). The input hooks fire before each QuantLinear's own forward, so the measured
    magnitudes do not depend on the current (pre-calibration) gs.
    shared_activation_groups: {source module name (relative to the block): layer names}: all those layers share one
    transform and read the source module's input (e.g. every gate / up projection of a MoE layer, before routing),
    so one histogram of |T x| over that input -- all the tokens, hit or not -- gives all of them ONE gs.
    pooled_activation_groups: {member layer name: layer names}: the members have their own transforms (so each measures
    its own |T x| histogram) but must still share ONE gs: it is the activation_quantile of the SUM of their histograms.
    """
    pooled_activation_groups = pooled_activation_groups or {}
    e4m3: torch.dtype = torch.float8_e4m3fn
    nvfp4_layers: dict[str, QuantLinear] = {
        name: layer for name in layer_names if isinstance(layer := block.get_submodule(name), QuantLinear) and layer.scale_quant.dtype == e4m3
    }
    if not nvfp4_layers:
        return

    # every layer of a shared group measures through its source module instead
    sources: dict[str, str] = {name: source for source, names in (shared_activation_groups or {}).items() for name in names}
    counts: dict[str, torch.Tensor] = {key: torch.zeros(NUM_BINS, dtype=torch.float64, device=device) for key in list(nvfp4_layers) + list((shared_activation_groups or {}).keys())}
    totals: dict[str, int] = {key: 0 for key in counts}

    def make_hook(key: str, layer: QuantLinear):
        def hook(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
            x: torch.Tensor = args[0] if len(args) > 0 else kwargs['hidden_states']
            # mirror QuantLinear._quantize_torch: transform the input the same way the forward will (y = T x)
            transform: torch.Tensor | None = None if layer.transform is None else layer.transform.to(dtype=x.dtype)
            if transform is not None and transform.dim() == 2:  # shared 2D -> per-block stack
                transform = transform.unsqueeze(0).expand(layer.in_features // layer.group_size, -1, -1)
            y: torch.Tensor = x if transform is None else apply_block_transform(x=x, transform=transform, is_inverse_transpose=False, high_dtype=torch.float32, round_dtype=x.dtype)
            histogram, numel = _magnitude_histogram(y)
            counts[key] += histogram
            totals[key] += numel
        return hook

    # a layer measures its own input; the members of a shared group all measure their source module's input through the first member's transform
    handles = [
        layer.register_forward_pre_hook(make_hook(name, layer), with_kwargs=True)
        for name, layer in nvfp4_layers.items() if name not in sources
    ] + [
        block.get_submodule(source).register_forward_pre_hook(make_hook(source, block.get_submodule(names[0])), with_kwargs=True)
        for source, names in (shared_activation_groups or {}).items()
    ]
    for inp_args, inp_kwargs in zip(input_args, input_kwargs):
        block(*to(inp_args, device=device), **to(inp_kwargs, device=device))
    for handle in handles:
        handle.remove()

    # a member of a pooled group takes the group's gs (one per group, from the summed histograms); every other layer its own
    group_of: dict[str, list[str]] = {name: names for names in pooled_activation_groups.values() for name in names}
    done: set[str] = set()
    for name, layer in nvfp4_layers.items():
        key: str = sources.get(name, name)
        members: list[str] = [member for member in group_of.get(name, [name]) if member in nvfp4_layers and member not in sources]
        if name in sources:  # a member of a shared group: one gs from the source's histogram (all the members, below)
            members = [name]
        elif name in done:
            continue
        done.update(members)
        gs: float | None = _quantile_global_scale(
            counts[key] + sum((counts[sources.get(member, member)] for member in members[1:]), start=torch.zeros_like(counts[key])),
            totals[key] + sum(totals[sources.get(member, member)] for member in members[1:]),
            layer.activation_scale_scale,
            activation_quantile,
        )
        if gs is not None:
            for member in (members if name in sources else [m for m in members if m not in sources]):  # a shared group: every member takes the source's gs
                nvfp4_layers[member].activation_global_scale.fill_(gs)


# ---------------------------------------------------------------------------------------------- #
# MoE statistics: the pre-routing input Hessian, and per-expert sample counts / Hessians
# ---------------------------------------------------------------------------------------------- #
class MoECalibration:
    def __init__(self, block: torch.nn.Module, experts: ExpertGroup, collect_expert_h1: bool):
        self.experts: ExpertGroup = experts
        self.moe: HessianWrapper = HessianWrapper()  # every token of the layer, before routing
        self.h1: list[HessianWrapper] = [HessianWrapper(collect_hessian=collect_expert_h1) for _ in range(len(experts))]  # per expert: the tokens routed to its gate / up projections
        self.h2: list[HessianWrapper] = [HessianWrapper() for _ in range(len(experts))]  # per expert: the input of its down projection
        self.handles: list[torch.utils.hooks.RemovableHandle] = [block.get_submodule(experts.mlp_name).register_forward_pre_hook(self._moe_hook, with_kwargs=True)]
        for idx in range(len(experts)):
            for names, wrappers in ((experts.w13, self.h1), (experts.w2, self.h2)):
                self.handles += [block.get_submodule(names[idx][0]).register_forward_hook(lambda module, args, output, wrapper=wrappers[idx]: wrapper.update(args[0]))]

    def _moe_hook(self, module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        self.moe.update(args[0] if len(args) > 0 else kwargs['hidden_states'])

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def _quantize_moe_experts(
        block: torch.nn.Module,
        experts: ExpertGroup,
        calibration: MoECalibration,
        quantize_format_name: str,
        transform_type: str,
        dampen_ratio: float,
        force_rtn: bool,
        min_expert_samples: int,
        shared_moe_t1: bool,
        use_fused_layers: bool,
        device: torch.device,
) -> tuple[dict[str, torch.nn.Module], dict[str, dict], dict]:
    """
    Two-stage calibration of the routed experts of one block.
      w13 (gate / up): one layer-shared transform T1 -- from the expert-averaged weight Gram and the pre-routing Hessian H_moe -- when shared_moe_t1;
      each expert's own Hessian drives its GPTQ when it has enough samples, else H_moe.
      w2 (down): an independent WUSH transform per expert; a cold expert (fewer than min_expert_samples hits) falls back to the identity Hessian
      + the orthogonal Hadamard transform + RTN, which needs no Cholesky and cannot produce NaN.
    """
    num_experts: int = len(experts)
    hessian_moe: torch.Tensor = calibration.moe.mean_hessian.to(device=device)  # (H, H), or I when the layer saw no calibration token at all
    block_size: int = {'MXFP4': 32, 'NVFP4': 16}[quantize_format_name.upper()]
    fallback_w13: int = sum(not (wrapper.num_samples >= min_expert_samples and wrapper.hessian is not None) for wrapper in calibration.h1)

    # the layer-shared T1: W_b.t() W_b summed over every expert's gate / up weights, averaged over all their rows
    transform_1: torch.Tensor | None = None
    if shared_moe_t1:
        weights_13: list[torch.Tensor] = [block.get_submodule(name).weight for names in experts.w13 for name in names]  # (I, H) each
        gram_w13: torch.Tensor = torch.stack([compute_block_weight_gram(weight, block_size) for weight in weights_13]).sum(dim=0) / sum(weight.size(0) for weight in weights_13)  # (H // G, G, G)
        transform_1 = compute_shared_wush_transform(gram_weight=gram_w13, hessian=hessian_moe, block_size=block_size, transform_type=transform_type, dampen_ratio=dampen_ratio)  # (H // G, G, G)

    quant_layers: dict[str, torch.nn.Module] = {}
    quant_results: dict[str, dict] = {}

    def quantize(names: list[str], hessian: torch.Tensor, transform_type_: str, force_rtn_: bool, precomputed_transform: torch.Tensor | None, fused: bool) -> None:
        # quantize the linears in `names` jointly when fused (they then share one transform / weight gs), else one by one
        for group in ([names] if fused else [[name] for name in names]):
            layers, results = quantize_layers(
                *[block.get_submodule(name).weight for name in group],
                biases=[getattr(block.get_submodule(name), 'bias', None) for name in group],
                hessian=hessian.to(device=device),
                quantize_format_name=quantize_format_name,
                force_rtn=force_rtn_,
                transform_type=transform_type_,
                dampen_ratio=dampen_ratio,
                precomputed_transform=precomputed_transform,
            )
            quant_layers.update(dict(zip(group, layers)))
            quant_results.update(dict(zip(group, results)))

    # w13
    for idx in range(num_experts):
        warm: bool = calibration.h1[idx].num_samples >= min_expert_samples and calibration.h1[idx].hessian is not None
        hessian_1: torch.Tensor = calibration.h1[idx].mean_hessian if warm else hessian_moe  # (H, H): the expert's own input Gram, or the layer's
        no_data: bool = not warm and calibration.moe.num_samples == 0  # nothing at all was measured for this expert
        quantize(experts.w13[idx], hessian_1, 'H' if no_data else transform_type, force_rtn or no_data, transform_1, use_fused_layers)
    # w2: per-expert transform; cold experts get the safe RTN + Hadamard path (the identity transform where no Hadamard of that size exists)
    cold_w2: int = 0
    for idx in range(num_experts):
        names: list[str] = experts.w2[idx]
        warm: bool = calibration.h2[idx].num_samples >= min_expert_samples
        if warm:
            quantize(names, calibration.h2[idx].mean_hessian, transform_type, force_rtn, None, True)
        else:
            cold_w2 += 1
            intermediate: int = block.get_submodule(names[0]).in_features
            quantize(names, torch.eye(intermediate, dtype=torch.float32), 'H' if _is_power_of_two(intermediate) else 'I', True, None, True)
    for layer in quant_layers.values():
        layer.to(device=device)

    # nvfp4: every expert's gate / up projection shares ONE activation global scale -- the expert's gate weight gs, same value for all until (and
    # unless) the quantile calibration sets one. Fused layers already agree on the weight gs; unfused ones do not, and a cold expert (no
    # calibration hit, inherited gs) would otherwise keep two different values.
    if quantize_format_name.upper() == 'NVFP4':
        for idx in range(num_experts):
            for name in experts.w13[idx]:
                quant_layers[name].activation_global_scale = quant_layers[experts.w13[idx][0]].weight_global_scale.clone()

    # with the layer-shared T1 and fused gate / up, one histogram of the layer's pre-routing input gives all the experts ONE gs
    shared_w13_activation: bool = quantize_format_name.upper() == 'NVFP4' and shared_moe_t1 and use_fused_layers

    # otherwise (unfused gate / up, or per-expert T1): one expert's gate / up still share ONE gs -- the quantile of their two summed |T x|
    # histograms (each keeps its own transform), instead of two gs that would silently diverge
    pooled_activation_groups: dict[str, list[str]] | None = None
    if quantize_format_name.upper() == 'NVFP4' and not shared_w13_activation:
        pooled_activation_groups = {experts.w13[idx][0]: experts.w13[idx] for idx in range(num_experts) if len(experts.w13[idx]) > 1}

    info: dict = {
        'num_experts': num_experts,
        'collect_expert_h1': calibration.h1[0].collect_hessian,
        'fallback_w13': fallback_w13,
        'cold_w2': cold_w2,
        'shared_activation_groups': {experts.mlp_name: [name for names in experts.w13 for name in names]} if shared_w13_activation else None,
        'pooled_activation_groups': pooled_activation_groups,
    }
    return quant_layers, quant_results, info


@torch.no_grad()
def quantize_model(
        model,
        calibration_data: list[torch.Tensor],
        quantize_format_name: str,
        transform_type: str,
        dampen_ratio: float,
        activation_quantile: float | None,
        force_rtn: bool,
        device: torch.device,
        cpu_offload_modules: bool,
        cpu_offload_activations: bool,
        use_fused_layers: bool = True,
        min_expert_samples: int = 64,
        shared_moe_t1: bool = True,
        max_expert_hessian_bytes: int = 2 ** 31,
) -> dict[str, dict]:
    """
    use_fused_layers: quantize the projections that read the same input jointly (q / k / v, gate / up: one shared transform), the vllm layout; off -> one linear at a time.
    min_expert_samples: the cold-expert threshold; a routed expert with fewer calibration hits falls back to the shared / identity Hessian.
    shared_moe_t1: all the experts of a layer share one w13 transform (computed once, from the expert-averaged weight Gram), and for nvfp4 one activation global scale.
    max_expert_hessian_bytes: the budget for the per-expert w13 Hessians E * H * H * 4; over it they are skipped and every expert uses the pre-routing layer Hessian.
    """
    print('Quantization started.')
    quantized_state_dict: dict[str, dict] = {}
    act_offload_device: torch.device = torch.device('cpu') if cpu_offload_activations else device
    blocks, blocks_parent, blocks_name = _find_transformer_blocks(model)
    blocks_prefix: str = f'{next(name for name, module in model.named_modules() if module is blocks)}.'  # the blocks' full dotted path from the model root, e.g. 'model.layers.'

    # catch the inputs to the first transformer block with a pre-hook that interrupts the forward, so the partial forward never reaches any block past the first one
    class ForwardInterrupt(Exception):
        pass

    def catcher_hook(_, block_args, block_kwargs):
        raise ForwardInterrupt(block_args, block_kwargs)

    catcher_handle: torch.utils.hooks.RemovableHandle = blocks[0].register_forward_pre_hook(catcher_hook, prepend=True, with_kwargs=True)

    # the partial forward up to blocks[0] needs the non-block submodules (embeddings, rotary, ...) on-device; stream them in while the rest of the model stays cpu-offloaded
    auxiliary_layers: dict[str, torch.nn.Module] = {k: v for k, v in blocks_parent.named_children() if k != blocks_name}
    if cpu_offload_modules:
        for auxiliary_layer in auxiliary_layers.values():
            auxiliary_layer.to(device=device)

    input_args: list[tuple] = []
    input_kwargs: list[dict] = []
    for sample in calibration_data:
        try:
            model(sample.to(device=device))
        except ForwardInterrupt as caught:
            input_args.append(to(caught.args[0], device=act_offload_device))
            input_kwargs.append(to(caught.args[1], device=act_offload_device))

    catcher_handle.remove()
    if cpu_offload_modules:
        for auxiliary_layer in auxiliary_layers.values():
            auxiliary_layer.cpu()

    layer_id2name: dict[int, str] = {}
    hessian_wrappers: dict[str, HessianWrapper] = {}

    # one shared hook for all layers; dispatch to the right wrapper by module identity
    def hessian_hook(module, inp, __):
        hessian_wrappers[layer_id2name[id(module)]].update(inp[0])

    # Iterate over transformer blocks
    for block_idx, block in enumerate(blocks):
        print(f'Processing block {block_idx}...')
        if cpu_offload_modules:
            block.to(device=device)

        # which linears this block has, and how they are grouped (fused projections vs one at a time)
        block_modules: BlockModules = _discover_block_modules(block, use_fused_layers)
        layer_sequences: list[list[str]] = block_modules.layer_sequences
        print('Layer sequences:', layer_sequences)

        # register the hessian hooks, then run the calibration data through the block to accumulate the hessians and reference outputs
        hessian_handles: dict[str, torch.utils.hooks.RemovableHandle] = {}
        for layer_name, *_ in layer_sequences:
            layer: torch.nn.Module = block.get_submodule(layer_name)
            layer_id2name[id(layer)] = layer_name
            hessian_wrappers[layer_name] = HessianWrapper()
            hessian_handles[layer_name] = layer.register_forward_hook(hessian_hook)
        calibration: MoECalibration | None = None
        if block_modules.experts is not None:
            experts: ExpertGroup = block_modules.experts
            num_experts: int = len(experts)
            hidden: int = block.get_submodule(experts.w13[0][0]).in_features
            collect_expert_h1: bool = num_experts * hidden * hidden * 4 <= max_expert_hessian_bytes  # e.g. DeepSeek-V3 (256 x 7168^2 x 4) exceeds the default budget -> skip the per-expert Hessians
            calibration = MoECalibration(block, experts, collect_expert_h1)
        output_ref: list[torch.Tensor] = []
        for inp_args, inp_kwargs in zip(input_args, input_kwargs):
            output_ref.append(maybe_first_element(block(*to(inp_args, device=device), **to(inp_kwargs, device=device))).to(device=act_offload_device))
        for h in hessian_handles.values():
            h.remove()
        if calibration is not None:
            calibration.remove()

        # try quantization with different configs
        configs: list[tuple] = list(itertools.product(
            [('force_rtn', v) for v in [force_rtn]],
            [('transform_type', v) for v in [transform_type]],
        ))
        print(configs)
        quant_layers: dict[tuple, dict[str, torch.nn.Module]] = {config: {} for config in configs}
        quant_results: dict[tuple, dict[str, dict]] = {config: {} for config in configs}
        for layer_sequence in layer_sequences:
            hessian: torch.Tensor = hessian_wrappers[layer_sequence[0]].mean_hessian  # mean Hessian: the accumulated X^T X divided by the number of calibration rows
            weights = [block.get_submodule(layer_name).weight for layer_name in layer_sequence]
            for config in configs:
                quant_sequence_layers, quant_sequence_results = quantize_layers(
                    *weights,
                    biases=[getattr(block.get_submodule(layer_name), 'bias', None) for layer_name in layer_sequence],
                    hessian=hessian,
                    quantize_format_name=quantize_format_name,
                    dampen_ratio=dampen_ratio,
                    **dict(config),
                )
                quant_layers[config].update({layer_name: qlinear_layer for layer_name, qlinear_layer in zip(layer_sequence, quant_sequence_layers)})
                quant_results[config].update({layer_name: quant_result for layer_name, quant_result in zip(layer_sequence, quant_sequence_results)})
        moe_info: dict = {}
        if calibration is not None:
            for config in configs:
                moe_layers, moe_results, moe_info = _quantize_moe_experts(
                    block=block,
                    experts=block_modules.experts,
                    calibration=calibration,
                    quantize_format_name=quantize_format_name,
                    dampen_ratio=dampen_ratio,
                    min_expert_samples=min_expert_samples,
                    shared_moe_t1=shared_moe_t1,
                    use_fused_layers=use_fused_layers,
                    device=device,
                    **dict(config),
                )
                quant_layers[config].update(moe_layers)
                quant_results[config].update(moe_results)
        if block_modules.experts is not None:
            print(
                f'MoE block {block_idx}: experts={moe_info["num_experts"]}, shared T1={shared_moe_t1}'
                + ('' if moe_info['collect_expert_h1'] else ' (per-expert w13 Hessians skipped: over the memory budget)')
                + f', w13 experts falling back to H_moe={moe_info["fallback_w13"]}, cold w2 experts (RTN + Hadamard)={moe_info["cold_w2"]}, skipped routers={block_modules.routers}'
            )

        # Score each config by the block's output reconstruction error against the fp reference, and -- in the
        # SAME forward pass -- capture that config's outputs (which are exactly the next-block inputs). The best
        # config's captured outputs are then reused for propagation, so the metric and the data come from one pass
        # (no separate propagation forward). Only the best-so-far outputs are kept, so memory stays at one output
        # set regardless of the number of configs.
        best_config: tuple | None = None
        best_l2: float = float('inf')
        best_outputs: list[torch.Tensor] | None = None
        for config in configs:
            for layer_name, quant_layer in quant_layers[config].items():
                block.set_submodule(layer_name, quant_layer)
            # opt-in: calibrate THIS config's nvfp4 activation global scales BEFORE scoring, so both the L2 metric
            # and the captured outputs reflect the calibrated model. Default (None) keeps the inherited weight gs
            # and runs no extra pass. Configs own distinct QuantLinear objects, so this never leaks across configs.
            if activation_quantile is not None:
                calibrate_activation_global_scale(
                    block=block,
                    layer_names=list(quant_layers[config]),
                    input_args=input_args,
                    input_kwargs=input_kwargs,
                    device=device,
                    activation_quantile=activation_quantile,
                    shared_activation_groups=moe_info.get('shared_activation_groups'),
                    pooled_activation_groups=moe_info.get('pooled_activation_groups'),
                )
            _losses: list[torch.Tensor] = []
            _outputs: list[torch.Tensor] = []
            for inp_args, inp_kwargs, out_ref in zip(input_args, input_kwargs, output_ref):
                out: torch.Tensor = maybe_first_element(block(*to(inp_args, device=device), **to(inp_kwargs, device=device)))
                _losses.append(torch.linalg.vector_norm(out - out_ref.to(device=out.device), dtype=torch.float32).pow(2.) / out_ref.numel())
                _outputs.append(out.to(device=act_offload_device))
            l2_loss: float = torch.stack(_losses).mean().item()
            print('l2_loss', config, l2_loss)
            if l2_loss < best_l2:  # strict '<' keeps the first min, matching the previous min(l2_losses, key=...)
                best_config, best_l2, best_outputs = config, l2_loss, _outputs

        # install the best config and record its results (its gs is already calibrated on its own QuantLinear
        # objects, so re-installing restores the exact state its outputs were captured under)
        best_quant_layers: dict[str, torch.nn.Module] = quant_layers[best_config]
        best_quant_results: dict[str, dict] = quant_results[best_config]
        print('best_config', best_config, 'l2_loss', best_l2)
        for layer_name, quant_layer in best_quant_layers.items():
            block.set_submodule(layer_name, quant_layer)
            quantized_state_dict[f'{blocks_prefix}{block_idx}.{layer_name}'] = best_quant_results[layer_name]

        # propagate the quantized block's outputs as the inputs to the next block -- reuse the best config's
        # outputs captured during scoring (no extra forward pass). The captured output is moved to each
        # input's own device (it may live on the activation offload device) rather than assigned across devices.
        for sample_idx, (inp_args, inp_kwargs, out) in enumerate(zip(input_args, input_kwargs, best_outputs)):
            if len(inp_args) > 0:
                input_args[sample_idx] = (out.to(device=inp_args[0].device), *inp_args[1:])
            elif 'hidden_states' in inp_kwargs:
                input_kwargs[sample_idx]['hidden_states'] = out.to(device=inp_kwargs['hidden_states'].device)
            else:
                raise ValueError('Unsupported block input format.')

        layer_id2name.clear()
        hessian_wrappers.clear()
        if cpu_offload_modules:
            block.cpu()
        clear_device_cache(garbage_collection=True)

    print('Quantization finished.')
    return quantized_state_dict
