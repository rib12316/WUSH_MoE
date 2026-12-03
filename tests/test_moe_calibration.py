"""
CPU-only end-to-end tests of the MoE calibration and the fused export: a small synthetic transformer (no HF
download, no CUDA / Triton, no scipy) with a router, a shared expert + its gate, and routed experts -- one of
which is deliberately never routed to (zero hits).
"""
import math

import pytest
import torch
from safetensors.torch import save_file

import quant_hf
import quantize_model as qm
from block_transform import compute_block_weight_gram, compute_shared_wush_transform, get_normalized_hadamard_transform
from compute_gram import dampen_gram, get_diag_block, get_gram, invert_gram
from quant_module import QuantLinear
from quantize_fp4 import dequant_xxfp4
from quantize_layer import quantize_layer

HIDDEN, INTERMEDIATE, NUM_HEADS, NUM_EXPERTS, TOP_K, VOCAB, NUM_LAYERS = 64, 64, 4, 4, 2, 97, 2
ACTIVE_EXPERTS, COLD_EXPERT = (0, 1, 2), 3  # the router weight of COLD_EXPERT is driven to -inf-like logits -> never in the top-k
GROUP_SIZE = {'mxfp4': 32, 'nvfp4': 16}


# ---------------------------------------------------------------------------------------------- #
# the synthetic model
# ---------------------------------------------------------------------------------------------- #
class MLP(torch.nn.Module):
    def __init__(self, names: tuple[str, ...] = ('gate_proj', 'up_proj', 'down_proj')):
        super().__init__()
        self.gate, self.up, self.down = names
        setattr(self, self.gate, torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False))  # like the LLaMA / Qwen / Mixtral linears: no mlp bias
        setattr(self, self.up, torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False))
        setattr(self, self.down, torch.nn.Linear(INTERMEDIATE, HIDDEN, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return getattr(self, self.down)(torch.nn.functional.silu(getattr(self, self.gate)(x)) * getattr(self, self.up)(x))


class MoEMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(HIDDEN, NUM_EXPERTS, bias=True)  # the router
        with torch.no_grad():  # expert COLD_EXPERT: a zero weight row + a large negative logit -> never in the top-k
        # (a large negative weight row alone is not: the logit is w_c . x, whose sign depends on x)
            self.gate.weight[COLD_EXPERT] = 0.
            self.gate.bias[COLD_EXPERT] = -1e4
        self.shared_expert = MLP()
        self.shared_expert_gate = torch.nn.Linear(HIDDEN, 1, bias=False)
        self.experts = torch.nn.ModuleList([MLP() for _ in range(NUM_EXPERTS)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routing: torch.Tensor = torch.softmax(self.gate(hidden_states).float(), dim=-1)  # (..., E)
        weights, top_k = torch.topk(routing, TOP_K, dim=-1)  # (..., k), (..., k)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        out: torch.Tensor = (self.shared_expert_gate(hidden_states).sigmoid() * self.shared_expert(hidden_states)).float()  # (..., H)
        for idx, expert in enumerate(self.experts):  # Mixtral-style dispatch: an expert only ever sees the tokens routed to it
            hit: torch.Tensor = (top_k == idx).any(dim=-1)  # (...,)
            if not hit.any():
                continue  # a zero-hit expert is never called at all
            out[hit] += ((weights * (top_k == idx)).sum(dim=-1)[hit])[:, None] * expert(hidden_states[hit].float())
        return out.to(dtype=hidden_states.dtype)


class Attention(torch.nn.Module):
    def __init__(self, bias: bool):
        super().__init__()
        self.q_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=bias)
        self.k_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=bias)
        self.v_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=bias)
        self.o_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = hidden_states.shape
        d = HIDDEN // NUM_HEADS
        q, k, v = [proj(hidden_states).view(b, t, NUM_HEADS, d).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)]  # (b, h, t, d)
        scores: torch.Tensor = q.float() @ k.float().transpose(-2, -1) / math.sqrt(d)  # (b, h, t, t)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask[:, None, None, :].bool(), float('-inf'))
        out: torch.Tensor = (torch.softmax(scores, dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(b, t, HIDDEN)
        return self.o_proj(out)


class Block(torch.nn.Module):
    def __init__(self, moe: bool, attn_bias: bool, container: str):
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(HIDDEN)
        self.self_attn = Attention(bias=attn_bias)
        self.post_attention_layernorm = torch.nn.LayerNorm(HIDDEN)
        setattr(self, container, MoEMLP() if moe else MLP())

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None, **_):
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        mlp = next(child for name, child in self.named_children() if name not in ('input_layernorm', 'self_attn', 'post_attention_layernorm'))
        hidden_states = hidden_states + mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, None


class Core(torch.nn.Module):
    def __init__(self, moe: bool, attn_bias: bool, container: str):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, HIDDEN)
        self.layers = torch.nn.ModuleList([Block(moe, attn_bias, container) for _ in range(NUM_LAYERS)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:  # the HF convention: the blocks take keyword arguments
            hidden_states, _ = layer(hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids)
        return hidden_states


class CausalLM(torch.nn.Module):
    def __init__(self, moe: bool = True, attn_bias: bool = True, container: str = 'mlp'):
        super().__init__()
        self.model = Core(moe, attn_bias, container)
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        return self.lm_head(self.model(input_ids, attention_mask=attention_mask))


def make_model(moe: bool = True, **kwargs) -> CausalLM:
    torch.manual_seed(0)
    return CausalLM(moe, **kwargs).eval().requires_grad_(False)


def calibration_data(num_samples: int = 4, seed: int = 1) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (2, 32), generator=g) for _ in range(num_samples)]


def run_quantization(model, **overrides) -> dict[str, dict]:
    kwargs = dict(
        calibration_data=calibration_data(),
        quantize_format_name='mxfp4',
        transform_type='wush',
        dampen_ratio=1e-2,
        activation_quantile=None,
        force_rtn=False,
        device=torch.device('cpu'),
        cpu_offload_modules=True,
        cpu_offload_activations=True,
        use_fused_layers=True,
        min_expert_samples=64,
        shared_moe_t1=True,
    )
    kwargs.update(overrides)
    return qm.quantize_model(model=model, **kwargs)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm())).item()


def dequant_weight(layer: QuantLinear) -> torch.Tensor:
    e2m1, scale_quant = layer._weight
    return dequant_xxfp4(e2m1, scale_quant, layer.weight_global_scale, dtype=torch.float32)


def block_mlp(block: Block) -> torch.nn.Module:
    return block.mlp if hasattr(block, 'mlp') else block.block_sparse_moe


def is_orthogonal(transform: torch.Tensor) -> bool:
    eye = torch.eye(transform.size(-1), dtype=torch.float64)
    return torch.allclose(transform.double() @ transform.double().transpose(-2, -1), eye.expand(transform.shape[:-2] + (-1, -1)), atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------------------------- #
# 1. the primitives
# ---------------------------------------------------------------------------------------------- #
def test_hadamard_is_orthogonal_sylvester():
    for size in (1, 2, 4, 16, 32):
        h = get_normalized_hadamard_transform(size, dtype=torch.float64)
        assert h.shape == (size, size) and torch.allclose((h * math.sqrt(size)).abs(), torch.ones_like(h), atol=1e-12, rtol=0)  # entries +-1 / sqrt(n)
        assert torch.allclose(h @ h.t(), torch.eye(size, dtype=torch.float64), atol=1e-12, rtol=0)
        if size > 1:  # H_2n = [[H, H], [H, -H]] (compare the sign pattern, which is exact)
            half = get_normalized_hadamard_transform(size // 2, dtype=torch.float64).sign()
            full = h.sign()
            assert torch.equal(full[:half.size(0)], half.repeat(1, 2)) and torch.equal(full[half.size(0):], torch.cat([half, -half], dim=1))
    with pytest.raises(ValueError):
        get_normalized_hadamard_transform(12)
    assert get_normalized_hadamard_transform(16, dtype=torch.float32).dtype == torch.float32


def test_dampen_gram_zero_diagonal_stays_invertible():
    zero = torch.zeros(3, 2, 2)
    dampened = dampen_gram(zero, ratio=1e-2)
    assert torch.allclose(dampened, torch.eye(2) * 1e-6, atol=1e-12, rtol=1e-6) and zero.eq(0).all()  # the eps floor, and not in-place
    assert torch.allclose(invert_gram(dampened) @ dampened, torch.eye(2).expand(3, 2, 2), atol=1e-4, rtol=1e-4)
    gram = get_gram(torch.randn(5, 4), dtype=torch.float32)
    assert torch.equal(dampen_gram(gram, ratio=1e-2), gram + 1e-2 * gram.diagonal().mean() * torch.eye(4))  # untouched for a non-zero gram
    for transform_type in 'WUSH', 'H', 'I', 'R':  # no Cholesky crash on the all-zero Hessian
        t = compute_shared_wush_transform(torch.zeros(2, 16, 16), torch.zeros(32, 32), 16, transform_type=transform_type)
        assert t.shape == (2, 16, 16) and t.isfinite().all()


def test_block_weight_gram_and_shared_transform_match_the_per_layer_path():
    torch.manual_seed(0)
    weight = torch.randn(30, 64)
    gram = compute_block_weight_gram(weight, 32)
    assert gram.dtype == torch.float32 and torch.equal(gram, get_diag_block(get_gram(weight, dtype=torch.float32), 32))
    assert torch.allclose(compute_block_weight_gram(weight[:10], 32) + compute_block_weight_gram(weight[10:], 32), gram, atol=1e-4, rtol=1e-5)  # accumulate expert by expert
    hessian = get_gram(torch.randn(50, 64), dtype=torch.float32) / 50
    # the per-layer WUSH transform, from W.t() W / d_out and the Hessian
    # (RTN: with GPTQ, the error feedback of block 0 rewrites the weight block 1's transform is computed from)
    reference = quantize_layer(weight, hessian, 'MXFP4', method_name='RTN', transform_type='WUSH')['transform']
    shared = compute_shared_wush_transform(gram / 30, hessian, 32, transform_type='WUSH')
    assert torch.allclose(shared, reference, atol=1e-4, rtol=1e-4)
    assert torch.allclose(compute_shared_wush_transform(gram / 30, get_diag_block(hessian, 32), 32), shared, atol=1e-4, rtol=1e-4)  # block or full Hessian
    assert compute_shared_wush_transform(gram / 30, hessian, 32, round_dtype=torch.float32).dtype == torch.float32


@pytest.mark.parametrize('method', ['GPTQ', 'RTN'])
@pytest.mark.parametrize('fmt', ['MXFP4', 'NVFP4'])
def test_precomputed_transform_is_bitwise_the_computed_one(method, fmt):
    # precompute the transform the layer would compute, feed it back: everything must be bitwise identical
    torch.manual_seed(0)
    group_size = GROUP_SIZE[fmt.lower()]
    weight, hessian = torch.randn(20, 64), get_gram(torch.randn(50, 64), dtype=torch.float32) / 50
    reference = quantize_layer(weight, hessian, fmt, method_name=method, transform_type='WUSH')
    transform = reference['transform']
    again = quantize_layer(weight, hessian, fmt, method_name=method, transform_type='WUSH', precomputed_transform=transform.clone())
    assert torch.equal(again['transform'], transform) and torch.equal(again['e2m1'].view(torch.uint8), reference['e2m1'].view(torch.uint8))
    assert torch.equal(again['scale_quant'].view(torch.uint8), reference['scale_quant'].view(torch.uint8)) and torch.equal(again['fake_quant'], reference['fake_quant'])
    # one shared 2D tile == a stack of that tile
    tile = transform[:1]
    from_tile = quantize_layer(weight, hessian, fmt, method_name=method, transform_type='WUSH', precomputed_transform=tile)['coefficient']
    from_stack = quantize_layer(weight, hessian, fmt, method_name=method, transform_type='WUSH', precomputed_transform=tile.expand(transform.size(0), -1, -1))['coefficient']
    assert torch.equal(from_tile, from_stack)
    with pytest.raises(AssertionError):
        quantize_layer(weight, hessian, fmt, method_name=method, precomputed_transform=torch.eye(group_size).expand(3, -1, -1))
    # the cold-expert path: identity Hessian + Hadamard + RTN never touches a Cholesky and stays finite / orthogonal
    cold = quantize_layer(weight, torch.eye(64), fmt, method_name='RTN', transform_type='H')
    assert all(cold[k].isfinite().all() for k in ('transform', 'fake_quant', 'coefficient'))
    assert is_orthogonal(cold['transform'])


def test_hessian_wrapper_without_triton():
    import block_transform  # noqa: F401 -- imports without scipy
    assert qm.accumulate_hessian is None  # no Triton on this machine -> the torch fallback is exercised
    w = qm.HessianWrapper()
    assert torch.equal(w.mean_hessian, torch.eye(0)) and w.num_samples == 0  # nothing accumulated yet
    x = torch.randn(3, 5, 8)
    w.update(x)
    assert w.num_samples == 15 and torch.equal(w.hessian, x.flatten(0, 1).t() @ x.flatten(0, 1)) and torch.equal(w.mean_hessian, w.hessian / 15)
    counter = qm.HessianWrapper(collect_hessian=False)
    counter.update(x)
    assert counter.num_samples == 15 and counter.hessian is None


# ---------------------------------------------------------------------------------------------- #
# 2. block discovery
# ---------------------------------------------------------------------------------------------- #
def test_discover_block_modules():
    modules = qm._discover_block_modules(make_model().model.layers[0], use_fused_layers=True)
    assert modules.layer_sequences == [
        ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'], ['self_attn.o_proj'],
        ['mlp.shared_expert.gate_proj', 'mlp.shared_expert.up_proj'], ['mlp.shared_expert.down_proj'],
    ]
    assert modules.routers == ['mlp.gate', 'mlp.shared_expert_gate']
    assert modules.experts.mlp_name == 'mlp' and modules.experts.experts_name == 'mlp.experts' and len(modules.experts) == NUM_EXPERTS
    assert modules.experts.w13[0] == ['mlp.experts.0.gate_proj', 'mlp.experts.0.up_proj'] and modules.experts.w2[3] == ['mlp.experts.3.down_proj']
    separate = qm._discover_block_modules(make_model().model.layers[0], use_fused_layers=False)
    assert separate.layer_sequences[:5] == [['self_attn.q_proj'], ['self_attn.k_proj'], ['self_attn.v_proj'], ['self_attn.o_proj'], ['mlp.shared_expert.gate_proj']]
    assert separate.experts == modules.experts

    dense = qm._discover_block_modules(make_model(moe=False).model.layers[0], use_fused_layers=True)
    assert dense.layer_sequences[-2:] == [['mlp.gate_proj', 'mlp.up_proj'], ['mlp.down_proj']] and dense.experts is None and dense.routers == []
    other = qm._discover_block_modules(make_model(container='block_sparse_moe').model.layers[0], use_fused_layers=True)
    assert other.routers == ['block_sparse_moe.gate', 'block_sparse_moe.shared_expert_gate']
    assert other.experts.w13[1] == ['block_sparse_moe.experts.1.gate_proj', 'block_sparse_moe.experts.1.up_proj'] and other.experts.mlp_name == 'block_sparse_moe'

    # other common namings: Mixtral (w1 / w3 / w2, a 'gate' router) and the MLA projections
    block = torch.nn.Module()
    block.self_attn = torch.nn.ModuleDict({n: torch.nn.Linear(64, 64) for n in ('q_a_proj', 'kv_a_proj_with_mqa', 'q_b_proj', 'kv_b_proj', 'o_proj')})
    block.mlp = torch.nn.Module()
    block.mlp.gate = torch.nn.Linear(64, 2)
    block.mlp.experts = torch.nn.ModuleList([torch.nn.ModuleDict({'w1': torch.nn.Linear(64, 32), 'w3': torch.nn.Linear(64, 32), 'w2': torch.nn.Linear(32, 64)}) for _ in range(2)])
    modules = qm._discover_block_modules(block, use_fused_layers=True)
    assert modules.layer_sequences == [['self_attn.q_a_proj', 'self_attn.kv_a_proj_with_mqa'], ['self_attn.q_b_proj', 'self_attn.kv_b_proj'], ['self_attn.o_proj']]
    assert modules.routers == ['mlp.gate']
    assert modules.experts.w13 == [['mlp.experts.0.w1', 'mlp.experts.0.w3'], ['mlp.experts.1.w1', 'mlp.experts.1.w3']] and modules.experts.w2 == [['mlp.experts.0.w2'], ['mlp.experts.1.w2']]


@pytest.mark.parametrize('path', ['model.model.layers', 'model.layers', 'layers', 'model.transformer.h', 'model.gpt_neox.layers'])
def test_find_transformer_blocks_known_layouts(path):
    model = torch.nn.Module()
    parent = model
    *parents, attr = path.split('.')
    for name in parents:
        child = torch.nn.Module()
        parent.add_module(name, child)
        parent = child
    blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
    parent.add_module(attr, blocks)
    found, found_parent, found_name = qm._find_transformer_blocks(model)
    assert found is blocks and found_parent is parent and found_name == attr


def test_find_transformer_blocks_fallback():
    model = make_model()
    stack, model.model.layers = model.model.layers, None  # an unknown layout: the largest ModuleList of attention + mlp blocks
    holder = torch.nn.Module()
    holder.decoder = torch.nn.Module()
    holder.decoder.stack = stack
    model.model.add_module('weird', holder)
    found, parent, name = qm._find_transformer_blocks(model)
    assert found is stack and parent is holder.decoder and name == 'stack'
    assert qm._find_transformer_blocks(make_model())[0] is not stack  # the default layout still wins when it exists
    with pytest.raises(ValueError):
        qm._find_transformer_blocks(torch.nn.Module())


# ---------------------------------------------------------------------------------------------- #
# 3. the whole pipeline
# ---------------------------------------------------------------------------------------------- #
def check_moe_model(model: CausalLM, reference: CausalLM, fused: bool, fmt: str, shared_t1: bool, quantile: float | None) -> None:
    x = calibration_data(2)[0]
    out = model(x)
    assert out.isfinite().all() and cosine(out, reference(x)) > 0.9

    for block_idx, block in enumerate(model.model.layers):
        mlp = block_mlp(block)
        assert isinstance(mlp.gate, torch.nn.Linear) and isinstance(mlp.shared_expert_gate, torch.nn.Linear)  # the routers are never quantized
        assert isinstance(mlp.shared_expert.gate_proj, QuantLinear) and isinstance(block.self_attn.q_proj, QuantLinear)
        # q / k / v share one transform, so do the shared expert's gate / up (one tensor each group) when fused
        for group in ([block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj], [mlp.shared_expert.gate_proj, mlp.shared_expert.up_proj]):
            share = [layer.transform is group[0].transform for layer in group]
            assert all(share) if fused else sum(share) == 1
        # the attention bias survived on every block; the bias-free layers stayed bias-free
        ref_block = reference.model.layers[block_idx]
        for name in ('q_proj', 'k_proj', 'v_proj'):
            assert torch.equal(getattr(block.self_attn, name).bias, getattr(ref_block.self_attn, name).bias)
        assert block.self_attn.o_proj.bias is None and mlp.shared_expert.down_proj.bias is None

        gates = [expert.gate_proj for expert in mlp.experts]
        ups = [expert.up_proj for expert in mlp.experts]
        downs = [expert.down_proj for expert in mlp.experts]
        assert all(layer.group_size == GROUP_SIZE[fmt] for layer in gates + ups + downs)
        for gate, up in zip(gates, ups):  # every expert's gate / up share the layer's T1 and one activation gs
            same_transform = torch.equal(gate.transform, gates[0].transform) and torch.equal(up.transform, gates[0].transform)
            assert same_transform if shared_t1 else True
            assert torch.equal(gate.activation_global_scale, up.activation_global_scale)  # gate / up of one expert always agree
            if shared_t1:  # a layer-shared T1 gives every expert the same activation gs ...
                assert torch.equal(gate.activation_global_scale, gates[0].activation_global_scale)
            else:  # ... while per-expert T1[e] are calibrated independently
                for layer in (gate, up):
                    scale = layer.activation_global_scale
                    assert torch.isfinite(scale).all() and (scale > 0).all()
        if shared_t1 and fused and fmt == 'nvfp4':  # the layer-shared a1_gs
            calibrated = not torch.equal(gates[0].activation_global_scale, gates[0].weight_global_scale)
            assert calibrated == (quantile is not None)
        for a in ACTIVE_EXPERTS:  # the active experts have their own T2 ...
            for b in ACTIVE_EXPERTS:
                if a < b:
                    assert not torch.equal(downs[a].transform, downs[b].transform)
        cold = downs[COLD_EXPERT]  # ... and the cold one is finite and orthogonal, with the inherited gs
        assert cold.transform.isfinite().all() and cold.e2m1.isfinite().all() and is_orthogonal(cold.transform)
        assert torch.equal(cold.activation_global_scale, cold.weight_global_scale)


@pytest.mark.parametrize('fmt, quantile, fused, shared_t1', [
    ('mxfp4', None, True, True),
    ('nvfp4', 0.999, True, True),
    ('mxfp4', None, False, True),
    ('nvfp4', None, True, True),
    ('mxfp4', None, True, False),
    ('nvfp4', 0.999, False, False),
])
def test_quantize_moe_model(fmt, quantile, fused, shared_t1):
    reference, model = make_model(), make_model()
    state = run_quantization(model, quantize_format_name=fmt, activation_quantile=quantile, use_fused_layers=fused, shared_moe_t1=shared_t1)
    keys = sorted(state)
    assert all(k.startswith('model.layers.') for k in keys)
    assert 'model.layers.0.mlp.experts.3.down_proj' in keys and 'model.layers.1.self_attn.q_proj' in keys and 'model.layers.1.mlp.shared_expert.up_proj' in keys
    assert not any(k.endswith('mlp.gate') or k.endswith('shared_expert_gate') for k in keys)
    assert len(keys) == NUM_LAYERS * (4 + 3 + NUM_EXPERTS * 3)  # the same layers either way; only the grouping differs
    check_moe_model(model, reference, fused, fmt, shared_t1, quantile)


def test_unshared_moe_t1_gives_independent_expert_transforms():
    model = make_model()
    run_quantization(model, shared_moe_t1=False)
    gates = [expert.gate_proj for expert in model.model.layers[0].mlp.experts]
    assert any(not torch.equal(gate.transform, gates[0].transform) for gate in gates[1:])  # each expert computes its own T1
    assert gates[0].transform.isfinite().all()


def test_quantize_dense_model_shares_transform_when_fused():
    reference, model = make_model(moe=False), make_model(moe=False)
    state = run_quantization(model)
    x = calibration_data(2)[0]
    assert len(state) == NUM_LAYERS * 7 and 'model.layers.1.mlp.up_proj' in state  # q / k / v / o + gate / up / down per block, one entry each
    assert cosine(model(x), reference(x)) > 0.9
    for block in model.model.layers:
        assert block.self_attn.q_proj.transform is block.self_attn.k_proj.transform is block.self_attn.v_proj.transform
        assert block.mlp.gate_proj.transform is block.mlp.up_proj.transform and torch.equal(block.mlp.gate_proj.transform, block.mlp.up_proj.transform)
        assert block.mlp.gate_proj.bias is None and block.self_attn.q_proj.bias is not None
    separate = make_model(moe=False)
    run_quantization(separate, use_fused_layers=False)
    block = separate.model.layers[0]
    assert block.mlp.gate_proj.transform.data_ptr() != block.mlp.up_proj.transform.data_ptr()
    assert not torch.equal(block.self_attn.q_proj.transform, block.self_attn.k_proj.transform)


def test_quantized_linear_applies_the_bias():
    reference, model = make_model(), make_model()
    run_quantization(model)
    x = torch.randn(3, 7, HIDDEN)
    for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
        layer = getattr(model.model.layers[0].self_attn, name)
        # QuantLinear quantizes the activation too; compare against the same quantized activation, dequantized
        e2m1, scale = layer._quantize_torch(x)
        a = dequant_xxfp4(e2m1, scale, layer.activation_global_scale, dtype=torch.float32)
        expected = torch.nn.functional.linear(a, dequant_weight(layer), layer.bias)  # dequant(W) applied to the quantized x (F.linear already does x @ W.t()), + bias
        assert torch.allclose(layer(x), expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(model.model.layers[0].self_attn.q_proj.bias, reference.model.layers[0].self_attn.q_proj.bias)
    moved = model.model.layers[0].self_attn.q_proj.to(dtype=torch.float64)
    assert moved.bias.dtype == torch.float64 and moved(x.double()).isfinite().all()


# ---------------------------------------------------------------------------------------------- #
# 4. bias + reload
# ---------------------------------------------------------------------------------------------- #
def test_quant_linear_bias_constructors_and_state_dict_round_trip():
    torch.manual_seed(0)
    weight = torch.randn(8, 64)
    res = quantize_layer(weight, torch.eye(64), 'MXFP4', method_name='RTN')
    x = torch.randn(5, 64)
    tensors = dict(transform=res['transform'], e2m1=res['e2m1'], scale_quant=res['scale_quant'])
    bare = QuantLinear(**tensors)
    assert bare.bias is None and 'bias' not in bare.state_dict()
    from_zero = QuantLinear(64, 8, bias=True, **tensors)
    assert from_zero.bias.shape == (8,) and torch.equal(from_zero(x), bare(x))  # a zero bias changes nothing
    bias = torch.randn(8)
    with_bias = QuantLinear(64, 8, bias=bias, **tensors)
    assert 'bias' in with_bias.state_dict() and torch.allclose(with_bias(x), bare(x) + bias, atol=1e-6, rtol=0)
    # an empty skeleton takes the checkpoint's bias; so does one built with a bias placeholder
    for skeleton in (QuantLinear(), QuantLinear(bias=torch.empty(0))):
        skeleton.load_state_dict(with_bias.state_dict(), strict=True)
        assert torch.equal(skeleton.bias, bias) and torch.equal(skeleton(x), with_bias(x))
    without_bias = QuantLinear(**tensors)
    without_bias.load_state_dict({k: v for k, v in with_bias.state_dict().items() if k != 'bias'}, strict=True)
    assert without_bias.bias is None  # no bias in the checkpoint -> none
    casted, moved = with_bias.to(dtype=torch.bfloat16), with_bias.to(device='cpu')
    assert casted.bias.dtype == torch.bfloat16 and casted.e2m1.dtype == torch.uint8 and moved.bias.device.type == 'cpu'


def test_replace_with_quant_linear_and_reload(tmp_path):
    model = make_model()
    run_quantization(model)
    x = calibration_data(2)[0]
    expected = model(x)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    path = str(tmp_path / 'model.safetensors')
    save_file(state, path)
    # the quantizer's own header scan drives the swap
    scale_dtypes, bias_keys = quant_hf.scan_checkpoint_header([path])
    assert 'model.layers.0.self_attn.q_proj.bias' in bias_keys and 'model.layers.0.self_attn.o_proj.bias' not in bias_keys
    assert scale_dtypes['model.layers.0.mlp.experts.0.gate_proj'] == torch.float8_e8m0fnu and 'model.layers.0.mlp.gate' not in scale_dtypes
    assert 'model.layers.1.mlp.experts.3.down_proj' in scale_dtypes and scale_dtypes['model.layers.0.self_attn.q_proj'] == torch.float8_e8m0fnu
    for mode in ('direct', 'to_empty'):  # a meta skeleton loaded directly (the native from_pretrained path) and after to_empty
        torch.manual_seed(0)
        with torch.device('meta'):  # like from_pretrained under low_cpu_mem_usage: no real allocation
            skeleton = make_model()
        quant_hf.replace_with_quant_linear(skeleton, quant_scale_dtypes=scale_dtypes, bias_keys=bias_keys)
        assert skeleton.model.layers[0].self_attn.q_proj.e2m1.device.type == 'meta' and all(p.is_meta for p in skeleton.parameters())
        if mode == 'direct':
            skeleton.load_state_dict(state, strict=True)
            assert skeleton.model.layers[0].self_attn.q_proj.e2m1.device.type == 'cpu'
        else:
            skeleton.to_empty(device='cpu').load_state_dict(state, strict=True)
        assert isinstance(skeleton.model.layers[0].mlp.gate, torch.nn.Linear)
        assert torch.equal(skeleton(x), expected)


def test_activation_offload_propagation_keeps_devices():
    model = make_model()
    run_quantization(model, cpu_offload_activations=False)
    assert model(calibration_data(1)[0]).isfinite().all()


def test_min_expert_samples_budget_and_logging():
    model = make_model()
    # every expert below the threshold: all w13 fall back to H_moe, all w2 to the cold path
    run_quantization(model, min_expert_samples=10 ** 6)
    for expert in model.model.layers[0].mlp.experts:
        assert is_orthogonal(expert.down_proj.transform)
    model = make_model()
    run_quantization(model, max_expert_hessian_bytes=0)  # over the budget: the per-expert w13 Hessians are skipped
    check_moe_model(model, make_model(), fused=True, fmt='mxfp4', shared_t1=True, quantile=None)
