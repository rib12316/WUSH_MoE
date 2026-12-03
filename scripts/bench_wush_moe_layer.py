"""Per-stage latency of one WUSH MoE layer: BF16 vs WUSH-NVFP4 vs WUSH-MXFP4.

A routed MoE layer is built from random weights at the requested shape (no checkpoint) and
driven through the kernels vLLM's `WushFp4Experts` uses. Every stage is bracketed by CUDA events:

    Routing/Permute | WUSH T1+Quant | GEMM1 | Fused SiLU*Mul+T2+Quant | GEMM2 | Unpermute/Reduce

Variants (--variants, any subset):
    bf16                dense bf16 experts, one GEMM per active expert (reference)
    wush_nvfp4          cutlass_fp4_moe_mm              (`cutlass_nvfp4`)
    wush_mxfp4_triton   wush_mxfp4_grouped_gemm_triton  (`triton_mxfp4`, scheme 1)
    wush_mxfp4_b12x     wush_mxfp4_grouped_gemm_b12x_loop (`b12x_mxfp4`, scheme 1; syncs)
    wush_mxfp4_cutlass  cutlass_mxfp4_moe_mm            (`cutlass_mxfp4`, scheme 2 reference)

The report gives the stage breakdown per token count, the MXFP4 / NVFP4 latency ratio, and a
quantified recommendation on whether to start scheme 2 (the SM120 CUTLASS MXFP4 C++ kernel):
the headroom is t(MXFP4) / (non-GEMM stages of MXFP4 + GEMM stages of NVFP4), i.e. the
speed-up scheme 2 would give if its GEMMs were as fast as the NVFP4 CUTLASS GEMMs. When
wush_mxfp4_cutlass runs, the measured scheme-1 / scheme-2 ratio decides instead.

--tp shards every expert's intermediate size (I / tp), --ep keeps the first E / ep experts of
this rank. torch and vllm are imported inside main(), so `--help` runs without a GPU.

Examples:
    python scripts/bench_wush_moe_layer.py --preset qwen3_30b_a3b
    python scripts/bench_wush_moe_layer.py --preset deepseek_v3 --tp 2 --ep 2 --tokens 1,64
    python scripts/bench_wush_moe_layer.py --num_experts 32 --topk 4 --hidden_size 1024

"""

import argparse
import statistics
import sys
import time

PRESETS = {
    "qwen3_30b_a3b": {
        "num_experts": 128,
        "topk": 8,
        "hidden_size": 2048,
        "intermediate_size": 768,
    },
    "deepseek_v3": {
        "num_experts": 256,
        "topk": 8,
        "hidden_size": 7168,
        "intermediate_size": 2048,
    },
}
# variant -> (weight format, grouped GEMM backend of vLLM's select_wush_moe_backend)
VARIANTS = {
    "bf16": (None, None),
    "wush_nvfp4": ("nvfp4", "cutlass_nvfp4"),
    "wush_mxfp4_triton": ("mxfp4", "triton_mxfp4"),
    "wush_mxfp4_b12x": ("mxfp4", "b12x_mxfp4"),
    "wush_mxfp4_cutlass": ("mxfp4", "cutlass_mxfp4"),
}
SCHEME1 = ("wush_mxfp4_triton", "wush_mxfp4_b12x")
SCHEME2 = "wush_mxfp4_cutlass"
NVFP4 = "wush_nvfp4"
STAGES = (
    "Routing/Permute",
    "WUSH T1+Quant",
    "GEMM1",
    "Fused SiLU*Mul+T2+Quant",
    "GEMM2",
    "Unpermute/Reduce",
)
GEMMS = (2, 4)  # the stages scheme 2 replaces
SCALE = {  # format -> (group, scale dtype, scale_scale, global_scale)
    "mxfp4": (32, "float8_e8m0fnu", 4.0, 1.0 / 3.0),
    "nvfp4": (16, "float8_e4m3fn", 6.0, 0.1),
}
START, SKIP = 1.10, 1.03  # headroom / measured speed-up that decides the recommendation


def parse_tokens(text):
    try:
        tokens = [int(t) for t in text.split(",") if t.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad --tokens {text!r}: {e}") from None
    if not tokens or any(t <= 0 for t in tokens):
        raise argparse.ArgumentTypeError("--tokens must be positive integers")
    return list(dict.fromkeys(tokens))


def parse_variants(text):
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown variant {unknown}; choose from {list(VARIANTS)}"
        )
    return list(dict.fromkeys(names))


def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = ap.add_argument
    add(
        "--preset",
        choices=sorted(PRESETS),
        help="expert shape; the flags below override it",
    )
    add("--num_experts", type=int, help="routed experts of the layer (E)")
    add("--topk", type=int, help="experts per token (k)")
    add("--hidden_size", type=int, help="model dimension (H)")
    add(
        "--intermediate_size",
        type=int,
        help="per-expert intermediate size (I), before TP",
    )
    add(
        "--tp",
        type=int,
        default=1,
        help="tensor parallel size: every expert keeps I / tp",
    )
    add(
        "--ep", type=int, default=1, help="expert parallel size: this rank keeps E / ep"
    )
    add(
        "--tokens",
        type=parse_tokens,
        default=[1, 16, 64, 256, 1024],
        help="token counts",
    )
    add(
        "--warmup",
        type=int,
        default=10,
        help="untimed calls per variant and token count",
    )
    add("--iters", type=int, default=50, help="timed calls per variant and token count")
    add(
        "--dtype",
        choices=["bfloat16", "float16"],
        default="bfloat16",
        help="activation dtype",
    )
    add(
        "--variants",
        type=parse_variants,
        default=list(VARIANTS),
        help="subset to measure",
    )
    return ap


def resolve_shape(args, ap):
    shape = dict(PRESETS[args.preset]) if args.preset else {}
    for key in PRESETS["qwen3_30b_a3b"]:
        if getattr(args, key) is not None:
            shape[key] = getattr(args, key)
    missing = [
        k
        for k in ("num_experts", "topk", "hidden_size", "intermediate_size")
        if k not in shape
    ]
    if missing:
        ap.error(f"missing layer shape {missing}: pass a --preset or every dimension")
    for key, value in shape.items():
        setattr(args, key, value)
    if args.tp < 1 or args.ep < 1 or args.topk < 1 or args.warmup < 0 or args.iters < 1:
        ap.error("--tp, --ep, --topk, --iters must be >= 1 and --warmup >= 0")
    if args.ep > args.num_experts or args.intermediate_size % args.tp:
        ap.error("--ep cannot exceed E and I must be divisible by --tp")
    args.num_local = -(-args.num_experts // args.ep)
    args.inter = args.intermediate_size // args.tp
    if args.hidden_size % 128 or args.inter % 128:
        ap.error("H and I / --tp must be multiples of 128 (the CUTLASS FP4 alignment)")


def import_runtime():
    """Torch + vllm, so that `--help` works on a machine without them."""
    try:
        import torch

        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization import wush_moe_experts as experts
        from vllm.model_executor.layers.quantization.utils import (
            wush_moe_triton_ops as moe,
        )
        from vllm.model_executor.layers.quantization.utils import (
            wush_triton_ops as wush,
        )
    except Exception as e:  # noqa: BLE001 -- any broken dependency is reported, not traced
        sys.exit(
            f"cannot import torch / vllm ({type(e).__name__}: {e}); this benchmark needs the "
            "vLLM build with the WUSH kernels"
        )
    return {
        "torch": torch,
        "ops": ops,
        "experts": experts,
        "moe": moe,
        "wush": wush,
        "dtype": {fmt: getattr(torch, spec[1]) for fmt, spec in SCALE.items()},
    }


def orthogonal(torch, *shape, seed):
    """(*shape, G, G) orthogonal blocks (QR of a Gaussian): the conditioning of a WUSH transform."""
    q, r = torch.linalg.qr(
        torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
    )
    return (q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)).to(
        "cuda", torch.bfloat16
    )


class Experts:
    """w13 / w2 of the local experts: dense bf16 (fmt None) or WUSH FP4 in vLLM's layout."""

    def __init__(self, rt, fmt, num_experts, hidden, inter):
        torch, wush = rt["torch"], rt["wush"]
        self.fmt, self.e, self.h, self.i = fmt, num_experts, hidden, inter
        self.router = torch.randn(
            num_experts, hidden, dtype=torch.bfloat16, device="cuda"
        )
        self.router /= hidden**0.5
        if fmt is None:
            std = hidden**-0.5
            self.w13 = (
                torch.randn(
                    num_experts, 2 * inter, hidden, dtype=torch.bfloat16, device="cuda"
                )
                * std
            )
            self.w2 = (
                torch.randn(
                    num_experts, hidden, inter, dtype=torch.bfloat16, device="cuda"
                )
                * std
            )
            return
        self.g, sd, ss, gs = SCALE[fmt]
        mx = fmt == "mxfp4"
        self.t1 = orthogonal(
            torch,
            *((hidden // self.g, self.g, self.g) if mx else (self.g, self.g)),
            seed=0,
        )
        self.t2 = orthogonal(
            torch,
            num_experts,
            *((inter // self.g, self.g, self.g) if mx else (1, self.g, self.g)),
            seed=1,
        )
        self.w13 = torch.empty(
            num_experts, 2 * inter, hidden // 2, dtype=torch.uint8, device="cuda"
        )
        self.w2 = torch.empty(
            num_experts, hidden, inter // 2, dtype=torch.uint8, device="cuda"
        )
        s13 = torch.empty(
            num_experts,
            2 * inter,
            hidden // self.g,
            dtype=rt["dtype"][fmt],
            device="cuda",
        )
        s2 = torch.empty(
            num_experts, hidden, inter // self.g, dtype=rt["dtype"][fmt], device="cuda"
        )
        for x in range(num_experts):
            w13 = (
                torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device="cuda")
                * hidden**-0.5
            )
            w2 = (
                torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda")
                * hidden**-0.5
            )
            self.w13[x], s13[x] = wush.wush_quantize_fp4_torch(
                wush.wush_block_transform_torch(w13, self.t1),
                self.g,
                rt["dtype"][fmt],
                ss,
                gs,
            )
            self.w2[x], s2[x] = wush.wush_quantize_fp4_torch(
                wush.wush_block_transform_torch(w2, self.t2[x]),
                self.g,
                rt["dtype"][fmt],
                ss,
                gs,
            )
        self.s13 = torch.stack([wush.swizzle_fp4_scales_torch(s) for s in s13])
        self.s2 = torch.stack([wush.swizzle_fp4_scales_torch(s) for s in s2])
        self.mx = mx
        self.alpha13 = torch.full((num_experts,), gs * gs, device="cuda")
        self.alpha2 = torch.full((num_experts,), gs * gs, device="cuda")
        self.a1_ss, self.a1_gs = (torch.full((1,), v, device="cuda") for v in (ss, gs))
        self.a2_ss, self.a2_gs = (
            torch.full((num_experts,), v, device="cuda") for v in (ss, gs)
        )


class Layer:
    """One variant of the layer. Every stage reads and writes self.b."""

    def __init__(self, rt, weights, variant, topk, num_experts):
        self.rt, self.w, self.topk, self.num_experts = rt, weights, topk, num_experts
        self.fmt, self.backend = VARIANTS[variant]
        self.mx = self.fmt == "mxfp4"
        self.host = (
            None  # expert offsets, read back once (keeps the timed loop sync-free)
        )
        self.b = {}

    def route(self):
        torch, b = self.rt["torch"], self.b
        x = b["x"]
        probs = (x @ self.w.router.t()).float().softmax(-1)
        topv, ids = torch.topk(probs, self.topk, -1)
        ids = ids.int()
        weight = (topv / topv.sum(-1, keepdim=True)).reshape(-1)
        e, m = self.w.e, x.size(0)
        # EP: this rank owns the first e experts; other routes become -1 and are dropped
        ids = torch.where(ids < e, ids, -1)

        def new(*s):
            return torch.empty(*s, dtype=torch.int32, device=x.device)

        eo, bo, ps1, ps2 = new(e + 1), new(e + 1), new(e, 3), new(e, 3)
        a_map, c_map = new(ids.numel()), new(ids.numel())
        self.rt["ops"].get_cutlass_moe_mm_data(
            ids, eo, ps1, ps2, a_map, c_map, e, self.w.i, self.w.h, bo, True
        )
        ps2[:, 1] = self.w.h
        rows = m * self.topk
        b.update(
            eo=eo,
            bo=bo,
            ps1=ps1,
            ps2=ps2,
            a_map=a_map,
            c_map=c_map,
            ids=ids,
            weight=weight,
        )
        b["c1"] = torch.empty(rows, 2 * self.w.i, dtype=x.dtype, device=x.device)
        b["c3"] = torch.empty(rows, self.w.h, dtype=x.dtype, device=x.device)
        if self.host is None:
            self.host = eo.tolist()

    def t1_quant(self):
        if self.fmt is None:
            return
        b, w = self.b, self.w
        x_perm = self.rt["ops"].shuffle_rows(b["x"], b["a_map"])
        b["a1"], b["a1_s"] = self.rt["moe"].wush_grouped_transform_quantize_fp4(
            x_perm, w.t1, b["eo"], b["bo"], w.g, self.mx, w.a1_ss, w.a1_gs
        )

    def _gemm_bf16(self, out, a, w):
        for e in range(self.w.e):
            lo, hi = self.host[e], self.host[e + 1]
            if hi > lo:
                out[lo:hi] = a[lo:hi] @ w[e].t()

    def _gemm(self, out, a, a_s, w, w_s, ps, alpha):
        b, ops = self.b, self.rt["ops"]
        if self.backend == "cutlass_nvfp4":
            f8 = self.rt["dtype"]["nvfp4"]
            ops.cutlass_fp4_moe_mm(
                out,
                a,
                w,
                a_s.view(f8),
                w_s.view(f8),
                alpha,
                ps,
                b["eo"][:-1],
                b["bo"][:-1],
            )
        elif self.backend == "cutlass_mxfp4":
            u8 = self.rt["torch"].uint8
            ops.cutlass_mxfp4_moe_mm(
                out, a, w, a_s.view(u8), w_s.view(u8), ps, b["eo"][:-1], b["bo"][:-1]
            )
        else:
            fn = {
                "triton_mxfp4": self.rt["moe"].wush_mxfp4_grouped_gemm_triton,
                "b12x_mxfp4": self.rt["moe"].wush_mxfp4_grouped_gemm_b12x_loop,
            }[self.backend]
            u8 = self.rt["torch"].uint8
            fn(out, a, w, a_s.view(u8), w_s.view(u8), b["eo"], b["bo"])

    def gemm1(self):
        b, w = self.b, self.w
        if self.fmt is None:
            b["a1"] = self.rt["ops"].shuffle_rows(b["x"], b["a_map"])
            self._gemm_bf16(b["c1"], b["a1"], w.w13)
        else:
            self._gemm(b["c1"], b["a1"], b["a1_s"], w.w13, w.s13, b["ps1"], w.alpha13)

    def act_t2_quant(self):
        b, w = self.b, self.w
        if self.fmt is None:
            b["a2"] = (
                self.rt["torch"].nn.functional.silu(b["c1"][:, : w.i])
                * b["c1"][:, w.i :]
            )
            return
        b["a2"], b["a2_s"] = self.rt["moe"].wush_moe_silu_mul_transform_quantize_fp4(
            b["c1"],
            w.t2,
            b["eo"],
            b["bo"],
            w.g,
            self.mx,
            w.a2_ss,
            w.a2_gs,
            alpha1=w.alpha13 if self.mx else None,
        )

    def gemm2(self):
        b, w = self.b, self.w
        if self.fmt is None:
            self._gemm_bf16(b["c3"], b["a2"], w.w2)
        else:
            self._gemm(b["c3"], b["a2"], b["a2_s"], w.w2, w.s2, b["ps2"], w.alpha2)

    def unpermute(self):
        b = self.b
        m = b["x"].size(0)
        y = (
            self.rt["ops"]
            .shuffle_rows(b["c3"], b["c_map"])
            .view(m, self.topk, -1)
            .float()
        )
        weight = b["weight"].view(m, self.topk, 1)
        if self.mx:  # the MXFP4 GEMMs have no epilogue alpha: it is folded here
            weight = weight * self.w.alpha2[b["ids"].clamp(min=0).long()][:, :, None]
        b["out"] = (y * weight).sum(1).to(b["x"].dtype)

    def stage_fns(self):
        return [
            self.route,
            self.t1_quant,
            self.gemm1,
            self.act_t2_quant,
            self.gemm2,
            self.unpermute,
        ]


def measure(layer, warmup, iters):
    """Per-stage medians, the end-to-end median and the CPU enqueue time, in us."""
    torch = layer.rt["torch"]
    fns = layer.stage_fns()
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    ev = [
        [torch.cuda.Event(enable_timing=True) for _ in range(len(fns) + 1)]
        for _ in range(iters)
    ]
    t0 = time.perf_counter()
    for row in ev:
        for i, fn in enumerate(fns):
            row[i].record()
            fn()
        row[-1].record()
    wall = (time.perf_counter() - t0) / iters * 1e6
    torch.cuda.synchronize()
    stages = [
        statistics.median(r[i + 1].elapsed_time(r[i]) * 1e3 for r in ev)
        for i in range(len(fns))
    ]
    total = statistics.median(r[-1].elapsed_time(r[0]) * 1e3 for r in ev)
    return {"stages_us": stages, "total_us": total, "wall_us": wall}


def runnable(variants, rt):
    """Drop the variants whose kernel this machine does not have."""
    torch = rt["torch"]
    try:
        from vllm.utils.flashinfer import has_flashinfer_b12x_gemm

        has_b12x = has_flashinfer_b12x_gemm()
    except Exception:  # noqa: BLE001 -- flashinfer is optional
        has_b12x = False
    needs = {
        "wush_mxfp4_triton": rt["moe"].triton_mxfp4_dot_scaled_supported(),
        "wush_mxfp4_b12x": has_b12x,
        "wush_nvfp4": torch.cuda.get_device_capability() >= (10, 0),
        SCHEME2: torch.cuda.get_device_capability() >= (10, 0),
    }
    kept = []
    for name in variants:
        if needs.get(name, True):
            kept.append(name)
        else:
            print(f"[warn] skipping {name}: not supported on this GPU", flush=True)
    return kept


def run(args, rt):
    """{token count: {variant: timings}}. Weights are built once per format."""
    torch = rt["torch"]
    dtype = getattr(torch, args.dtype)
    results = {t: {} for t in args.tokens}
    by_fmt = {}
    for name in args.variants:
        by_fmt.setdefault(VARIANTS[name][0], []).append(name)
    for fmt, names in by_fmt.items():
        weights = Experts(rt, fmt, args.num_local, args.hidden_size, args.inter)
        for t in args.tokens:
            x = (
                torch.randn(t, args.hidden_size, dtype=torch.float32)
                .to(dtype)
                .to("cuda")
            )
            for name in names:
                layer = Layer(rt, weights, name, args.topk, args.num_experts)
                layer.b = {"x": x}
                results[t][name] = measure(layer, args.warmup, args.iters)
                print(
                    f"[{fmt or 'bf16'}] tokens={t} {name}: {results[t][name]['total_us']:.1f} us",
                    flush=True,
                )
        del weights
        torch.cuda.empty_cache()
    return results


def ratio(results, mx, nv):
    """Median over token counts of t(mx) / t(nv); None if a variant is missing."""
    r = [
        rows[mx]["total_us"] / rows[nv]["total_us"]
        for rows in results.values()
        if mx in rows and nv in rows
    ]
    return statistics.median(r) if r else None


def recommend(results):
    """(text, headroom, measured speed-up, GEMM share) for the scheme-1 -> scheme-2 decision."""
    headroom, measured, share = [], [], []
    for rows in results.values():
        best = min(
            (rows[v] for v in SCHEME1 if v in rows),
            key=lambda r: r["total_us"],
            default=None,
        )
        if best is None or NVFP4 not in rows:
            continue
        gemm = sum(best["stages_us"][i] for i in GEMMS)
        headroom.append(
            best["total_us"]
            / (
                best["total_us"]
                - gemm
                + sum(rows[NVFP4]["stages_us"][i] for i in GEMMS)
            )
        )
        share.append(gemm / best["total_us"])
        if SCHEME2 in rows:
            measured.append(best["total_us"] / rows[SCHEME2]["total_us"])
    if not headroom:
        return (
            f"no recommendation: measure {NVFP4} with {' / '.join(SCHEME1)}",
            None,
            None,
            None,
        )
    head, share = statistics.median(headroom), statistics.median(share)
    if measured:
        speed = statistics.median(measured)
        verdict = "move to scheme 2" if speed >= START else "stay on scheme 1"
        text = f"{verdict}: scheme 2 ({SCHEME2}) runs at {speed:.2f}x the speed of the best scheme-1 variant"
    elif head >= START:
        text = f"start scheme 2 (SM120 CUTLASS MXFP4 C++): up to {head:.2f}x on the whole layer if its GEMMs match NVFP4"
    elif head <= SKIP:
        text = f"do not start scheme 2: at most {head:.2f}x on the whole layer, the GEMMs are not the bottleneck"
    else:
        text = f"scheme 2 is marginal: at most {head:.2f}x on the whole layer; decide on effort, not latency"
    return (
        f"{text} (median over {len(headroom)} token counts, GEMM share {share:.0%})",
        head,
        (measured or [None])[0],
        share,
    )


def report(results, rt):
    short = ["Route", "T1+Quant", "GEMM1", "Act+T2+Q", "GEMM2", "Unperm"]
    for t, rows in sorted(results.items()):
        print(
            f"\n=== tokens={t}  (median us over the timed iterations; wall = CPU enqueue us) ==="
        )
        print(
            f"{'variant':20s} {'total':>9s} {'wall':>9s} | "
            + "  ".join(f"{s:>9s}" for s in short)
        )
        for name, row in rows.items():
            stages = "  ".join(f"{us:9.1f}" for us in row["stages_us"])
            print(f"{name:20s} {row['total_us']:9.1f} {row['wall_us']:9.1f} | {stages}")
    print(
        "\n=== MXFP4 / NVFP4 latency ratio (median over token counts; > 1 = NVFP4 is faster) ==="
    )
    for name in SCHEME1:
        r = ratio(results, name, NVFP4)
        print(f"  {name:20s} " + ("not measured" if r is None else f"{r:.3f}"))
    text, _, _, _ = recommend(results)
    print(f"\n=== Scheme 1 ({' / '.join(SCHEME1)}) vs scheme 2 ({SCHEME2}) ===")
    print(
        "  vLLM auto backend for mxfp4 here: "
        f"{rt['experts'].select_wush_moe_backend('mxfp4', 'auto', rt['torch'].device('cuda'))}"
    )
    print(f"  {text}")


def main():
    ap = build_parser()
    args = ap.parse_args()
    resolve_shape(args, ap)
    rt = import_runtime()
    torch = rt["torch"]
    args.variants = runnable(args.variants, rt)
    if not args.variants:
        ap.error("no runnable variant is left on this machine")
    print(
        f"=== WUSH MoE layer benchmark: E={args.num_experts} k={args.topk} H={args.hidden_size} "
        f"I={args.intermediate_size} TP={args.tp} EP={args.ep} (this rank: {args.num_local} experts, "
        f"I={args.inter}) {args.dtype} on {torch.cuda.get_device_name()} ===",
        flush=True,
    )
    report(run(args, rt), rt)


if __name__ == "__main__":
    main()
