"""WUSH offline calibration + HF export for MoE models (Qwen3-30B-A3B, Qwen3-Next, GLM-4.5-Air, DeepSeek-V2-Lite / V3, ...).

The model is quantized in place by this repo's `quantize_model` (generic block discovery: attention, shared experts, routed
experts; routers stay BF16), then saved as an HF checkpoint whose `config.json` carries ONLY
`"quantization_config": {"quant_method": "wush"}`. Optionally, the in-memory `QuantLinear` model is evaluated on GPU
(greedy outputs, first-token top-20 logprobs, WikiText-2 PPL) and the result is stored as `wush_native_ref.pt` -- the
reference that `verify_vllm_wush_moe_e2e.py` compares vLLM against.

Everything heavy (torch / transformers / datasets / the repo's src) is imported inside the functions, so `--help`
works on a machine without a GPU.

Examples:
    python scripts/export_wush_moe.py --model Qwen/Qwen3-30B-A3B --output_dir ckpt/qwen3-30b-a3b-wush-mxfp4 --format mxfp4
    python scripts/export_wush_moe.py --model Qwen/Qwen3-30B-A3B --output_dir ckpt/qwen3-30b-a3b-wush-nvfp4 --format nvfp4 --activation_quantile 1.0
    python scripts/export_wush_moe.py --model Qwen/Qwen3-30B-A3B --output_dir ckpt/qwen3-30b-a3b-wush-mxfp4-unfused --format mxfp4 --use_fused_layers False

"""

import argparse
import json
import os
import sys
import time

REPO_ROOT: str = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR: str = os.path.join(REPO_ROOT, "src")

PROMPTS = [
    "The capital of France is",
    "Explain in one sentence what paged attention is in LLM serving:",
    "Write a Python function that computes the Fibonacci sequence iteratively:\n```python\n",
]


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _import_src():
    """Import the repo's src/ (the same `quantize_model` that `src/main.py` uses)."""
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    from common_utils import clear_device_cache, fix_seed  # noqa: E402
    from quant_hf import WushQuantConfig  # noqa: E402
    from quantize_model import quantize_model  # noqa: E402

    assert WushQuantConfig is not None, (
        "transformers is too old to register the 'wush' quantization config"
    )
    return clear_device_cache, fix_seed, quantize_model, WushQuantConfig


def get_calibration_data(
    tokenizer, dataset: str, seq_len: int, num_samples: int, seed: int = 0
):
    if dataset == "wikitext2":
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(t for t in ds["text"] if t.strip())
        ids = tokenizer(text, return_tensors="pt").input_ids
        total = ids.shape[1] // seq_len
        import torch

        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(total, generator=gen)[:num_samples].tolist()
        return [ids[:, i * seq_len : (i + 1) * seq_len].contiguous() for i in perm]
    from data_utils import get_data

    return get_data(
        dataset_name=dataset,
        tokenizer=tokenizer,
        max_sequence_length=seq_len,
        num_calibration_samples=num_samples,
        seed=seed,
    )


def summarize_quantized_model(model) -> dict:
    """Count QuantLinear modules by role, and make sure no router was quantized."""
    import torch
    from quant_module import QuantLinear

    counts = {
        "routed_expert": 0,
        "shared_expert": 0,
        "attention": 0,
        "other": 0,
        "router": 0,
        "bf16_expert_linear": 0,
    }
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        is_router = leaf in ("gate", "shared_expert_gate")
        in_experts = ".experts." in name
        if isinstance(module, QuantLinear):
            if is_router:
                counts["router"] += 1
            elif in_experts:
                counts["routed_expert"] += 1
            elif "shared_expert" in name:
                counts["shared_expert"] += 1
            elif "attn" in name:
                counts["attention"] += 1
            else:
                counts["other"] += 1
        elif in_experts and isinstance(module, torch.nn.Linear):
            counts["bf16_expert_linear"] += 1
    assert counts["router"] == 0, "a router was quantized"
    return counts


def eval_native_model(
    model, tokenizer, ckpt_dir: str, max_new_tokens: int = 32, eval_seq_len: int = 2048
):
    """Greedy outputs + first-token top-20 logprobs + WikiText-2 PPL of the native QuantLinear model -> wush_native_ref.pt."""
    import torch
    from data_utils import get_wikitext2
    from evaluate_perplexity import compute_perplexity

    print(f"\n[native HF eval] WUSH QuantLinear model -> {ckpt_dir}", flush=True)
    device = torch.device("cuda")
    model.to(device=device)
    model.eval()

    prompt_refs = []
    for p in PROMPTS:
        inputs = tokenizer(p, return_tensors="pt").to(device)
        model.config.use_cache = True
        last_logits = model(**inputs).logits[0, -1].float().cpu()
        topv, topi = torch.topk(last_logits, 20)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen_ids[0, inputs["input_ids"].shape[1] :].cpu().tolist()
        gen_text = tokenizer.decode(new_ids, skip_special_tokens=True)
        prompt_refs.append(
            {
                "prompt": p,
                "input_ids": inputs["input_ids"][0].cpu().tolist(),
                "last_logits": last_logits,
                "top20_ids": topi.tolist(),
                "top20_vals": topv.tolist(),
                "gen_ids": new_ids,
                "gen_text": gen_text,
            }
        )
        print(
            f"  Prompt: {p!r} -> top1={topi[0].item()} ({tokenizer.decode([topi[0].item()])!r}) | gen={gen_text[:70]!r}",
            flush=True,
        )

    t0 = time.time()
    model.config.use_cache = False
    eval_data = get_wikitext2(tokenizer, eval_seq_len)
    ppl = float(compute_perplexity(model=model, data=eval_data, batch_size=1))
    print(
        f"  WikiText-2 PPL (native QuantLinear, {eval_seq_len} seqlen, {len(eval_data)} seqs): {ppl:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    ref_path = os.path.join(ckpt_dir, "wush_native_ref.pt")
    torch.save(
        {
            "prompts": prompt_refs,
            "wikitext2_ppl": ppl,
            "eval_seq_len": eval_seq_len,
            "max_new_tokens": max_new_tokens,
        },
        ref_path,
    )
    print(f"  Saved native reference to {ref_path}", flush=True)
    return ref_path


def verify_config(output_dir: str) -> dict:
    """config.json's quantization_config must be exactly {"quant_method": "wush"} -- the checkpoint is otherwise self-describing."""
    with open(os.path.join(output_dir, "config.json")) as f:
        cfg = json.load(f)
    qc = cfg.get("quantization_config")
    assert qc == {"quant_method": "wush"}, (
        f"config.json quantization_config must be exactly {{'quant_method': 'wush'}}, got {qc!r}"
    )
    print(f"  config.json quantization_config = {qc}  [OK]", flush=True)
    return cfg


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        required=True,
        help="HF id or local path of the (MoE) model to quantize.",
    )
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--format", required=True, choices=["mxfp4", "nvfp4"])
    ap.add_argument(
        "--use_fused_layers",
        type=str2bool,
        default=True,
        help="quantize q/k/v and gate/up jointly (one shared transform), the vLLM layout.",
    )
    ap.add_argument(
        "--shared_moe_t1",
        type=str2bool,
        default=True,
        help="all the experts of a layer share one w13 transform (and, for nvfp4, one activation gs).",
    )
    ap.add_argument(
        "--activation_quantile",
        type=float,
        default=None,
        help="nvfp4 only: calibrate the activation global scale to this quantile (1.0 = amax).",
    )
    ap.add_argument(
        "--min_expert_samples",
        type=int,
        default=64,
        help="cold-expert threshold: fewer calibration hits -> shared / identity Hessian.",
    )
    ap.add_argument("--gptq", type=str2bool, default=True, help="False -> RTN.")
    ap.add_argument(
        "--num_sequences",
        type=int,
        default=128,
        help="number of calibration sequences.",
    )
    ap.add_argument(
        "--sequence_length", type=int, default=2048, help="calibration sequence length."
    )
    ap.add_argument(
        "--dataset",
        default="wikitext2",
        help="calibration data: wikitext2 (train split) or any dataset supported by src/data_utils.py.",
    )
    ap.add_argument(
        "--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"]
    )
    ap.add_argument("--cpu_offload_modules", type=str2bool, default=True)
    ap.add_argument("--cpu_offload_activations", type=str2bool, default=True)
    ap.add_argument(
        "--skip_ref_eval",
        action="store_true",
        help="do not evaluate the native QuantLinear model / write wush_native_ref.pt.",
    )
    ap.add_argument(
        "--max_shard_size", default="5GB", help="passed to save_pretrained."
    )
    ap.add_argument("--transform_type", default="wush", choices=["wush", "h", "i"])
    ap.add_argument("--dampen_ratio", type=float, default=1e-2)
    ap.add_argument(
        "--eval_seq_len",
        type=int,
        default=2048,
        help="WikiText-2 sequence length of the native reference PPL (vLLM uses the same).",
    )
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.activation_quantile is not None and args.format != "nvfp4":
        print("[warn] --activation_quantile has no effect on mxfp4")
    if args.output_dir and os.path.isfile(
        os.path.join(args.output_dir, "wush_native_ref.pt")
    ):
        print(f"[warn] overwriting the existing reference in {args.output_dir}")

    clear_device_cache, fix_seed, quantize_model, WushQuantConfig = _import_src()
    import torch
    import transformers

    fix_seed(args.seed)
    device = torch.device("cuda")
    print(
        f"=== WUSH {args.format} export: model={args.model} use_fused_layers={args.use_fused_layers} shared_moe_t1={args.shared_moe_t1} "
        f"gptq={args.gptq} min_expert_samples={args.min_expert_samples} activation_quantile={args.activation_quantile} "
        f"calib={args.dataset} {args.num_sequences}x{args.sequence_length} dtype={args.dtype} -> {args.output_dir} ===",
        flush=True,
    )
    t0 = time.time()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype="auto" if args.dtype == "auto" else getattr(torch, args.dtype),
        device_map=None if args.cpu_offload_modules else device,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.requires_grad_(False)

    calibration_data = get_calibration_data(
        tokenizer,
        args.dataset,
        args.sequence_length,
        args.num_sequences,
        seed=args.seed,
    )
    quantize_model(
        model=model,
        calibration_data=calibration_data,
        quantize_format_name=args.format,
        transform_type=args.transform_type,
        dampen_ratio=args.dampen_ratio,
        activation_quantile=args.activation_quantile,
        force_rtn=not args.gptq,
        device=device,
        cpu_offload_modules=args.cpu_offload_modules,
        cpu_offload_activations=args.cpu_offload_activations,
        use_fused_layers=args.use_fused_layers,
        min_expert_samples=args.min_expert_samples,
        shared_moe_t1=args.shared_moe_t1,
    )

    counts = summarize_quantized_model(model)
    print(f"  QuantLinear modules: {counts}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    model.config.quantization_config = WushQuantConfig()
    model.save_pretrained(args.output_dir, max_shard_size=args.max_shard_size)
    tokenizer.save_pretrained(args.output_dir)
    print(f"  Saved in {time.time() - t0:.1f}s", flush=True)
    verify_config(args.output_dir)

    if not args.skip_ref_eval:
        del calibration_data
        clear_device_cache(garbage_collection=True)
        eval_native_model(
            model,
            tokenizer,
            args.output_dir,
            max_new_tokens=args.max_new_tokens,
            eval_seq_len=args.eval_seq_len,
        )
    print(
        f"\nEXPORT_OK total={time.time() - t0:.1f}s skip_ref_eval={args.skip_ref_eval}",
        flush=True,
    )


if __name__ == "__main__":
    main()
