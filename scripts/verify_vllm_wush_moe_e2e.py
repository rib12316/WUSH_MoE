"""End-to-end accuracy check of a WUSH MoE checkpoint in vLLM (TP / EP, CUDA Graph on) against the native `QuantLinear`
reference written by `export_wush_moe.py` (`wush_native_ref.pt`).

vLLM is constructed WITHOUT `quantization=...`, so this also verifies that vLLM auto-detects `{"quant_method": "wush"}`
from config.json. Checks, in order:
  1. CUDA Graph capture succeeds without error (enforce_eager=False by default);
  2. greedy generation matches the native prefix;
  3. first-token top-20 logprob cosine similarity > --cosine_threshold;
  4. WikiText-2 PPL against the native PPL, |delta| <= --ppl_threshold.
and prints a PASS/FAIL summary table. Exit code is 1 when any check fails.

vLLM / torch / datasets are imported inside main(), so `--help` runs anywhere.

Examples:
    python scripts/verify_vllm_wush_moe_e2e.py --model ckpt/qwen3-30b-a3b-wush-mxfp4
    torchrun --nproc_per_node 2 scripts/verify_vllm_wush_moe_e2e.py --model ckpt/qwen3-30b-a3b-wush-mxfp4 --tp 2
    torchrun --nproc_per_node 4 scripts/verify_vllm_wush_moe_e2e.py --model ckpt/qwen3-30b-a3b-wush-nvfp4 --tp 4 --ep

"""

import argparse
import logging
import math
import os
import sys
import time


class _GraphLogCapture(logging.Handler):
    """Collect vLLM log lines about CUDA graph capture (seen only when the engine logs in this process)."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:
            return
        if "cuda graph" in msg.lower() or "cudagraph" in msg.lower():
            self.lines.append(f"[{record.name}] {msg}")


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _worker_graph_state(worker) -> dict:
    """Runs inside each vLLM worker: is CUDA Graph enabled there, and how many graphs did its dispatcher capture."""
    runner = getattr(worker, "model_runner", None)
    comp = getattr(getattr(runner, "vllm_config", None), "compilation_config", None)
    state = {"enforce_eager": bool(getattr(comp, "enforce_eager", True))}
    for attr in ("cudagraph_dispatcher", "cudagraph_runtime_mode"):
        obj = getattr(runner, attr, None)
        if obj is None:
            continue
        slots = getattr(obj, "__slots__", ())
        attrs = {
            **getattr(obj, "__dict__", {}),
            **{s: getattr(obj, s) for s in slots if hasattr(obj, s)},
        }
        counts = {
            k: len(v)
            for k, v in attrs.items()
            if isinstance(v, dict | list | tuple) and ("graph" in k or "entr" in k)
        }
        state[attr] = {"type": type(obj).__name__, "captured": counts}
    return state


def _captured_graphs(state: dict) -> int | None:
    """Total number of captured graphs recorded by a dispatcher state; None when it records nothing we recognise."""
    counts: list[int] = []
    for key in ("cudagraph_dispatcher", "cudagraph_runtime_mode"):
        for name, n in state.get(key, {}).get("captured", {}).items():
            if "entries" in name or "graphs" in name:
                counts.append(n)
    return sum(counts) if counts else None


def check_cuda_graph(
    llm, enforce_eager: bool, log_capture: _GraphLogCapture
) -> tuple[bool, str]:
    """PASS only with positive evidence of capture: the workers report a non-eager dispatcher holding graphs, or the
    engine logged a finished capture in this process. (With an out-of-process engine core the log line is not seen
    here, so the worker query is tried first.)"""
    if enforce_eager:
        return True, "N/A (--enforce_eager True: CUDA Graph disabled on request)"
    evidence: list[str] = []
    ok: bool | None = None
    try:
        states = llm.collective_rpc(_worker_graph_state)
        evidence += [f"worker: {s}" for s in states]
        if any(s.get("enforce_eager", True) for s in states):
            ok = False
        else:
            captured = [_captured_graphs(s) for s in states]
            if all(c is not None for c in captured):
                ok = all(c > 0 for c in captured)
    except Exception as e:  # the RPC surface differs across vLLM versions
        evidence.append(f"worker query unavailable ({type(e).__name__}: {e})")
    started = [line for line in log_capture.lines if "capturing" in line.lower()]
    finished = [line for line in log_capture.lines if "finished" in line.lower()]
    evidence.append(
        f"capture log lines seen here: started={len(started)} finished={len(finished)}"
    )
    if ok is None:
        ok = bool(started) and bool(finished)
    if not ok and not (started or finished):
        evidence.append("no capture evidence from either source")
    return ok, "; ".join(evidence)


def get_wikitext2(tokenizer, sequence_length: int):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    n = ids.numel() // sequence_length
    return [ids[:, i * sequence_length : (i + 1) * sequence_length] for i in range(n)]


def compare_prompt(r, o, cosine_threshold: float) -> dict:
    import torch
    import torch.nn.functional as F

    v_out = o.outputs[0]
    v_ids = list(v_out.token_ids)
    n_ids = r["gen_ids"]
    prefix_match = 0
    for a, b in zip(v_ids, n_ids):
        if a == b:
            prefix_match += 1
        else:
            break
    tok_match = sum(1 for a, b in zip(v_ids, n_ids) if a == b)

    native_logp = F.log_softmax(r["last_logits"].float(), dim=-1)
    v_lp_dict = v_out.logprobs[0]  # token id -> Logprob
    v_top1 = v_ids[0]
    n_top1 = r["top20_ids"][0]

    # cosine over the token ids that are in BOTH top-20 lists
    shared_ids = [tid for tid in r["top20_ids"] if tid in v_lp_dict]
    if shared_ids:
        v_vec = torch.tensor(
            [v_lp_dict[tid].logprob for tid in shared_ids], dtype=torch.float32
        )
        n_vec = native_logp[shared_ids]
        cos_sim = F.cosine_similarity(v_vec.unsqueeze(0), n_vec.unsqueeze(0)).item()
        max_lp_err = (v_vec - n_vec).abs().max().item()
    else:
        cos_sim = max_lp_err = float("nan")

    return {
        "prompt": r["prompt"],
        "v_text": v_out.text,
        "n_text": r["gen_text"],
        "prefix_match": prefix_match,
        "n_gen": len(n_ids),
        "token_match": tok_match,
        "top1_match": v_top1 == n_top1,
        "v_top1": v_top1,
        "n_top1": n_top1,
        "shared_top20": len(shared_ids),
        "cos_sim": cos_sim,
        "max_lp_err": max_lp_err,
        "cos_ok": cos_sim > cosine_threshold,
    }


def print_summary(rows: list[tuple[str, bool, str]]) -> bool:
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"{'check':44s} {'result':6s} detail")
    print("-" * 100)
    for name, ok, detail in rows:
        print(f"{name:44s} {'PASS' if ok else 'FAIL':6s} {detail}")
    print("=" * 100)
    return all(ok for _, ok, _ in rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        required=True,
        help="WUSH MoE checkpoint directory (from export_wush_moe.py).",
    )
    ap.add_argument(
        "--ref_pt",
        default=None,
        help="native reference; default <model>/wush_native_ref.pt.",
    )
    ap.add_argument("--tensor_parallel_size", "--tp", dest="tp", type=int, default=1)
    ap.add_argument("--enable_expert_parallel", "--ep", dest="ep", action="store_true")
    ap.add_argument(
        "--enforce_eager",
        type=str2bool,
        default=False,
        help="False (default) verifies CUDA Graph capture.",
    )
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    ap.add_argument(
        "--ppl_threshold",
        type=float,
        default=0.02,
        help="pass if |vLLM PPL - native PPL| <= this.",
    )
    ap.add_argument(
        "--cosine_threshold",
        type=float,
        default=0.99,
        help="pass if first-token top-20 logprob cosine > this.",
    )
    ap.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="default: the value stored in the reference.",
    )
    ap.add_argument(
        "--seq_len",
        type=int,
        default=None,
        help="WikiText-2 sequence length; default: the value stored in the reference.",
    )
    ap.add_argument(
        "--max_ppl_seqs", type=int, default=0, help="0 = the full test set."
    )
    ap.add_argument("--skip_ppl", action="store_true")
    ap.add_argument(
        "--attention_backend",
        default=None,
        help="e.g. FLASHINFER / FLASH_ATTN / TRITON_ATTN; default = vLLM's choice.",
    )
    ap.add_argument(
        "--report_json",
        default=None,
        help="optional path to save the per-prompt results and the summary.",
    )
    args = ap.parse_args()

    import torch
    import transformers

    from vllm import LLM, SamplingParams

    ref_path = args.ref_pt or os.path.join(args.model, "wush_native_ref.pt")
    assert os.path.isfile(ref_path), (
        f"native reference not found: {ref_path} (export with export_wush_moe.py without --skip_ref_eval)"
    )
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    native_ppl = ref.get("wikitext2_ppl")
    seq_len = args.seq_len or int(ref.get("eval_seq_len", 2048))
    max_new_tokens = args.max_new_tokens or int(ref.get("max_new_tokens", 32))
    do_ppl = (not args.skip_ppl) and native_ppl is not None
    assert args.max_model_len >= seq_len + 1, (
        f"--max_model_len must be >= seq_len + 1 = {seq_len + 1}"
    )
    assert ref.get("wikitext2_ppl") is not None or args.skip_ppl, (
        "the reference has no WikiText-2 PPL; pass --skip_ppl"
    )

    mode = (
        f"TP={args.tp} EP={args.ep} CUDA Graph={'off' if args.enforce_eager else 'on'}"
    )
    print(
        f"=== vLLM WUSH MoE E2E: {args.model} [{mode}] (no --quantization passed) ===",
        flush=True,
    )
    capture = _GraphLogCapture()
    logging.getLogger("vllm").addHandler(capture)

    t0 = time.time()
    kwargs = {}
    if args.attention_backend is not None:
        from vllm.config.attention import AttentionBackendEnum

        kwargs["attention_backend"] = AttentionBackendEnum[
            args.attention_backend.upper()
        ]
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.ep,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        **kwargs,
    )
    print(
        f"[vLLM] loaded in {time.time() - t0:.1f}s; quantization in config: {llm.llm_engine.model_config.quantization}",
        flush=True,
    )

    rows: list[tuple[str, bool, str]] = []
    rows.append(
        ("1. CUDA Graph capture", *check_cuda_graph(llm, args.enforce_eager, capture))
    )

    # 2 + 3. greedy generation and first-token top-20 logprobs
    prompts = [r["prompt"] for r in ref["prompts"]]
    outs = llm.generate(
        prompts,
        SamplingParams(temperature=0.0, max_tokens=max_new_tokens, logprobs=20),
        use_tqdm=False,
    )
    print("\n=== Prompt-by-prompt (vLLM vs native QuantLinear) ===", flush=True)
    results = [
        compare_prompt(r, o, args.cosine_threshold)
        for r, o in zip(ref["prompts"], outs)
    ]
    for res in results:
        print(f"  Prompt: {res['prompt']!r}")
        print(
            f"    Top-1 match: {res['top1_match']} (vLLM={res['v_top1']}, native={res['n_top1']}) | shared top-20: {res['shared_top20']}/20"
        )
        print(
            f"    Top-20 logprob cos_sim={res['cos_sim']:.6f} max_err={res['max_lp_err']:.4f}"
        )
        print(
            f"    Greedy tokens: exact_prefix={res['prefix_match']}/{res['n_gen']}, token_eq={res['token_match']}/{res['n_gen']}"
        )
        print(f"    vLLM   : {res['v_text'][:100]!r}")
        print(f"    Native: {res['n_text'][:100]!r}", flush=True)
    min_prefix = min(res["prefix_match"] for res in results)
    rows.append(
        (
            "2. Greedy generation prefix",
            min_prefix > 0,
            f"min exact_prefix={min_prefix}/{results[0]['n_gen']}, "
            f"full-match={sum(res['prefix_match'] == res['n_gen'] for res in results)}/{len(results)} prompts",
        )
    )
    min_cos = min(res["cos_sim"] for res in results)
    rows.append(
        (
            f"3. First-token top-20 logprob cosine > {args.cosine_threshold}",
            all(res["cos_ok"] for res in results),
            f"min cos_sim={min_cos:.6f}",
        )
    )

    # 4. WikiText-2 PPL
    if do_ppl:
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
        eval_data = get_wikitext2(tokenizer, seq_len)
        if args.max_ppl_seqs > 0:
            eval_data = eval_data[: args.max_ppl_seqs]
        t_ppl = time.time()
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        ppl_outs = llm.generate(
            [{"prompt_token_ids": seq[0].tolist()} for seq in eval_data],
            sp,
            use_tqdm=False,
        )
        nll_sum, n_toks = 0.0, 0
        for seq, out in zip(eval_data, ppl_outs):
            tok_ids = seq[0].tolist()
            for pos in range(1, len(tok_ids)):
                nll_sum -= out.prompt_logprobs[pos][tok_ids[pos]].logprob
                n_toks += 1
        vllm_ppl = math.exp(nll_sum / n_toks)
        delta = vllm_ppl - native_ppl
        print(
            f"\n=== WikiText-2 PPL ({len(eval_data)} seqs x {seq_len}, {n_toks} tokens, {time.time() - t_ppl:.1f}s) ===\n"
            f"  vLLM   WUSH PPL: {vllm_ppl:.4f}\n  Native WUSH PPL: {native_ppl:.4f}\n  Delta (vLLM - Native): {delta:+.4f}",
            flush=True,
        )
        if args.max_ppl_seqs > 0:
            print(
                "  [warn] partial test set (--max_ppl_seqs): the threshold applies to the FULL test set",
                flush=True,
            )
        rows.append(
            (
                f"4. WikiText-2 |delta PPL| <= {args.ppl_threshold}",
                abs(delta) <= args.ppl_threshold,
                f"vLLM={vllm_ppl:.4f} native={native_ppl:.4f} delta={delta:+.4f}",
            )
        )

    ok = print_summary([("0. Load + generate without error", True, mode), *rows])
    if args.report_json:
        import json

        with open(args.report_json, "w") as f:
            json.dump(
                {
                    "model": args.model,
                    "mode": mode,
                    "prompts": results,
                    "summary": rows,
                    "ok": ok,
                },
                f,
                indent=2,
                default=str,
            )
        print(f"report saved to {args.report_json}")
    print("E2E_VERIFY_OK" if ok else "E2E_VERIFY_FAILED", flush=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
