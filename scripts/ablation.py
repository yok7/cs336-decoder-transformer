"""Run reproducible RoPE, AttnRes-lite and KV-cache experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cs336_basics.data import load_text
from cs336_basics.kv_cache import LayerKVCache
from cs336_basics.plotting import render_experiment_figures
from cs336_basics.tokenizer import ByteTokenizer
from cs336_basics.train import train


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def cache_prefill_max_logit_diff(model, input_ids: torch.Tensor) -> float:
    """Correct cache prefill must match a no-cache full forward pass."""

    model.eval()
    no_cache_logits, _ = model(input_ids)
    caches = [LayerKVCache() for _ in model.blocks]
    cache_logits, _ = model(input_ids, kv_caches=caches, start_pos=0)
    return (no_cache_logits - cache_logits).abs().max().item()


@torch.no_grad()
def benchmark_generation(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    use_kv_cache: bool,
    device: str,
    repeats: int = 5,
) -> dict[str, float]:
    """Measure greedy decoding repeatedly and report the median wall time."""

    model.eval()
    _ = model.generate(input_ids, max_new_tokens=4, temperature=0.0, use_kv_cache=use_kv_cache)
    synchronize(device)
    elapsed_runs = []
    output = input_ids
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        output = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.0, use_kv_cache=use_kv_cache)
        synchronize(device)
        elapsed_runs.append(time.perf_counter() - start)
    elapsed = sorted(elapsed_runs)[len(elapsed_runs) // 2]
    return {
        "elapsed_seconds": elapsed,
        "tokens_per_second": max_new_tokens / elapsed,
        "output_tokens": int(output.size(1)),
    }


def markdown_report(results: dict) -> str:
    lines = [
        "# Decoder-only Transformer 实验结果",
        "",
        "> 语料：CS336 Assignment 1 的 TinyStories 5M sample；固定随机种子下的对比实验。",
        "",
        "## 架构对比",
        "",
        "![RoPE 与 AttnRes-lite 架构对比](figures/architecture_ablation.png)",
        "",
        "| 配置 | RoPE | AttnRes-lite | 参数量 | 最终训练 loss | 验证 loss | 训练耗时 (s) |",
        "| --- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results["architecture_ablation"]:
        lines.append(
            f"| {row['name']} | {'开' if row['use_rope'] else '关'} | {'开' if row['use_attn_res'] else '关'} | "
            f"{row['parameter_count']:,} | {row['final_train_loss']:.4f} | {row['val_loss']:.4f} | {row['elapsed_seconds']:.2f} |"
        )
    cache = results["kv_cache"]
    no_cache, with_cache = cache["without_cache"], cache["with_cache"]
    speedup = no_cache["elapsed_seconds"] / with_cache["elapsed_seconds"]
    lines += [
        "",
        "## AttnRes-lite 训练曲线",
        "",
        "![baseline 与 AttnRes-lite 的训练 loss](figures/attn_res_loss_curve.png)",
        "",
        "## KV cache 推理基准（基线模型，greedy decoding）",
        "",
        "![KV Cache 推理吞吐对比](figures/kv_cache_benchmark.png)",
        "",
        f"Cache prefill 与 no-cache logits 最大绝对误差：`{cache['prefill_max_logit_diff']:.2e}`。",
        "",
        "| 配置 | 生成 token 数 | 耗时 (s) | tokens/s | 相对加速 |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| 不使用 KV cache | {cache['max_new_tokens']} | {no_cache['elapsed_seconds']:.4f} | {no_cache['tokens_per_second']:.2f} | 1.00× |",
        f"| 使用 KV cache | {cache['max_new_tokens']} | {with_cache['elapsed_seconds']:.4f} | {with_cache['tokens_per_second']:.2f} | {speedup:.2f}× |",
        "",
        "## 复现配置",
        "",
        "```json",
        json.dumps(results["config"], ensure_ascii=False, indent=2),
        "```",
        "",
        "图像由 `scripts/plot_experiments.py` 根据同一份 JSON 结果生成。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RoPE/AttnRes-lite/KV-cache experiments and write Markdown/JSON tables.")
    parser.add_argument("--text_file", type=str, required=True, help="UTF-8 corpus, e.g. TinyStories sample")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--model_max_seq_len",
        type=int,
        default=None,
        help="模型推理的最大上下文；默认设为 prompt 长度 + max_new_tokens，训练仍使用 seq_len。",
    )
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    prompt_len = 16
    if args.model_max_seq_len is None:
        args.model_max_seq_len = prompt_len + args.max_new_tokens
    if args.model_max_seq_len < prompt_len + args.max_new_tokens:
        raise ValueError("model_max_seq_len must be at least prompt length + max_new_tokens for a fair comparison")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        ("baseline", True, False),
        ("without_rope", False, False),
        ("attn_res_lite", True, True),
    ]
    rows, baseline_model = [], None
    for name, use_rope, use_attn_res in variants:
        print(f"\n=== {name}: rope={use_rope}, attn_res_lite={use_attn_res} ===")
        model, metrics = train(
            text_file=args.text_file,
            out_ckpt=f"checkpoints/{name}_ablation.pt",
            max_steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            model_max_seq_len=args.model_max_seq_len,
            dim=args.dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            use_rope=use_rope,
            use_attn_res=use_attn_res,
            seed=args.seed,
            device=device,
            return_metrics=True,
        )
        rows.append({"name": name, "use_rope": use_rope, "use_attn_res": use_attn_res, **asdict(metrics)})
        if name == "baseline":
            baseline_model = model

    assert baseline_model is not None
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(load_text(args.text_file))[:prompt_len]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    cache = {
        "prefill_max_logit_diff": cache_prefill_max_logit_diff(baseline_model, input_ids),
        "max_new_tokens": args.max_new_tokens,
        "without_cache": benchmark_generation(baseline_model, input_ids, args.max_new_tokens, False, device),
        "with_cache": benchmark_generation(baseline_model, input_ids, args.max_new_tokens, True, device),
    }
    report_config = {**vars(args), "device": device, "torch_version": torch.__version__}
    report_config["text_file"] = Path(args.text_file).name
    results = {
        "config": report_config,
        "architecture_ablation": rows,
        "kv_cache": cache,
    }
    (output_dir / "ablation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "ablation_results.md").write_text(markdown_report(results), encoding="utf-8")
    render_experiment_figures(results, output_dir / "figures")
    print(f"\nSaved tables and figures to {output_dir}")


if __name__ == "__main__":
    main()
