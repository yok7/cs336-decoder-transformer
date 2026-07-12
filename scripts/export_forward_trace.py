"""导出一条真实前向传播的中间张量，供 draw.io 数值追踪页引用。

默认选择 baseline checkpoint、prompt="Once"、第 0 层第 0 个注意力头。
为了让图可读，向量只展示前 4 个维度；完整的 shape 与 4×4 attention 矩阵
会被原样写进 JSON。运行：
    python scripts/export_forward_trace.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cs336_basics.checkpoint import load_checkpoint
from cs336_basics.rope import apply_rope, precompute_rope_cache
from cs336_basics.tokenizer import ByteTokenizer


def _table(x: torch.Tensor, columns: int = 4) -> list[list[float]]:
    """把 [T, D] 张量裁到前 columns 维，并统一保留 4 位小数。"""
    x = x.detach().cpu().float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    return [[round(float(value), 4) for value in row[:columns]] for row in x]


def _matrix(x: torch.Tensor) -> list[list[float | str]]:
    """导出 attention 矩阵；-inf 保留为字符串，便于在图中直接展示。"""
    rows: list[list[float | str]] = []
    for row in x.detach().cpu().float():
        rows.append([
            "-inf" if torch.isneginf(value) else round(float(value), 4)
            for value in row
        ])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 Transformer 的真实前向数值追踪")
    parser.add_argument("--checkpoint", default="checkpoints/baseline_ablation.pt")
    parser.add_argument("--prompt", default="Once")
    parser.add_argument("--output", default="results/forward_trace.json")
    args = parser.parse_args()

    tokenizer = ByteTokenizer()
    # 不加 BOS：让 'Once' 恰好成为 4 个 byte token，attention 矩阵可完整放入图中。
    input_ids = torch.tensor([tokenizer.encode(args.prompt, add_bos=False)], dtype=torch.long)
    if input_ids.size(1) == 0:
        raise ValueError("prompt 不能为空")

    model, payload = load_checkpoint(args.checkpoint, map_location="cpu")
    model.eval()
    block = model.blocks[0]
    attn = block.attn

    with torch.no_grad():
        embedding = model.token_embedding(input_ids)                 # [1, T, 64]
        normalized = block.attn_norm(embedding)                       # [1, T, 64]
        q_before = attn._split_heads(attn.q_proj(normalized))         # [1, 4, T, 16]
        k_before = attn._split_heads(attn.k_proj(normalized))
        v = attn._split_heads(attn.v_proj(normalized))

        seq_len = input_ids.size(1)
        cos, sin = precompute_rope_cache(seq_len, attn.head_dim)
        q = apply_rope(q_before, cos, sin)
        k = apply_rope(k_before, cos, sin)

        # 只取第一层、第一个 head：它正是图上展示的那一个真实 attention 头。
        q0, k0, v0 = q[0, 0], k[0, 0], v[0, 0]
        score = q0 @ k0.transpose(0, 1) / math.sqrt(attn.head_dim)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        masked_score = score.masked_fill(~causal_mask, float("-inf"))
        weights = torch.softmax(masked_score, dim=-1)
        head_out = weights @ v0

        # 与模块 forward 相同的合并、投影和标准 residual 路径。
        all_scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
        all_scores = all_scores.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
        heads_out = torch.matmul(torch.softmax(all_scores, dim=-1), v)
        attn_projected = attn.out_proj(attn._merge_heads(heads_out))
        after_attn = embedding + attn_projected
        ffn_out = block.ffn(block.ffn_norm(after_attn))
        after_block = after_attn + ffn_out
        logits, _ = model(input_ids)
        top_values, top_ids = torch.topk(logits[0, -1], k=5)

    token_ids = input_ids[0].tolist()
    trace = {
        "source": {
            "checkpoint": args.checkpoint,
            "checkpoint_step": payload.get("step", 0),
            "prompt": args.prompt,
            "model_config": model.config.__dict__,
            "scope": "第 0 层、第 0 个注意力头；向量表格展示前 4 个维度。",
        },
        "tokens": [{"position": i, "id": token_id, "text": tokenizer.decode([token_id])}
                   for i, token_id in enumerate(token_ids)],
        "shapes": {
            "input_ids": list(input_ids.shape),
            "embedding": list(embedding.shape),
            "qkv_per_head": list(q.shape),
            "head_qkv": list(q0.shape),
            "attention_scores": list(score.shape),
            "attention_output": list(head_out.shape),
            "logits": list(logits.shape),
        },
        "embedding_first4": _table(embedding[0]),
        "rmsnorm_first4": _table(normalized[0]),
        "q_before_rope_first4": _table(q_before[0, 0]),
        "q_after_rope_first4": _table(q0),
        "k_after_rope_first4": _table(k0),
        "v_first4": _table(v0),
        "score_before_mask": _matrix(score),
        "causal_mask": [[int(value) for value in row] for row in causal_mask.tolist()],
        "score_after_mask": _matrix(masked_score),
        "attention_weights": _matrix(weights),
        "head_output_first4": _table(head_out),
        "attn_projected_first4": _table(attn_projected[0]),
        "after_attention_residual_first4": _table(after_attn[0]),
        "after_block_first4": _table(after_block[0]),
        "last_position_top5": [
            {"id": int(token_id), "text": tokenizer.decode([int(token_id)]), "logit": round(float(value), 4)}
            for token_id, value in zip(top_ids.tolist(), top_values.tolist())
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已导出真实前向追踪：{output}")


if __name__ == "__main__":
    main()
