# Decoder-only Transformer 消融实验

> 语料：CS336 Assignment 1 的 TinyStories 5M sample；固定随机种子下的对比实验。

## 结构消融

![RoPE 与残差连接消融](figures/architecture_ablation.png)

| 配置 | RoPE | 残差连接 | 参数量 | 最终训练 loss | 验证 loss | 训练耗时 (s) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| baseline | 开 | 开 | 147,968 | 2.4191 | 2.4262 | 18.72 |
| without_rope | 关 | 开 | 147,968 | 2.4933 | 2.5282 | 11.50 |
| without_residual | 开 | 关 | 147,968 | 3.0236 | 3.1420 | 13.08 |

## KV cache 推理消融（基线模型，greedy decoding）

![KV Cache 推理吞吐对比](figures/kv_cache_benchmark.png)

Cache prefill 与 no-cache logits 最大绝对误差：`0.00e+00`。

| 配置 | 生成 token 数 | 耗时 (s) | tokens/s | 相对加速 |
| --- | ---: | ---: | ---: | ---: |
| 不使用 KV cache | 256 | 1.0521 | 243.33 | 1.00× |
| 使用 KV cache | 256 | 0.3925 | 652.21 | 2.68× |

## 复现配置

```json
{
  "text_file": "tinystories_sample_5M.txt",
  "steps": 600,
  "batch_size": 8,
  "seq_len": 64,
  "dim": 64,
  "n_layers": 2,
  "n_heads": 4,
  "seed": 42,
  "max_new_tokens": 256,
  "model_max_seq_len": 272,
  "output_dir": "results",
  "device": "cpu",
  "torch_version": "2.2.0"
}
```

图像由 `scripts/plot_experiments.py` 根据同一份 JSON 结果生成。
