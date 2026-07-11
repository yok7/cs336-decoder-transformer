# Decoder-only Transformer 实验结果

> 语料：CS336 Assignment 1 的 TinyStories 5M sample；固定随机种子下的对比实验。

## 架构对比

![RoPE 与 AttnRes-lite 架构对比](figures/architecture_ablation.png)

| 配置 | RoPE | AttnRes-lite | 参数量 | 最终训练 loss | 验证 loss | 训练耗时 (s) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| baseline | 开 | 关 | 279,296 | 2.3690 | 2.3361 | 15.55 |
| without_rope | 关 | 关 | 279,296 | 2.4865 | 2.4628 | 12.73 |
| attn_res_lite | 开 | 开 | 279,680 | 2.5742 | 2.4056 | 17.86 |

## AttnRes-lite 训练曲线

![baseline 与 AttnRes-lite 的训练 loss](figures/attn_res_loss_curve.png)

## KV cache 推理基准（基线模型，greedy decoding）

![KV Cache 推理吞吐对比](figures/kv_cache_benchmark.png)

Cache prefill 与 no-cache logits 最大绝对误差：`0.00e+00`。

| 配置 | 生成 token 数 | 耗时 (s) | tokens/s | 相对加速 |
| --- | ---: | ---: | ---: | ---: |
| 不使用 KV cache | 256 | 1.2751 | 200.77 | 1.00× |
| 使用 KV cache | 256 | 0.5715 | 447.92 | 2.23× |

## 复现配置

```json
{
  "text_file": "tinystories_sample_5M.txt",
  "steps": 600,
  "batch_size": 8,
  "seq_len": 64,
  "dim": 64,
  "n_layers": 4,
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
