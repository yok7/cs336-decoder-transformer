# 从零实现 Decoder-only Transformer

基于 Stanford CS336 Assignment 1 的课程要求，用 PyTorch 从底层实现一个 Decoder-only Transformer 语言模型。项目没有调用 `torch.nn.Transformer`、`torch.nn.MultiheadAttention` 或 HuggingFace 模型；attention、RoPE、优化器和训练循环均为手写实现。

在 CS336 提供的 `tinystories_sample_5M.txt` 上训练基线模型，并完成 RoPE、残差连接与 KV Cache 的实验。

## 实现内容

- UTF-8 byte tokenizer 与 next-token 数据管线
- RMSNorm、RoPE、causal multi-head self-attention、SwiGLU、Pre-Norm Decoder Block
- 残差连接开关，用于结构消融
- 手写 AdamW、warmup + cosine 学习率、梯度裁剪、checkpoint、temperature / top-k 生成
- KV Cache 的 prefill 与逐 token decoding；包含与 no-cache 路径的 logits 一致性测试

## 目录

```text
cs336_basics/   # 模型、训练、优化器、KV cache 等核心实现
scripts/        # 训练、生成、消融与基准测试脚本
tests/          # shape、causal mask、RoPE、AdamW、KV cache 测试
results/        # 实验表格和图像
```

## 快速开始

```powershell
python -m pip install -e .
python -m pytest -q
```

训练：

```powershell
python scripts/train_tinystories.py `
  --text_file path/to/tinystories_sample_5M.txt `
  --max_steps 1000 --batch_size 16 --seq_len 128 --dim 256 --n_layers 4 --n_heads 4
```

运行实验：

```powershell
python scripts/ablation.py `
  --text_file path/to/tinystories_sample_5M.txt `
  --steps 600 --batch_size 8 --seq_len 64 --dim 64 --n_layers 2 --n_heads 4 `
  --max_new_tokens 256 --seed 42 --output_dir results
```

## 实验设置

- 语料：CS336 Assignment 1 仓库中的 `tests/fixtures/tinystories_sample_5M.txt`
- tokenizer：UTF-8 byte-level，词表大小 259
- 模型：2 layers、4 heads、hidden size 64
- 训练：600 steps、batch size 8、训练上下文长度 64、固定随机种子 42
- KV Cache 基准：同一基线模型、同一 16-token prompt、greedy decoding、生成 256 token；每种模式预热后重复 5 次，取中位耗时

## 结果

### 结构消融：RoPE 与残差连接

![RoPE 与残差连接消融](results/figures/architecture_ablation.png)

| 配置 | 验证 loss |
| --- | ---: |
| baseline | 2.4262 |
| without RoPE | 2.5282 |
| without residual | 3.1420 |

### 推理基准：KV Cache

![KV Cache 推理吞吐对比](results/figures/kv_cache_benchmark.png)

KV Cache prefill 与 no-cache forward 的最大 logits 误差为 `0.00e+00`。完整的参数、耗时和表格见 [实验报告](results/ablation_results.md)。

## 测试

```text
test_shapes.py          模型输出与 loss shape
test_attention_mask.py  因果掩码不读取未来 token
test_rope.py            RoPE shape 与范数保持
test_optimizer.py       AdamW 参数更新
test_residual.py        关闭残差后的反向传播
test_kv_cache.py        prefill / decode 与 no-cache 路径一致性
```
