# 从零实现 Decoder-only Transformer

本项目参考 Stanford CS336 Assignment 1，用 PyTorch 在不依赖 `torch.nn.Transformer` 的情况下实现一个 Decoder-only Transformer 语言模型，并进一步拓展了 **KV Cache** 和 **Attention Residuals**。

## 亮点

- 手写 RMSNorm、RoPE、causal multi-head self-attention、SwiGLU、AdamW、学习率调度等核心模块
- 实现 KV Cache 的 prefill 与逐 token 增量解码，逐位置 logits 对齐测试验证 0 误差
- 实现 AttnRes-lite：沿网络深度对 token embedding 与此前 block 输出做注意力聚合，并与 baseline 进行 loss 曲线比较

## 实验

实验使用 CS336 Assignment 1 的 TinyStories 5M sample。KV Cache 基准使用同一模型、同一 prompt，生成 256 个 token；预热后重复 5 次取中位数。

### KV Cache

![KV Cache 推理吞吐对比](results/figures/kv_cache_benchmark.png)

### AttnRes-lite

![baseline 与 AttnRes-lite 的训练 loss](results/figures/attn_res_loss_curve.png)

![RoPE 与 AttnRes-lite 架构对比](results/figures/architecture_ablation.png)

完整结果见 [results/ablation_results.md](results/ablation_results.md)。
