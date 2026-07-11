from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch

from .checkpoint import save_checkpoint
from .data import TokenDataset, load_text, split_train_val_text
from .lr_schedule import cosine_lr, set_lr
from .model import DecoderOnlyTransformer, TransformerConfig
from .optim import configure_optimizer
from .tokenizer import ByteTokenizer


@dataclass
class TrainingMetrics:
    """Serializable training summary used by the ablation script."""

    final_train_loss: float
    val_loss: float
    elapsed_seconds: float
    parameter_count: int
    device: str
    loss_history: list[dict[str, float | int]]


@torch.no_grad()
def evaluate(
    model: DecoderOnlyTransformer,
    dataset: TokenDataset,
    batch_size: int,
    device: str,
    num_batches: int,
) -> float:
    """Return mean next-token cross-entropy on held-out text."""

    was_training = model.training
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = dataset.get_batch(batch_size=batch_size, device=device)
        _, loss = model(x, targets=y)
        assert loss is not None
        losses.append(loss.item())
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def count_parameters(model: torch.nn.Module) -> int:
    """Count unique parameters; tied embedding/output weights appear only once."""

    return sum(parameter.numel() for parameter in {id(p): p for p in model.parameters()}.values())


def train(
    text_file: str | None = None,
    out_ckpt: str = "checkpoints/decoder_transformer.pt",
    max_steps: int = 200,
    batch_size: int = 16,
    seq_len: int = 128,
    model_max_seq_len: int | None = None,
    dim: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    lr: float = 3e-4,
    device: str | None = None,
    use_rope: bool = True,
    use_attn_res: bool = False,
    seed: int = 42,
    eval_batches: int = 8,
    val_fraction: float = 0.05,
    return_metrics: bool = False,
) -> DecoderOnlyTransformer | tuple[DecoderOnlyTransformer, TrainingMetrics]:
    """最小可用训练循环。

    你套磁时可以强调：forward、loss、backward、梯度裁剪、optimizer.step、
    学习率调度、checkpoint 都是自己串起来的。
    """

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    tokenizer = ByteTokenizer()
    train_text, val_text = split_train_val_text(load_text(text_file), val_fraction=val_fraction)
    dataset = TokenDataset(train_text, tokenizer, seq_len=seq_len)
    val_dataset = TokenDataset(val_text, tokenizer, seq_len=seq_len)

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        # 训练 batch 的长度和模型可支持的最大上下文可以不同；KV cache benchmark
        # 会使用更长的推理上下文，但训练仍在 seq_len 长度的样本上完成。
        max_seq_len=model_max_seq_len or seq_len,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        use_rope=use_rope,
        use_attn_res=use_attn_res,
    )
    model = DecoderOnlyTransformer(config).to(device)
    optimizer = configure_optimizer(model, lr=lr, weight_decay=0.1)

    model.train()
    start_time = time.time()
    final_train_loss = float("nan")
    loss_history: list[dict[str, float | int]] = []
    for step in range(max_steps):
        step_lr = cosine_lr(step, max_steps=max_steps, warmup_steps=max(10, max_steps // 20), max_lr=lr, min_lr=lr / 10)
        set_lr(optimizer, step_lr)

        x, y = dataset.get_batch(batch_size=batch_size, device=device)
        _, loss = model(x, targets=y)
        assert loss is not None
        final_train_loss = loss.item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 20 == 0 or step == max_steps - 1:
            elapsed = time.time() - start_time
            print(f"step={step:04d} loss={loss.item():.4f} lr={step_lr:.2e} elapsed={elapsed:.1f}s")
            loss_history.append({"step": step, "loss": loss.item()})

    elapsed_seconds = time.time() - start_time
    val_loss = evaluate(model, val_dataset, batch_size=batch_size, device=device, num_batches=eval_batches)
    metrics = TrainingMetrics(
        final_train_loss=final_train_loss,
        val_loss=val_loss,
        elapsed_seconds=elapsed_seconds,
        parameter_count=count_parameters(model),
        device=str(device),
        loss_history=loss_history,
    )
    print(f"validation_loss={metrics.val_loss:.4f} params={metrics.parameter_count:,}")
    save_checkpoint(out_ckpt, model, optimizer=optimizer, step=max_steps)
    model.training_metrics = asdict(metrics)  # type: ignore[attr-defined]
    return (model, metrics) if return_metrics else model
