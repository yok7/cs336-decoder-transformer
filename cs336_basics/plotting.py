"""根据消融实验 JSON 生成 README 可直接引用的图表。"""

from __future__ import annotations

from pathlib import Path


def _save_figure(figure, output_base: Path) -> None:
    """同时输出网页预览和报告插图常用格式。"""

    for extension in ("png", "pdf"):
        figure.savefig(output_base.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")


def render_experiment_figures(results: dict, output_dir: str | Path) -> None:
    """绘制结构消融图与 KV Cache 基准图。"""

    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 图 1：同一训练设置下，比较 RoPE 与 AttnRes-lite 的验证 loss。
    architecture = results["architecture_ablation"]
    display_names = {
        "baseline": "Baseline",
        "without_rope": "w/o RoPE",
        "attn_res_lite": "AttnRes-lite",
    }
    colors = {
        "baseline": "#2563eb",
        "without_rope": "#f59e0b",
        "attn_res_lite": "#16a34a",
    }
    labels = [display_names[row["name"]] for row in architecture]
    losses = [row["val_loss"] for row in architecture]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(labels, losses, color=[colors[row["name"]] for row in architecture], width=0.62)
    ax.set_title("Architecture Comparison (Validation Loss)", fontsize=14, weight="bold")
    ax.set_ylabel("Validation cross-entropy loss")
    ax.set_ylim(0, max(losses) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, loss in zip(bars, losses):
        ax.text(bar.get_x() + bar.get_width() / 2, loss + 0.04, f"{loss:.4f}", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    _save_figure(fig, output_dir / "architecture_ablation")
    plt.close(fig)

    # 图 2：比较 baseline 与 AttnRes-lite 的训练 loss 轨迹。
    curves = {row["name"]: row["loss_history"] for row in architecture}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, label, color in [
        ("baseline", "Baseline", "#2563eb"),
        ("attn_res_lite", "AttnRes-lite", "#16a34a"),
    ]:
        points = curves[name]
        ax.plot([point["step"] for point in points], [point["loss"] for point in points], label=label, color=color, linewidth=2.2)
    ax.set_title("Training Loss: Baseline vs AttnRes-lite", fontsize=14, weight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Next-token cross-entropy loss")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure(fig, output_dir / "attn_res_loss_curve")
    plt.close(fig)

    # 图 2：同一模型、prompt 与生成长度下，比较 cache 开关的生成吞吐。
    cache = results["kv_cache"]
    without_cache = cache["without_cache"]
    with_cache = cache["with_cache"]
    throughputs = [without_cache["tokens_per_second"], with_cache["tokens_per_second"]]
    speedup = throughputs[1] / throughputs[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(["No KV Cache", "KV Cache"], throughputs, color=["#2563eb", "#16a34a"], width=0.55)
    ax.set_title(
        f"Autoregressive Decoding ({cache['max_new_tokens']} New Tokens)",
        fontsize=14,
        weight="bold",
    )
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_ylim(0, max(throughputs) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, throughput in zip(bars, throughputs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            throughput + max(throughputs) * 0.025,
            f"{throughput:.1f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.text(0.5, 0.92, f"{speedup:.2f}x speedup", transform=ax.transAxes, ha="center", fontsize=12, weight="bold")
    fig.tight_layout()
    _save_figure(fig, output_dir / "kv_cache_benchmark")
    plt.close(fig)
