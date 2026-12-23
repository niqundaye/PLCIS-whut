import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def charts(rows, name, out):
    for axis in sorted(set(r["axis"] for r in rows)):
        sub = [r for r in rows if r["axis"] == axis]
        metrics = {
            "optimality_gap": ["mean_ratio", "mean_gap"],
            "throughput": ["speedup", "tp"],
            "privacy_load": ["leakage", "transmitted"],
        }.get(
            name, ["aid_s", "tcr", "atc_per_slot", "pld", "leakage", "ssim", "speedup"]
        )
        metrics = [k for k in metrics if any(r.get(k) != None for r in sub)]
        if not metrics:
            continue
        fig, axs = plt.subplots(
            len(metrics),
            1,
            figsize=(11, 3.6 * len(metrics)),
            squeeze=False,
            layout="constrained",
        )
        for ax, k in zip(axs[:, 0], metrics):
            for group in dict.fromkeys(
                (r["model"], r["label"] if axis != "arm" else "") for r in sub
            ):
                points = {}
                for r in sub:
                    if (
                        r["model"],
                        r["label"] if axis != "arm" else "",
                    ) == group and r.get(k) != None:
                        points.setdefault(r["x"], []).append(r[k])
                if points:
                    ax.plot(
                        list(points),
                        [np.mean(y) for y in points.values()],
                        "o-" if axis != "arm" else "o",
                        label=" ".join(group),
                    )
            ax.set_ylabel(k)
            ax.set_xlabel(axis)
            ax.tick_params(axis="x", rotation=28)
            ax.legend(fontsize=7, ncol=4)
        fig.suptitle(
            name
            + " | "
            + (
                "synthetic profiles"
                if any(r["source"] == "synthetic" for r in sub)
                else "user profiles"
            )
        )
        fig.savefig(out / (name + "_" + axis + ".png"), dpi=120)
        plt.close(fig)


def learning(out):
    import json

    rows = [
        json.loads(line)
        for line in (out / "sensitivity.jsonl").read_text().splitlines()
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, group in zip(axes.flat, ["batch", "alpha", "lr", "methods"]):
        for label in dict.fromkeys(r["label"] for r in rows):
            if (label.split("=")[0] if "=" in label else "methods") != group:
                continue
            for model in dict.fromkeys(r["model"] for r in rows):
                vals = [
                    r["training_rewards"]
                    for r in rows
                    if r["label"] == label and r["model"] == model
                ]
                if vals:
                    ax.plot(
                        np.arange(len(vals[0])) + 1,
                        np.mean(vals, 0),
                        label=model + " " + label,
                    )
        ax.set(xlabel="Episode", ylabel="Reward / slot", title=group)
        ax.legend(fontsize=7)
    fig.suptitle("Training diagnostics")
    fig.savefig(out / "sensitivity_learning.png", dpi=130)
    plt.close(fig)
