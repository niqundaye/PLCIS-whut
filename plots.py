import matplotlib.pyplot as plt, json
from pathlib import Path


def plot():
    path = Path("examples")
    data = json.loads((path / "comparison.json").read_text())
    oracle = json.loads((path / "oracle.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].barh(
        [r["method"] for r in data],
        [r["evaluation"]["aid_s"] for r in data],
        color="#217b83",
    )
    axes[0].set_xlabel("Mean latency of completed tasks (s)")
    axes[1].boxplot(
        [[r["ratio"] for r in oracle if r["eds"] == i] for i in range(2, 6)],
        tick_labels=[2, 3, 4, 5],
    )
    axes[1].set(xlabel="Devices", ylabel="Optimal cost / sequential greedy cost")
    fig.suptitle("Synthetic pipeline checks only | Not manuscript results")
    fig.savefig(path / "demo.png", dpi=160)


if __name__ == "__main__":
    plot()
