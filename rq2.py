import argparse, csv, json
from pathlib import Path
from privacy import main
from metrics import map_at


def assess():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tiny")
    p.add_argument("--splits", type=int, nargs="+", default=[2, 4])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--checkpoint")
    p.add_argument("--manifest")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--boxes", help="JSON with gt and per-method detection predictions")
    p.add_argument("--out", default="results/privacy")
    a = p.parse_args()
    dest = Path(a.out)
    dest.mkdir(exist_ok=True, parents=True)
    if a.boxes:
        b = json.loads(Path(a.boxes).read_text())
        table = {k: map_at(b["gt"], pred) for k, pred in b["pred"].items()}
        (dest / "map50.json").write_text(json.dumps(table, indent=2))
        return
    rows = []
    for split in a.splits:
        data = main(
            a.model,
            split,
            a.epochs,
            manifest=a.manifest,
            lpips=a.lpips,
            checkpoint=a.checkpoint,
            save=dest / f"{a.model}_{split}.pt",
        )
        for name, v in data["results"].items():
            for attack in ["deconv", "encoder_decoder"]:
                rows.append(
                    dict(
                        model=a.model,
                        split=split,
                        protection=name,
                        attack=attack,
                        kl=v["kl"],
                        top1=v["task_top1"],
                        leakage=v["leakage"],
                        **v[attack],
                    )
                )
    with (dest / (a.model + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    assess()
