"""Experiment runner. All arms of a comparison share the same scenario seeds."""

from pathlib import Path
import argparse, json, csv
from run import run
from experiments import pareto
from visualization import charts, learning


def plans(name):
    if name == "table4":
        return [("DABP", {}), ("Prefix control", dict(partition="prefix"))]
    if name == "fig19":
        return [
            ("Full", {}),
            ("Prefix", dict(partition="prefix")),
            ("Cycle profile", dict(protection="cycle")),
            ("D3QN", dict(kind="d3qn")),
            ("Both", dict(partition="prefix", protection="cycle")),
        ]
    if name == "fig12":
        return (
            [(k, dict(kind=k)) for k in ["saper", "d3qn", "sa", "per"]]
            + [("raw", dict(norm=False)), ("norm", dict(norm=True))]
            + [
                (f"{k}={v}", {k: v})
                for k, vs in dict(
                    batch=[32, 64, 128, 256],
                    alpha=[0.2, 0.4, 0.6, 0.8],
                    lr=[0.01, 0.001, 0.0001],
                ).items()
                for v in vs
            ]
        )
    if name == "fig13":
        return [("saper", dict(eds=i, oracle_trials=15)) for i in range(2, 6)]
    if name == "fig14":
        return [
            (k, dict(phi=p, kind=k))
            for k in "saper d3qn sac ppo lyapunov neur".split()
            for p in [0, 0.1, 0.25, 0.5, 1, 2]
        ]
    if name == "fig15":
        return [(k, dict(kind=k)) for k in "saper d3qn sac ppo neur".split()]
    settings = {
        "fig16": {
            "rsus": [2, 4, 6, 8, 10],
            "eds": [10, 15, 20, 25, 30],
            "snr_db": [5, 10, 15, 20, 25],
        },
        "fig17": {"eds": [10, 15, 20, 25, 30]},
        "fig18": {"bandwidth": [20, 25, 30, 35, 40]},
    }
    return [
        (k, dict(kind=k, **{key: v}, axis=key))
        for key, vs in settings[name].items()
        for v in vs
        for k in "saper d3qn sac ppo neur ali aei".split()
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study",
        default="quick",
        choices=["table4", "quick", "all"] + [f"fig{i}" for i in range(12, 20)],
    )
    parser.add_argument("--config", default="configs/quick.json")
    parser.add_argument("--profiles")
    parser.add_argument("--suite", help="JSON map of model names to profile paths")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    suite = (
        json.loads(Path(args.suite).read_text())
        if args.suite
        else {"single": args.profiles}
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = (
        ["table4", "fig13", "fig19"]
        if args.study == "quick"
        else (
            ["table4"] + [f"fig{i}" for i in range(12, 20)]
            if args.study == "all"
            else [args.study]
        )
    )
    for name in names:
        rows = []
        with (out / (name + ".jsonl")).open("w", encoding="utf8") as f:
            for model, path in suite.items():
                for seed in args.seeds or [cfg["seed"]]:
                    for label, params in plans(name):
                        if not path and name == "fig19":
                            label = {
                                "Cycle profile": "Fixed noise control",
                                "Both": "Prefix + fixed noise",
                            }.get(label, label)
                        axis = params.pop(
                            "axis", {"fig13": "eds", "fig14": "phi"}.get(name, "arm")
                        )
                        setting = params.get(axis, label)
                        options = dict(cfg, seed=seed, profiles=path)
                        options.update(params)
                        if name == "fig12":
                            import math

                            options["episodes"] = max(
                                options["episodes"],
                                math.ceil(
                                    1.5
                                    * max(256, cfg["batch"])
                                    / (options["eds"] * options["slots"])
                                ),
                            )
                        if (
                            options.get("episodes", 0)
                            * options["eds"]
                            * options["slots"]
                            < options["batch"]
                        ):
                            import math

                            options["episodes"] = math.ceil(
                                options["batch"]
                                * 1.5
                                / (options["eds"] * options["slots"])
                            )
                        result = run(**options)
                        result.update(
                            options=options, label=label, model=model, axis=axis
                        )
                        print(json.dumps(result, allow_nan=False), file=f, flush=True)
                        ev = result["evaluation"].copy()
                        ev.pop("actions")
                        trials = [x for x in result["oracle_trials"] if x["valid"]]
                        if trials:
                            ev.update(
                                valid=len(trials),
                                mean_gap=sum(x["gap"] for x in trials) / len(trials),
                                mean_ratio=sum(x["ratio"] for x in trials)
                                / len(trials),
                            )
                        rows.append(
                            dict(
                                model=model,
                                seed=seed,
                                label=label,
                                axis=axis,
                                x=setting,
                                source=path or "synthetic",
                                **ev,
                            )
                        )
                    if name == "fig14":
                        group = [
                            r
                            for r in rows
                            if r["model"] == model
                            and r["seed"] == seed
                            and r["label"] == "saper"
                            and r["aid_s"] is not None
                        ]
                        if group:
                            ids, winner = pareto(
                                [[r["aid_s"], r["pld"]] for r in group]
                            )
                            for i, row in enumerate(group):
                                row.update(front=i in ids, selected=i == winner)
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
            )
            writer.writeheader()
            writer.writerows(rows)
        charts(rows, name, out)
        if name == "fig12":
            learning(out)
        print(name, len(rows), "runs", flush=True)


if __name__ == "__main__":
    main()
