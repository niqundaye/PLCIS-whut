"""Experiment runner. All arms of a comparison share the same scenario seeds."""

from pathlib import Path
import argparse, json, csv
from run import run
from experiments import pareto
from visualization import charts, learning

STUDIES = (
    "partitioning",
    "sensitivity",
    "optimality_gap",
    "pareto",
    "throughput",
    "network_scale",
    "privacy_load",
    "bandwidth",
    "ablation",
)
LEGACY = dict(zip(["table4"] + [f"fig{i}" for i in range(12, 20)], STUDIES))


def plans(name):
    name = LEGACY.get(name, name)
    if name == "partitioning":
        return [("DABP", {}), ("Prefix control", dict(partition="prefix"))]
    if name == "ablation":
        return [
            ("Full", {}),
            ("Prefix", dict(partition="prefix")),
            ("Cycle profile", dict(protection="cycle")),
            ("D3QN", dict(kind="d3qn")),
            ("Both", dict(partition="prefix", protection="cycle")),
        ]
    if name == "sensitivity":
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
    if name == "optimality_gap":
        return [("saper", dict(eds=i, oracle_trials=15)) for i in range(2, 6)]
    if name == "pareto":
        return [
            (k, dict(phi=p, kind=k))
            for k in "saper d3qn sac ppo lyapunov neur".split()
            for p in [0, 0.1, 0.25, 0.5, 1, 2]
        ]
    if name == "throughput":
        return [(k, dict(kind=k)) for k in "saper d3qn sac ppo neur".split()]
    settings = {
        "network_scale": {
            "rsus": [2, 4, 6, 8, 10],
            "eds": [10, 15, 20, 25, 30],
            "snr_db": [5, 10, 15, 20, 25],
        },
        "privacy_load": {"eds": [10, 15, 20, 25, 30]},
        "bandwidth": {"bandwidth": [20, 25, 30, 35, 40]},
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
        type=lambda key: LEGACY.get(key, key),
        choices=["quick", "all", *STUDIES],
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
        ["partitioning", "optimality_gap", "ablation"]
        if args.study == "quick"
        else (list(STUDIES) if args.study == "all" else [args.study])
    )
    for name in names:
        rows = []
        with (out / (name + ".jsonl")).open("w", encoding="utf8") as f:
            for model, path in suite.items():
                for seed in args.seeds or [cfg["seed"]]:
                    for label, params in plans(name):
                        if not path and name == "ablation":
                            label = {
                                "Cycle profile": "Fixed noise control",
                                "Both": "Prefix + fixed noise",
                            }.get(label, label)
                        axis = params.pop(
                            "axis",
                            {"optimality_gap": "eds", "pareto": "phi"}.get(name, "arm"),
                        )
                        setting = params.get(axis, label)
                        options = dict(cfg, seed=seed, profiles=path)
                        options.update(params)
                        if name == "sensitivity":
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
                    if name == "pareto":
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
        if name == "sensitivity":
            learning(out)
        print(name, len(rows), "runs", flush=True)


if __name__ == "__main__":
    main()
