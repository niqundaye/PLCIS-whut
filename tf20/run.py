"""Sequential, shared-policy PLCIS scheduling. One decision per ED per slot."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from environment import VEC, demo, validate_profiles
from .agents import Agent


def run(
    eds=30,
    rsus=5,
    slots=2,
    episodes=1,
    seed=7,
    batch=32,
    profiles=None,
    trace=None,
    save=None,
    load=None,
    kind="saper",
    eval_slots=None,
    require_coverage=True,
    deadline_s=0.4,
    energy_j=50.0,
    norm=False,
    decisions_out=None,
    strict=False,
):
    eval_slots = slots if eval_slots is None else eval_slots
    if strict and not profiles:
        raise ValueError(
            "Supply --profiles or use --preset quick_test for synthetic inputs"
        )
    if strict and not episodes and not load:
        raise ValueError("Evaluation only requires --load")
    if min(eds, rsus, slots, eval_slots, batch) < 1 or episodes < 0:
        raise ValueError("Invalid counts")
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rows = (
        json.loads(Path(profiles).read_text(encoding="utf-8-sig"))
        if profiles
        else demo()
    )
    validate_profiles(rows, require_noise=strict)
    limits = dict(
        require_coverage=require_coverage, deadline_s=deadline_s, energy_j=energy_j
    )
    horizon = max(slots if episodes else 0, eval_slots)
    route = np.load(trace, allow_pickle=False) if trace else None
    if route is not None and (route.shape[1:] != (eds, 2) or len(route) < horizon + 2):
        raise ValueError("Expected at least horizon + 2 positions per ED")
    env = VEC(rows, eds, rsus, seed, trace=route, **limits)
    agent = Agent(len(env.state), len(env.mask), kind=kind, batch=batch)
    if load:
        agent.net.load_weights(load)
        agent.target.set_weights(agent.net.get_weights())
    scale = np.array(
        [5000, 5000, 20, 20] + [800] * rsus + [60] * rsus + [1] * (rsus + 2),
        dtype=np.float32,
    )
    if not norm:
        scale = 1.0
    training = []
    # Evaluation uses a separate seed and does not update the policy.
    for ep in range(episodes + 1):
        train = ep < episodes
        if not train:
            env = VEC(rows, eds, rsus, seed + 10000, trace=route, **limits)
        s, mask = env.reset()
        history, timings, eligible = [], [], []
        temp = max(0.01, 0.995**ep) if train else 0.01
        for slot in range(slots if train else eval_slots):
            for i in range(eds):
                eligible.append(int(mask.sum()))
                before = time.perf_counter()
                a = agent.act(s / scale, mask, temp)
                timings.append((time.perf_counter() - before) * 1000)
                (ns, nm), reward, record = env.step(a)
                if train:
                    agent.update(
                        s / scale,
                        a,
                        reward,
                        ns / scale,
                        nm,
                        i == eds - 1 and slot == slots - 1,
                    )
                if not train and decisions_out:
                    record.update(
                        slot=slot,
                        ed=i,
                        action=None if a is None else env.actions[a].tolist(),
                    )
                history.append(record)
                s, mask = ns, nm
        if train:
            training.append(
                dict(
                    episode=ep,
                    temperature=temp,
                    mean_reward=-float(np.mean([r["cost"] for r in history])),
                    updates=agent.k,
                )
            )
    if decisions_out:
        with open(decisions_out, "x", encoding="utf8") as stream:
            for row in history:
                print(json.dumps(row, allow_nan=False), file=stream)
    if save:
        agent.net.save_weights(save)
    delays = [x["delay"] for x in history if x["completed"]]
    return dict(
        tensorflow=tf.__version__,
        simulation=True,
        profiles=profiles or "synthetic",
        seed=seed,
        eds=eds,
        rsus=rsus,
        slots=slots,
        eval_slots=eval_slots,
        batch=batch,
        training=training,
        limits=limits,
        norm=norm,
        trace=trace,
        checkpoint=load,
        dropped=len(history) - len(delays),
        no_feasible_actions=eligible.count(0),
        mean_cost=float(np.mean([r["cost"] for r in history])),
        episodes=episodes,
        updates=agent.k,
        method=kind,
        state_dim=len(s),
        network_outputs=len(mask),
        decisions=len(history),
        mean_feasible=float(np.mean(eligible)),
        tcr=len(delays) / len(history),
        simulated_aid_s=float(np.mean(delays)) if delays else None,
        host_action_selection_median_ms=float(np.median(timings)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=("default", "quick_test"), default="default")
    for key in ("eds", "rsus", "slots", "eval_slots", "episodes", "seed", "batch"):
        p.add_argument("--" + key.replace("_", "-"), dest=key, type=int)
    for key in ("profiles", "trace", "save", "load", "decisions_out"):
        p.add_argument("--" + key.replace("_", "-"), dest=key)
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--energy-j", type=float)
    p.add_argument(
        "--allow-offline-local",
        action="store_false",
        dest="require_coverage",
        default=None,
    )
    p.add_argument("--norm", action="store_true")
    p.add_argument("--kind", choices=("saper", "sa", "per", "d3qn"), default="saper")
    args = vars(p.parse_args())
    preset = args.pop("preset")
    path = Path(__file__).resolve().parents[1] / "configs" / (preset + ".json")
    config = json.loads(path.read_text())
    config.update({k: v for k, v in args.items() if v is not None})
    if preset == "default" and not config.get("profiles"):
        p.error("Provide --profiles or choose --preset quick_test")
    if config.get("decisions_out") and Path(config["decisions_out"]).exists():
        p.error("Choose a new path for --decisions-out")
    result = run(strict=preset == "default", **config)
    result["preset"] = preset
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
