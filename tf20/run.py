"""Sequential, shared-policy PLCIS scheduling. One decision per ED per slot."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from environment import VEC, demo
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
):
    if min(eds, rsus, slots, batch) < 1 or episodes < 0:
        raise ValueError("Invalid counts")
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rows = (
        json.loads(Path(profiles).read_text(encoding="utf-8-sig"))
        if profiles
        else demo()
    )
    route = np.load(trace, allow_pickle=False) if trace else None
    if route is not None and (route.shape[1:] != (eds, 2) or len(route) < slots + 2):
        raise ValueError("Expected at least slots + 2 positions per ED")
    env = VEC(rows, eds, rsus, seed, trace=route)
    agent = Agent(len(env.state), len(env.mask), kind=kind, batch=batch)
    if load:
        agent.net.load_weights(load)
        agent.target.set_weights(agent.net.get_weights())
    scale = np.array(
        [5000, 5000, 20, 20] + [800] * rsus + [60] * rsus + [1] * (rsus + 2),
        dtype=np.float32,
    )
    # Evaluation uses a separate seed and does not update the policy.
    for ep in range(episodes + 1):
        train = ep < episodes
        if not train:
            env = VEC(rows, eds, rsus, seed + 10000, trace=route)
        s, mask = env.reset()
        history, timings, eligible = [], [], []
        temp = max(0.01, 0.995**ep) if train else 0.01
        for slot in range(slots):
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
                history.append(record)
                s, mask = ns, nm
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(
        eds=30, rsus=5, slots=2, episodes=1, seed=7, batch=32
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    for key in ("profiles", "trace", "save", "load"):
        p.add_argument("--" + key)
    p.add_argument("--kind", choices=("saper", "sa", "per", "d3qn"), default="saper")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
