import argparse, json, torch as t, numpy as np
from environment import VEC, demo
from agents import Agent, Actor


def run(
    kind="saper",
    eds=10,
    rsus=2,
    seed=7,
    episodes=2,
    slots=10,
    profiles=None,
    trace=None,
    bandwidth=30,
    phi=0.5,
    batch=128,
    lr=0.001,
    alpha=0.6,
    norm=False,
    save=None,
    partition="dabp",
    protection="an",
    oracle_trials=0,
    log_actions=False,
    snr_db=None,
    require_coverage=True,
):
    t.set_num_threads(1)
    np.random.seed(seed)
    t.manual_seed(seed)
    from pathlib import Path

    prof = (
        json.loads(Path(profiles).read_text(encoding="utf-8-sig"))
        if profiles
        else demo()
    )

    from baselines import substitute

    prof = substitute(prof, partition, protection, not profiles)
    if oracle_trials and (kind != "saper" or eds > 5 or rsus > 5):
        raise ValueError("small oracle requires SAPER, <=5 devices and <=5 RSUs")

    def env(k):
        return VEC(
            prof,
            eds,
            rsus,
            k,
            bandwidth,
            phi,
            np.load(trace) if trace else None,
            snr_db=snr_db,
            require_coverage=require_coverage,
        )

    e = env(seed)
    control = kind in ["ali", "aei", "neur", "lyapunov", "greedy"]
    agent = (
        None
        if control
        else (Actor if kind in ["sac", "ppo"] else Agent)(
            len(e.state), len(e.mask), kind, batch=batch, lr=lr, alpha=alpha
        )
    )
    scale = (
        np.r_[
            5000, 5000, 20, 20, np.full(rsus, 800), np.full(rsus, 60), np.ones(rsus + 2)
        ].astype("f")
        if norm
        else 1
    )

    def roll(e, temp, train, steps=slots, reset=True):
        s, m = e.reset() if reset else e.observe()
        log = []
        queue = 0
        for k in range(eds * steps):
            if agent:
                a = agent.act(s / scale, m, temp)
            elif kind == "ali":
                a = 0 if m[0] else None
            else:
                ok = m.copy()
                if kind == "aei":
                    ok &= (e.b == 0) & (e.w == 0) & (e.z == 0)
                if kind == "neur":
                    ok &= (e.z == 0) & (e.w == 0)
                score = e.delay if kind in ["aei", "neur"] else e.cost
                if kind == "lyapunov":
                    score = 5 * e.cost + queue * (e.energy - 0.5)
                a = int(np.argmin(np.where(ok, score, np.inf))) if ok.any() else None
            if a is None:
                e.mask[:] = False
            choices = int(m.sum())
            (ns, nm), r, row = e.step(a)
            row["eligible"] = choices
            row["uploaded"] = a is not None and int(a) != 0
            row["action"] = None if a is None else e.actions[a].tolist()
            if row["uploaded"]:
                for metric in ("leakage", "ssim"):
                    scores = prof[e.b[a]].get(metric)
                    if scores is not None:
                        row[metric] = float(scores[e.z[a]])
            if train:
                agent.update(s / scale, a, r, ns / scale, nm, k == eds * steps - 1)
            queue = max(0, queue + (row["energy"] or 0) - 0.5)
            s, m = ns, nm
            log.append(row)
        completed = [x for x in log if x["completed"]]
        mean = lambda key: (
            float(np.mean([x[key] for x in completed])) if completed else None
        )
        delay = mean("delay")
        sent = [x for x in log if x["uploaded"]]

        def conditional(key):
            if not sent or not all(key in x for x in sent):
                return None
            return float(np.mean([x[key] for x in sent]))

        return dict(
            transmitted=len(sent),
            leakage=conditional("leakage"),
            ssim=conditional("ssim"),
            avg_eligible=float(np.mean([x["eligible"] for x in log])),
            energy_j=mean("energy"),
            dropped=len(log) - len(completed),
            actions=log if log_actions and not train else None,
            aid_s=delay,
            atc_per_slot=sum(x["cost"] for x in log) / steps,
            tcr=len(completed) / len(log),
            tp=len(completed) / steps,
            pld=mean("pld"),
            speedup=prof[-1]["local_s"] / delay if delay else None,
        )

    history = []
    if agent:
        for ep in range(episodes):
            history.append(-roll(e, max(0.01, 0.995**ep), True)["atc_per_slot"])
        if save:
            t.save(
                (agent.pi if isinstance(agent, Actor) else agent.net).state_dict(), save
            )
    trials = []
    if oracle_trials:
        from experiments import oracle

        for j in range(oracle_trials):
            sample = env(seed + 20000 + j)
            best = oracle(sample)
            actual = roll(sample, 0.01, False, 1, False)
            if not np.isfinite(best) or best <= 0 or actual["dropped"]:
                trials.append(dict(instance=j, valid=False))
                continue
            c = actual["atc_per_slot"]
            if c + 1e-7 < best:
                raise ArithmeticError("oracle violated")
            trials.append(
                dict(
                    instance=j,
                    valid=True,
                    optimal=best,
                    saper=c,
                    ratio=best / c,
                    gap=c / best - 1,
                )
            )
    return dict(
        oracle_trials=trials,
        partition=partition,
        protection=protection,
        method=kind,
        require_coverage=require_coverage,
        seed=seed,
        profiles=profiles or "synthetic",
        training_rewards=history,
        evaluation=roll(
            env(seed + 10000), 0.01 if kind in ["sa", "saper"] else 0, False
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--kind",
        choices="saper sa per d3qn sac ppo ali aei neur lyapunov greedy".split(),
        default="saper",
    )
    for k, v in dict(
        eds=10,
        rsus=2,
        seed=7,
        episodes=2,
        slots=10,
        bandwidth=30.0,
        phi=0.5,
        batch=128,
        lr=0.001,
        alpha=0.6,
    ).items():
        p.add_argument("--" + k, type=type(v), default=v)
    for k in ["profiles", "trace", "save"]:
        p.add_argument("--" + k)
    p.add_argument(
        "--allow-offline-local", action="store_false", dest="require_coverage"
    )
    p.add_argument("--norm", action="store_true")
    print(json.dumps(run(**vars(p.parse_args()))))
