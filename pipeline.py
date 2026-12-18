"""Connect Algorithm 1, public vision data, privacy profiles, and scheduling.
A deliberately degenerate same-tail KL experiment, not a privacy claim."""

import torch as t
import numpy as np
import networkx as nx
import json
from vision import stages, timing
from privacy import fit, images, kl
from partition import dabp
from bridge import join
from run import run


def pipeline():
    t.set_num_threads(2)
    t.manual_seed(7)
    model = "mobilenet_v3_large"
    m, n = stages(model, True)
    m.eval().requires_grad_(False)
    for l in m.modules():
        if hasattr(l, "inplace"):
            l.inplace = False
    x = (images(n) - t.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    original = m(x)
    endpoints = [0, 3, 5, 8, 11, 14, 16, len(m)]
    cuts, q = dabp(nx.path_graph(len(endpoints) - 1, create_using=nx.DiGraph))
    ref = float(kl(original[1:2], m[-1:](m[:-1](x))[1:2]))
    for r in cuts:
        b = endpoints[len(r["local"])]
        local, ir = timing(m[:b], x[:1])
        remote, _ = timing(m[b:], ir)
        gen = 0.0
        scores = [0.0] * 5
        if b < len(m):
            h = m[:b](x)
            g, protect = fit(h[:1], m[b:], 3, True)
            with t.no_grad():
                gen, _ = timing(lambda a: protect(a, 0.15), ir)
                for j in range(5):
                    scores[j] = float(
                        kl(original[1:2], m[b:](protect(h[1:2], 0.05 * (j + 1))))
                    )
        r.update(
            local_s=local if b else 0.0,
            mbit=ir.numel() * ir.element_size() * 8 / 1e6 if b < len(m) else 0.0,
            generator_s=gen,
            remaining_gc=remote * 20 if b < len(m) else 0.0,
            dfc=ref,
            kl_an=scores,
        )
    path = "mobile_profiles.json"
    with open(path, "w") as f:
        json.dump(join(cuts), f, indent=2)
    result = run(profiles=path)
    result.update(
        caution="Public sample images, host CPU, assumed 20 GHz equivalent and simulated radio. No hardware reproduction.",
        qmax=q,
        dfc=ref,
    )
    return result


if __name__ == "__main__":
    import contextlib, sys

    with contextlib.redirect_stdout(sys.stderr):
        out = pipeline()
    print(json.dumps(out, indent=2))
