import argparse, time, json, platform
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse
import torch
import numpy as np
from privacy import conv
from vision import stages


def energy(times, power_w):
    if (
        len(times) < 2
        or np.any(np.diff(times) < 0)
        or not np.isfinite(power_w).all()
        or min(power_w) < 0
    ):
        raise ValueError("invalid trace")
    return float(np.sum(np.diff(times) * (np.asarray(power_w[1:]) + power_w[:-1]) / 2))


def measure(op, rail, count):
    def watts():
        return float(Path(rail).read_text().strip()) / 1e6 if rail else None

    times = [time.perf_counter()]
    power = [watts()]
    latency = []
    for _ in range(count):
        start = time.perf_counter()
        op()
        latency.append(time.perf_counter() - start)
        power.append(watts())
        times.append(time.perf_counter())
    return dict(
        median_s=float(np.median(latency)),
        p95_s=float(np.percentile(latency, 95)),
        mean_j=energy(times, power) / count if rail else None,
        n=count,
        rail=rail,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rail", help="Linux power sensor in microwatts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--platform", default=platform.machine())
    p.add_argument("--generator")
    p.add_argument("--model", default="tiny")
    p.add_argument("--split", type=int, default=2)
    p.add_argument(
        "--url", help="HTTPS model file. Stream into memory and discard each chunk."
    )
    p.add_argument("--count", type=int, default=30)
    a = p.parse_args()
    if a.count < 1:
        raise ValueError("count")
    torch.manual_seed(7)
    torch.set_num_threads(2)
    m, n = stages(a.model)
    m = m.eval().to(a.device)
    if not 0 < a.split < len(m):
        raise ValueError("split")
    with torch.inference_mode():
        x = m[: a.split](torch.randn(1, 3, n, n, device=a.device))
        if x.ndim != 4:
            raise ValueError("spatial IR required")
        c = x.shape[1]
        g = conv(c + 1, c).eval().to(a.device)
        if a.generator:
            g.load_state_dict(
                torch.load(a.generator, map_location=a.device, weights_only=True)
            )

        def forward():
            y = x + g(torch.cat((x, 0.15 * torch.randn_like(x[:, :1])), 1))
            if y.is_cuda:
                torch.cuda.synchronize()

        for _ in range(5):
            forward()
        result = dict(
            platform=a.platform,
            device=a.device,
            model=a.model,
            split=a.split,
            trained_weights=bool(a.generator),
            generator=measure(forward, a.rail, a.count),
        )
        if a.url:
            if urlparse(a.url).scheme != "https":
                raise ValueError("HTTPS required")

            def download():
                with urlopen(a.url, timeout=30) as r:
                    total = 0
                    while chunk := r.read(1024 * 128):
                        total += len(chunk)
                    result["bytes"] = total

            result["download"] = measure(download, a.rail, 1)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
