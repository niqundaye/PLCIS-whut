"""Algorithm 2 reconstruction. A fixed split-specific pair of generators."""

import argparse, json, torch as t, numpy as np
from torch import nn
from torch.nn import functional as F
from skimage import data
from skimage.metrics import structural_similarity
from vision import stages


def images(n, folder=None):
    from torchvision import datasets, transforms as T

    if folder:
        d = datasets.ImageFolder(folder, T.Compose([T.Resize((n, n)), T.ToTensor()]))
        return t.stack([d[i][0] for i in range(min(len(d), 128))])
    x = np.stack(
        [
            getattr(data, k)()[:384, :384, :3]
            for k in ["astronaut", "coffee", "chelsea", "rocket"]
            if k != "chelsea"
        ]
    )
    return F.interpolate(
        t.tensor(x).permute(0, 3, 1, 2).float() / 255, size=(n, n), mode="bilinear"
    )


def kl(p, q):
    return (
        (
            p.double().softmax(-1)
            * (p.double().log_softmax(-1) - q.double().log_softmax(-1))
        )
        .sum(-1)
        .mean()
        .clamp_min(0)
    )


def conv(c, out):
    return nn.Sequential(
        nn.Conv2d(c, 16, 3, padding=1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(16, out, 3, padding=1),
    )


def fit(x, tail, epochs, adaptive):
    c = x.size(1)
    g, h = conv(c + 1, c), conv(c, c)
    da, db = conv(c, 1), conv(c, 1)
    opt = lambda a, b: t.optim.Adam([*a.parameters(), *b.parameters()], lr=0.0002)
    go, do = opt(g, h), opt(da, db)

    def protect(x, sigma):
        return x + g(t.cat([x, t.randn_like(x[:, :1]) * sigma], 1))

    for k in range(epochs):
        sigma = 0.05 * (1 + k % 5) if adaptive else 0.0
        y = x[t.randperm(len(x))] + 0.2 * t.randn_like(x)
        b, a = protect(x, sigma), h(y)
        do.zero_grad()
        loss = sum(
            ((d(real) - 1) ** 2 + d(fake.detach()) ** 2).mean()
            for d, real, fake in [(da, x, a), (db, y, b)]
        )
        loss.backward()
        do.step()
        go.zero_grad()
        adv = ((da(a) - 1) ** 2 + (db(b) - 1) ** 2).mean()
        cyc = F.l1_loss(h(b), x) + F.l1_loss(protect(a, sigma), y)
        sem = kl(tail(x), tail(b)) if adaptive else 0.0
        (adv + 10 * cyc + sem).backward()
        go.step()
    return g, protect


def attack(z, truth, n, steps, enc, metric):
    c = z.size(1)
    net = nn.Sequential(
        nn.Conv2d(c, 16, 3, 2, 1) if enc else nn.Conv2d(c, 16, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(16, 3, 4, 2, 1),
        nn.Upsample(size=truth.shape[-2:], mode="bilinear"),
        nn.Sigmoid(),
    )
    opt = t.optim.Adam(net.parameters(), lr=0.003)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(net(z[:n]), truth[:n]).backward()
        opt.step()
    y = net(z[n + 1 :]).detach()
    x = truth[n + 1 :]
    return dict(
        psnr=float(
            (-10 * (x - y).square().mean((1, 2, 3)).clamp_min(1e-12).log10()).mean()
        ),
        ssim=float(
            np.mean(
                [
                    structural_similarity(
                        a.numpy(), b.numpy(), channel_axis=0, data_range=1
                    )
                    for a, b in zip(x, y)
                ]
            )
        ),
        lpips=float(metric(x * 2 - 1, y * 2 - 1).detach().mean()) if metric else None,
    )


def main(
    model="tiny",
    split=2,
    epochs=3,
    folder=None,
    lpips=False,
    save=None,
    checkpoint=None,
    manifest=None,
):
    t.manual_seed(7)
    t.set_num_threads(2)
    net, size = stages(model, model != "tiny" and not checkpoint, checkpoint)
    net.eval().requires_grad_(False)
    for layer in net.modules():
        if hasattr(layer, "inplace"):
            layer.inplace = False
    labels = None
    if manifest:
        from datasets import read

        x, labels, n = read(manifest, size)
    else:
        x = images(size, folder)
    assert len(x) >= 3 and 0 < split < len(net)
    raw = (x - t.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / t.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    if model == "inception_v3":
        raw = (x - 0.5) / 0.5
    if model == "yolov2":
        raw = x
    ir = net[:split](raw)
    if ir.ndim != 4:
        raise ValueError("IR generator needs a spatial tensor")
    tail = lambda z: net[split:](z).flatten(1)
    logits = net(raw).flatten(1)
    if labels is None:
        n = max(1, int(len(x) * 0.6))
    elif model != "yolov2" and (labels.min() < 0 or labels.max() >= logits.shape[1]):
        raise ValueError("Labels must index the actual task head")
    if labels is not None and not set(labels[n + 1 :].tolist()) <= set(
        labels[:n].tolist()
    ):
        raise ValueError(
            "Closed-set attack requires training examples for test classes"
        )
    v = slice(n, n + 1)
    base = float(kl(logits[v], tail(ir[v])))
    metric = None
    if lpips:
        from lpips import LPIPS
        import hashlib, inspect
        from pathlib import Path

        # Only allow the pinned, packaged lpips 0.1.4 calibration file in legacy format.
        path = Path(inspect.getfile(LPIPS)).parent / "weights/v0.1/squeeze.pth"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76"
        ):
            raise ValueError("unexpected LPIPS calibration file")
        metric = LPIPS(net="squeeze", pretrained=False, verbose=False).eval()
        weights = t.load(path, map_location="cpu", weights_only=False)
        if not set(weights) <= set(metric.state_dict()):
            raise ValueError("invalid LPIPS weights")
        metric.load_state_dict(weights, strict=False)
    std = fit(ir[:n], tail, epochs, False)[1]
    g, an = fit(ir[:n], tail, epochs, True)
    if save:
        t.save(g.state_dict(), save)
    flat = ir.flatten(1)
    clipped = (flat / flat.norm(dim=1, keepdim=True).clamp_min(1)).view_as(ir)
    modes = {
        "raw": ir,
        "gaussian": ir + 0.1 * t.randn_like(ir),
        "clipped_noise": clipped + 0.1 * t.randn_like(ir),
        "cycle": std(ir, 0),
    }
    modes.update({f"an_{i}": an(ir, i * 0.05) for i in range(1, 6)})
    results = {}
    for name, z in modes.items():
        z = z.detach()
        score = float(kl(logits[v], tail(z[v])))
        task = pl = None
        if labels is not None:
            if model != "yolov2":
                task = float(
                    (tail(z[n + 1 :]).argmax(1) == labels[n + 1 :]).float().mean()
                )
            features = F.adaptive_avg_pool2d(z, (2, 2)).flatten(1)
            ids = labels[:n].unique()
            centers = t.stack([features[:n][labels[:n] == i].mean(0) for i in ids])
            predicted = ids[t.cdist(features[n + 1 :], centers).argmin(1)]
            pl = float((predicted == labels[n + 1 :]).float().mean())
        results[name] = dict(
            task_top1=task,
            leakage=pl,
            kl=score,
            change=score - base,
            pld_if_dfc_zero=max(0, -score),
            deconv=attack(z, x, n, epochs, False, metric),
            encoder_decoder=attack(z, x, n, epochs, True, metric),
        )
    return dict(
        model=model,
        split=split,
        train=n,
        val=1,
        test=len(x) - n - 1,
        unprotected_kl=base,
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tiny")
    p.add_argument("--folder")
    p.add_argument("--manifest")
    p.add_argument("--save")
    p.add_argument("--checkpoint")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--split", type=int, default=2)
    import sys, contextlib

    with contextlib.redirect_stdout(sys.stderr):
        result = main(**vars(p.parse_args()))
    print(json.dumps(result))
