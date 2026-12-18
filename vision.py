"""Public backbones, split validation and inference-only latency measurements."""

import torch as t
from torch import nn
from torchvision import models
import time, argparse, json
from statistics import median


class YOLOv2(nn.Module):
    """Raw COCO head. Load an architecture-matched state_dict separately."""

    def __init__(self, nclass=80):
        super().__init__()
        c = 3

        def conv(out, k=3):
            nonlocal c
            m = nn.Sequential(
                nn.Conv2d(c, out, k, padding=k // 2, bias=False),
                nn.BatchNorm2d(out),
                nn.LeakyReLU(0.1),
            )
            c = out
            return m

        pool = nn.MaxPool2d(2)
        self.front = nn.Sequential(
            conv(32),
            pool,
            conv(64),
            pool,
            conv(128),
            conv(64, 1),
            conv(128),
            pool,
            conv(256),
            conv(128, 1),
            conv(256),
            pool,
            conv(512),
            conv(256, 1),
            conv(512),
            conv(256, 1),
            conv(512),
        )
        self.deep = nn.Sequential(
            pool,
            conv(1024),
            conv(512, 1),
            conv(1024),
            conv(512, 1),
            conv(1024),
            conv(1024),
            conv(1024),
        )
        c = 512
        self.route = nn.Sequential(conv(64, 1), nn.PixelUnshuffle(2))
        c = 1280
        self.head = nn.Sequential(conv(1024), nn.Conv2d(1024, 5 * (nclass + 5), 1))

    def forward(self, x):
        return self.head(t.cat([self.route(x), self.deep(x)], 1))


class Tokens(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.patch = m.conv_proj
        self.cls = m.class_token
        self.pos = m.encoder.pos_embedding

    def forward(self, x):
        return (
            t.cat(
                [
                    self.cls.expand(x.shape[0], -1, -1),
                    self.patch(x).flatten(2).transpose(1, 2),
                ],
                1,
            )
            + self.pos
        )


class CLS(nn.Module):
    def forward(self, x):
        return x[:, 0]


def stages(name, weights=False, checkpoint=None):
    if name == "tiny":
        return (
            nn.Sequential(
                nn.Conv2d(3, 8, 3, 2, 1),
                nn.ReLU(),
                nn.Conv2d(8, 12, 3, 2, 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(12, 4),
            ),
            32,
        )
    if name == "yolov2":
        if weights and not checkpoint:
            raise ValueError("supply converted YOLOv2 state_dict")
        model = YOLOv2()
        if checkpoint:
            model.load_state_dict(
                t.load(checkpoint, weights_only=True, map_location="cpu")
            )
        front = model.front
        del model.front
        return nn.Sequential(*front, model), 416
    model = models.get_model(
        name,
        weights="DEFAULT" if weights else None,
        **({"init_weights": False} if name == "inception_v3" else {})
    )
    if checkpoint:
        model.load_state_dict(t.load(checkpoint, weights_only=True, map_location="cpu"))
    if name == "vit_l_16":
        return (
            nn.Sequential(
                Tokens(model),
                *model.encoder.layers,
                model.encoder.ln,
                CLS(),
                model.heads
            ),
            224,
        )
    if name == "inception_v3":
        names = "Conv2d_1a_3x3 Conv2d_2a_3x3 Conv2d_2b_3x3 maxpool1 Conv2d_3b_1x1 Conv2d_4a_3x3 maxpool2 Mixed_5b Mixed_5c Mixed_5d Mixed_6a Mixed_6b Mixed_6c Mixed_6d Mixed_6e Mixed_7a Mixed_7b Mixed_7c avgpool".split()
        return (
            nn.Sequential(*(getattr(model, k) for k in names), nn.Flatten(), model.fc),
            299,
        )
    return (
        nn.Sequential(*model.features, model.avgpool, nn.Flatten(), model.classifier),
        224,
    )


def timing(m, x):
    def sync():
        if x.is_cuda:
            t.cuda.synchronize()

    times = []
    with t.no_grad():
        for i in range(7):
            sync()
            start = time.perf_counter()
            y = m(x)
            sync()
            times.append(time.perf_counter() - start)
    return median(times[2:]), y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tiny")
    p.add_argument("--weights", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cpu")
    opt = p.parse_args()
    t.manual_seed(7)
    t.set_num_threads(2)
    m, n = stages(opt.model, opt.weights, opt.checkpoint)
    m = m.eval().to(opt.device)
    for layer in m.modules():
        if hasattr(layer, "inplace"):
            layer.inplace = False
    x = t.randn(1, 3, n, n, device=opt.device)
    raw = m(x).detach()
    results = []
    for i in range(1, len(m)):
        lead, ir = timing(m[:i], x)
        tail, result = timing(m[i:], ir.clone())
        t.testing.assert_close(result, raw)
        results.append(
            dict(
                split=i,
                prefix_s=lead,
                suffix_s=tail,
                mbit=ir.numel() * ir.element_size() * 8 / 1e6,
            )
        )
    print(
        json.dumps(
            dict(model=opt.model, device=opt.device, input="random", timings=results)
        )
    )
