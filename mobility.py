"""Generate a synthetic SUMO trace. For an existing SUMO run, call read_fcd."""

import numpy as np
from pathlib import Path
import subprocess, xml.etree.ElementTree as ET, tempfile


def read_fcd(path, ids, slots):
    rows = []
    for step in ET.parse(path).iter("timestep"):
        xy = {
            v.get("id"): [float(v.get("x")), float(v.get("y"))]
            for v in step.iter("vehicle")
        }
        if set(ids) <= xy.keys():
            rows.append([xy[i] for i in ids])
        else:
            rows = []
        if len(rows) >= slots + 2:
            return np.array(rows)
    raise ValueError("Not enough contiguous frames with the requested vehicles")


def make(eds=10, slots=10):
    with tempfile.TemporaryDirectory() as tmp:

        def call(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        call(
            "netgenerate",
            "--grid",
            "--grid.number",
            "3",
            "--grid.length",
            "500",
            "--offset.x",
            "2000",
            "--offset.y",
            "2250",
            "-o",
            "net.xml",
        )
        loop = "A0B0 B0C0 C0C1 C1C2 C2B2 B2A2 A2A1 A1A0 "
        ids = [str(i) for i in range(eds)]
        Path(tmp, "r.xml").write_text(
            '<routes><route id="r" edges="'
            + loop * (2 + slots // 100)
            + '"/>'
            + "".join(f'<vehicle id="{i}" depart="{i}" route="r"/>' for i in ids)
            + "</routes>"
        )
        call(
            "sumo",
            "-n",
            "net.xml",
            "-r",
            "r.xml",
            "--fcd-output",
            "f.xml",
            "--no-step-log",
            "--seed",
            "7",
            "--end",
            str(slots + eds * 6 + 10),
        )
        return read_fcd(Path(tmp, "f.xml"), ids, slots)


if __name__ == "__main__":
    np.save("trace.npy", make())
