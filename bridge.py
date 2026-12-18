"""Join split profiles, using explicit per-cut references. No automatic calibration."""

from metrics import cost
import json, sys


def join(rows):
    for r in rows:
        r["pld"] = cost(r["dfc"], r["kl_an"]).tolist()
        if len(r["pld"]) != 5:
            raise ValueError("need five noise levels")
        if set(r["local"]) & set(r["remote"]):
            raise ValueError("overlap")
    if rows[-1]["remote"] or rows[0]["local"]:
        raise ValueError("missing endpoint")
    if not any(max(r["pld"]) > 0 for r in rows[:-1]):
        print(
            "WARNING: PLD is identically zero. Check KL reference and IR readout.",
            file=sys.stderr,
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(join(json.load(open(sys.argv[1]))), indent=2))
