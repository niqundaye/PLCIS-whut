"""Alternative profiles for matched ablations."""

from copy import deepcopy


def substitute(rows, partition="dabp", protection="an", synthetic=False):
    rows = deepcopy(rows)
    if partition == "prefix":
        rows = [r for r in rows if r["local"] == list(range(len(r["local"])))]
    if protection == "cycle":
        for r in rows[:-1]:
            if "cycle" in r:
                if not {"pld", "generator_s"} <= set(r["cycle"]):
                    raise ValueError("Cycle requires its own scores and timing")
                for key in ["leakage", "ssim"]:
                    r.pop(key, None)
                r.update(r["cycle"])
            elif synthetic:
                # Deliberately neutral constant profile for testing the switch.
                r["pld"] = [r["pld"][0]] * 5
                for key in ["leakage", "ssim"]:
                    r.pop(key, None)
            else:
                raise ValueError("Please supply independently measured cycle profiles")
    if not rows or rows[0]["local"] or rows[-1]["remote"]:
        raise ValueError("Invalid endpoint profile")
    for r in rows:
        if len(r["pld"]) != 5:
            raise ValueError("expected 5 PLD scores")
    return rows
