"""
score_scene.py -- how well did the doorbell do on the day at the door?

    python python/score_scene.py json/run_07.json                 # a board run or a twin run
    python python/score_scene.py json/run_07.json --truth json/scene_07_truth.json

A detection counts as right if it has the right label and comes at most 0.5 s before or
2.5 s after the true moment (the doorbell needs time to hear the whole word or gesture).
Each true event can be matched only once.

Rates "per hour" are per hour of STREAMED time: a 5-minute scene counts as 1/12 of an hour,
so one false wake-up in a scene is 12 per hour. With 30 to 50 actions in a scene, one action
more or less moves recall by 2 to 3 points: compare runs on the same day, and look at the lists.
An invalid run (play_scene.py marked it) is not scored.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from project_paths import JSON_DIR

EARLY, LATE = 0.5, 2.5


def match(found, truth, key):
    """Greedy in time order. Returns (pairs, missed, false)."""
    used, pairs, false = set(), [], []
    for f in sorted(found, key=lambda e: e["t"]):
        best = None
        for i, t in enumerate(truth):
            if i in used or t[key] != f[key]: continue
            d = f["t"] - t["t"]
            if -EARLY <= d <= LATE and (best is None or abs(d) < abs(f["t"] - truth[best]["t"])): best = i
        if best is None: false.append(f)
        else: used.add(best); pairs.append((truth[best], f))
    missed = [t for i, t in enumerate(truth) if i not in used]
    return pairs, missed, false


def score(run, truth):
    out = {}
    for kind in ("word", "gesture"):
        tr = [e for e in truth["events"] if e["kind"] == kind]
        fd = [e for e in run["events"] if e["kind"] == kind]
        pairs, missed, false = match(fd, tr, "label")
        lat = [f["t"] - t["t"] for t, f in pairs]
        out[kind] = dict(true=len(tr), found=len(fd), correct=len(pairs), missed=len(missed), false=len(false),
                         recall=round(len(pairs) / max(len(tr), 1), 3), precision=round(len(pairs) / max(len(fd), 1), 3),
                         latency_avg_s=round(float(np.mean(lat)), 3) if lat else None,
                         missed_list=[(m["t"], m["label"]) for m in missed], false_list=[(f["t"], f["label"]) for f in false])
    pairs, missed, false = match(run["actions"], truth["actions"], "action")
    lat = [f["t"] - t["t"] for t, f in pairs]
    per = {}
    for a in sorted(set(x["action"] for x in truth["actions"] + run["actions"])):
        per[a] = dict(true=sum(x["action"] == a for x in truth["actions"]), correct=sum(t["action"] == a for t, _ in pairs),
                      false=sum(f["action"] == a for f in false))
    out["actions"] = dict(true=len(truth["actions"]), taken=len(run["actions"]), correct=len(pairs), missed=len(missed),
                          false=len(false), recall=round(len(pairs) / max(len(truth["actions"]), 1), 3),
                          precision=round(len(pairs) / max(len(run["actions"]), 1), 3),
                          latency_avg_s=round(float(np.mean(lat)), 3) if lat else None, per_action=per,
                          missed_list=[(m["t"], m["action"]) for m in missed], false_list=[(f["t"], f["action"]) for f in false])
    hours = truth["seconds"] / 3600
    out["false_wakes_per_hour"] = round(per.get("visitor", {}).get("false", 0) / hours, 1)
    return out


def show(s):
    for kind in ("word", "gesture"):
        k = s[kind]
        print(f"{kind:8s} recall {k['recall']:.2f} ({k['correct']}/{k['true']})  precision {k['precision']:.2f}  "
              f"missed {k['missed']}  false {k['false']}  avg delay {k['latency_avg_s']} s")
    a = s["actions"]
    print(f"ACTIONS  recall {a['recall']:.2f} ({a['correct']}/{a['true']})  precision {a['precision']:.2f}  "
          f"missed {a['missed']}  wrong/extra {a['false']}  avg delay {a['latency_avg_s']} s  "
          f"false wake-ups per streamed hour {s['false_wakes_per_hour']}")
    for name, v in a["per_action"].items():
        print(f"   {name:8s} {v['correct']}/{v['true']} correct, {v['false']} false")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--truth")
    a = ap.parse_args()
    run_path = Path(a.run)
    run = json.load(open(run_path))
    if run.get("valid") is False:
        raise SystemExit("this run is marked INVALID (something was lost on the way): run it again. Problems: "
                         + "; ".join(run.get("problems", [])))
    from door_scene import scene_name
    truth_path = a.truth or JSON_DIR / f"{scene_name(run['team'], run.get('day', 1))}_truth.json"
    truth = json.load(open(truth_path))
    s = score(run, truth)
    show(s)
    score_path = run_path.with_name(f"{run_path.stem}_score.json")
    json.dump(s, open(score_path, "w"), indent=1)


if __name__ == "__main__":
    main()
