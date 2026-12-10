"""Every result file carries the start time of its run before the extension
('guns/fullRes_20260723-153000.json'), so reruns accumulate instead of overwriting each other.
The report scripts read the most recent one."""
import glob
import json
import os


def latest_versioned(path):
    """The most recent stamped version of `path` ('guns/fullRes.json' -> the newest
    'guns/fullRes_<stamp>.json'), or None if there is none."""
    base, ext = os.path.splitext(path)
    candidates = sorted(glob.glob(base + '_*' + ext))
    return candidates[-1] if candidates else None


def load_latest(path):
    resolved = latest_versioned(path)
    if resolved is None:
        raise FileNotFoundError("no result " + os.path.splitext(path)[0] + "_<stamp>.json: run the experiment first")
    with open(resolved) as f:
        return json.load(f)
