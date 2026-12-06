"""Drive FFXIV Lumina through its debug bridge (Debug builds: FFXIVLumina/Bridge/DebugBridge.cs, 127.0.0.1:47998).

python tools/lumina.py help
python tools/lumina.py cmd water on               any /lumina command; prints its chat text
python tools/lumina.py features                   features, on/off and state
python tools/lumina.py feature ID [on|off]        one feature's state and debug values (and switch it)
python tools/lumina.py setting FEATURE [NAME=value ...]   a feature's non-shader settings (mode, preset, ...)
python tools/lumina.py gameconfig NAME [VALUE]    read or set a game system option (e.g. ReflectionType_DX11)
python tools/lumina.py master [on|off]            Lumina's master switch (off = the game's own rendering)
python tools/lumina.py perf [off]                 GPU ms per main-view stage and feature range
python tools/lumina.py window [open|close]        the Lumina window (then: shot ui)
python tools/lumina.py env [WEATHER [SECONDS]]    the environment this frame (weather, wind); WEATHER switches it for testing
python tools/lumina.py tunables [FILTER]          tunables of every feature (name, value, default, range)
python tools/lumina.py set NAME=value ...         tunables of any feature, e.g. set BLOOM_STRENGTH=0.05
python tools/lumina.py reset FEATURE|all          tunables back to their defaults (one feature, or every feature's)
python tools/lumina.py dump                       /lumina dump, waits for the files
python tools/lumina.py shot [ui]                  screenshot to the plugin's dumps/screens folder; prints the path
python tools/lumina.py bgobjects [RADIUS [NEAR]]  BG objects around the camera and what the env cube's static filter does with each
python tools/lumina.py cubefaces [WHAT]           the env cube's six faces as a PNG (radiance, albedo, normal, distance, visibility); prints the path
python tools/lumina.py cost FEATURE...            GPU/CPU cost of each feature (or 'master'): baseline, switched, baseline
                                                  again, each after the frame settles; flags camera moves and drift.
                                                  LUMINA_VIEW_LOCK=<dir> takes that lock around each feature (aborts if held)
"""
import statistics
import time
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("LUMINA_BRIDGE", "http://127.0.0.1:47998")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def get(route, params=None, timeout=60):
    query = urllib.parse.urlencode(params or [])
    try:
        with urllib.request.urlopen(BASE + route + ("?" + query if query else ""), timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        try:
            return json.loads(error.read())
        except ValueError:
            return {"error": f"HTTP {error.code}"}
    except (urllib.error.URLError, OSError, ValueError) as error:
        return {"error": f"{error} (is the game running a Debug build of Lumina?)"}


TOTAL = "main view total"


def settled_perf(timeout=20.0):
    """Perf ranges once the frame has settled: blocks of 3 readings ~0.35 s apart until the last 3 block medians of
    the main view total agree within 1.5 %; returns (median of the last block's readings per range, settled?)."""
    blocks, end = [], time.time() + timeout
    while True:
        block = {}
        for _ in range(3):
            for r in get("/perf").get("ms", []):
                block.setdefault(r["Name"], []).append(r["Ms"])
            time.sleep(0.35)
        blocks.append({k: statistics.median(v) for k, v in block.items()})
        last = [b.get(TOTAL, 0) for b in blocks[-3:]]
        if len(last) == 3 and min(last) > 0 and max(last) / min(last) <= 1.015:
            return blocks[-1], True
        if time.time() > end:
            return blocks[-1], False


def camera():
    """(position, forward) of the main camera, from /bgobjects (a tiny radius: its object list is not wanted)."""
    r = get("/bgobjects", {"radius": "0.1", "near": "0.1"})
    vec = lambda s: tuple(float(x.replace(",", ".")) for x in s.split())
    try:
        return vec(r["centre"]), vec(r["forward"])
    except (KeyError, ValueError):
        return None


def moved(a, b):
    if a is None or b is None:
        return True
    return max(abs(x - y) for x, y in zip(a[0], b[0])) > 0.05 or max(abs(x - y) for x, y in zip(a[1], b[1])) > 0.002


def switch(feature, on):
    if feature == "master":
        get("/master", {"on": "1" if on else "0"})
    else:
        get("/feature", {"id": feature, "on": "1" if on else "0"})


def cost(features):
    lock = os.environ.get("LUMINA_VIEW_LOCK")
    get("/perf", {"on": "1"})
    for feature in features:
        if lock:
            try:
                os.mkdir(lock)
            except FileExistsError:
                print(f"{feature}: view lock {lock} is held, aborting")
                return 1
        try:
            on = True if feature == "master" else get("/feature", {"id": feature}).get("on")
            cam0 = camera()
            base, ok0 = settled_perf()
            switch(feature, not on)
            other, ok1 = settled_perf()
            switch(feature, on)
            base2, ok2 = settled_perf()
            cam1 = camera()
        finally:
            if lock:
                os.rmdir(lock)
        drift = abs(base.get(TOTAL, 0) - base2.get(TOTAL, 0)) / max(base.get(TOTAL, 1e-9), 1e-9)
        flags = [f for f, bad in (("CAMERA MOVED", moved(cam0, cam1)), (f"DRIFT {drift:.1%}", drift > 0.015),
                                  ("NOT SETTLED", not (ok0 and ok1 and ok2))) if bad]
        names = [k for k in base if k in other and k in base2]
        mean = {k: (base[k] + base2[k]) / 2 for k in names}
        sign = 1 if on else -1   # cost of the feature being on
        delta = {k: sign * (mean[k] - other[k]) for k in names}
        with_, without = (mean, other) if on else (other, mean)
        print(f"{feature:<11} {with_.get(TOTAL, 0):6.3f} ms with, {without.get(TOTAL, 0):6.3f} without: "
              f"{delta.get(TOTAL, 0):+.3f} ms  {' '.join(flags) or 'ok'}")
        for k in sorted(names, key=lambda k: -abs(delta[k])):
            if k != TOTAL and abs(delta[k]) >= 0.005:
                print(f"    {delta[k]:+.3f}  {k}")
    return 0


def main(argv):
    if not argv or argv[0] == "help":
        print(__doc__)
        print(json.dumps(get("/help"), indent=2))
        return 0
    verb, rest = argv[0], argv[1:]
    if verb == "cmd":
        result = get("/command", {"text": " ".join(rest)})
        print(result.get("text", result))
    elif verb == "features":
        result = get("/features")
        if isinstance(result, dict):
            print(result)
            return 1
        for f in result:
            print(f"{f['id']:<8} {'on ' if f['on'] else 'off'}  {f['status']}")
    elif verb == "feature" and rest:
        params = {"id": rest[0]}
        if len(rest) > 1:
            params["on"] = "1" if rest[1] == "on" else "0"
        print(json.dumps(get("/feature", params), indent=2))
    elif verb == "setting" and rest:
        pairs = [("feature", rest[0])] + [tuple(arg.split("=", 1)) for arg in rest[1:]]
        print(json.dumps(get("/setting", pairs), indent=2))
    elif verb == "master":
        print(json.dumps(get("/master", {"on": "1" if rest[0] == "on" else "0"} if rest else None), indent=2))
    elif verb == "perf":
        result = get("/perf", {"on": "0"} if rest and rest[0] == "off" else None)
        if "ms" not in result:
            print(result)
            return 1
        if not result["ms"]:
            print("no readings yet:", result.get("counters"))
        print(f"lumina {'on' if result['lumina'] else 'off'}: {', '.join(result['features']) or '-'}")
        for r in result["ms"]:
            print(f"  {r['Ms']:7.3f} ms  {r['Name']}")
    elif verb == "window":
        print(json.dumps(get("/window", {"open": "0" if rest and rest[0] == "close" else "1"})))
    elif verb == "gameconfig" and rest:
        params = {"name": rest[0]}
        if len(rest) > 1:
            params["value"] = rest[1]
        print(json.dumps(get("/gameconfig", params), indent=2))
    elif verb == "env":
        params = {}
        if rest:
            params["weather"] = rest[0]
            params["transition"] = rest[1] if len(rest) > 1 else "5"
        print(json.dumps(get("/env", params), indent=2))
    elif verb == "tunables":
        result = get("/tunables")
        if isinstance(result, dict):
            print(result)
            return 1
        for t in result:
            if rest and rest[0].lower() not in (t["Feature"] + " " + t["Name"] + " " + t["Section"]).lower():
                continue
            mark = "*" if t["value"] != t["default"] else " "
            print(f"{mark} {t['Feature']:<6} {t['Section']:<22} {t['Name']:<22} {t['value']:<10g} default {t['default']:<8g} "
                  f"[{t['Min']:g}, {t['Max']:g}]  {t['Help']}")
    elif verb == "set":
        pairs = [tuple(arg.split("=", 1)) for arg in rest]
        if any(len(p) != 2 for p in pairs):
            print("use NAME=value")
            return 1
        print(json.dumps(get("/set", pairs), indent=2))
    elif verb == "reset":
        # every feature's saved values only by name ("reset all"); a bare "reset" is refused by the bridge
        query = {"all": "1"} if rest and rest[0] == "all" else {"feature": rest[0]} if rest else None
        print(json.dumps(get("/reset", query), indent=2))
    elif verb == "dump":
        print(json.dumps(get("/dump"), indent=2))
    elif verb == "shot":
        result = get("/screenshot", {"ui": "1" if rest and rest[0] == "ui" else "0"})
        print(result.get("path", result))
    elif verb == "bgobjects":
        params = {"radius": rest[0] if rest else "60", "near": rest[1] if len(rest) > 1 else "25"}
        print(json.dumps(get("/bgobjects", params), indent=1))
    elif verb == "cubefaces":
        result = get("/cubefaces", {"what": rest[0] if rest else "radiance"})
        print(result.get("path", result))
    elif verb == "cost" and rest:
        return cost(rest)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
