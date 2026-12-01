"""Rebuild the new sorting's data for the comparison viewer, in one command.

    python make_compare_data.py                              # from D:/temp/fd016_compare/alf_widesub3
    python make_compare_data.py --alf <ALF folder>           # e.g. the partial build
    python make_compare_data.py --no-refs                    # without the self-test references
    python make_compare_data.py --check-old <ALF folder>     # only: compare the old sorting's files
                                                             # with a production ALF (see below)

The ALF folder is what D:/Dropbox/projects/ks4test/build_alf.py writes (spikes.times,
spikes.clusters, units.npz, clusters.csv, build.json). Steps:
  1. prep_data.py --key new --out data_new: raw ticks.u32, rows.u16 (not in git), meta.json,
     sorting.json (Kilosort unit ids, which shanks are sorted);
  2. pack_data.py data_new: the packed parts the viewer loads (round trip checked exactly);
  3. checks: the old sorting's files are byte-identical to the live viewer's (SHA-256 below);
     both sortings list the same 28 shanks; every file under data/ and data_new/ is at most
     45,000,000 bytes (pack_data.py cuts parts at that size, below GitHub's 100 MB limit);
     data/sorting.json has one Kilosort id per row of the old sorting;
  4. make_refs.py --sorting new and --sorting both (refs/new/, refs/both/, not in git), unless
     --no-refs. If the units of the new sorting widen the shared depth frame (a unit outside
     0 to 2865 um), the old sorting's references (refs/) are remade too, since the viewer then
     draws the old sorting in the wider frame; and when refs/ has no references yet (a fresh
     clone: refs/ is not in git).
Then: open http://localhost:8771/?test=1 (python serve.py), and commit data_new/.

--check-old compares data/ (the live viewer's files, kept byte for byte) with a production ALF
built by build_alf.py: the same spikes and clusters, and how many spikes fall on another
30 kHz tick (times exactly on a half tick, rounded the other way after a 1e-11 s difference).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ALF = Path("D:/temp/fd016_compare/alf_widesub3")
PART_LIMIT = 45_000_000
# The live viewer's data files (github.com/SteinmetzLab/rasterViewer, main, 62dd284): the old
# sorting must stay exactly these. SHA-256 of the files as stored in git (JSON with LF line ends;
# a Windows checkout may have CRLF, which sha256() undoes).
LIVE_SHA256 = {
    "manifest.json": "d9c22b4744c0957cb154f0dbce78682d7d7002f3d2c15b3d5d516804f6066a1f",
    "meta.json": "9185db7b5ff7906fccb363e577b704f803927f822bac17c6439a33c41d7527e3",
    "spikes_ticks.gz.00": "1f3d2574088730e431fa737a6a6cb31a61f669bc5dd2c29bfcad9d9bd262950f",
    "spikes_rows.gz.00": "296ca8e8df6f7ab3f2bb873cdbc30407aead973e2c3e8d5f1ab12a10e4cd4f72",
    "spikes_rows.gz.01": "a650a22ee160a56fba91e7e0f000748743cc253f69dcb83567f517b75430f2b1",
    "spikes_rows.gz.02": "8e6807ebbb85349dfc1d9585747373238cf87d1cb1eca8517b965af859ab4a98",
    "rastermap.json": "19c94b995757d0fb61a4c47a9fb4c9d913ee94eb199b2b5e4dbd1e73303df3c6",
    "orderings.json": "6f19508b1d31598a9f4613ce0cde7d01646a0edb74a64de116019473a9116c30",
}


def sha256(path):
    data = Path(path).read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def run(*args):
    print("+ python " + " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=HERE, check=True)


def check_files():
    problems = []
    for name, want in LIVE_SHA256.items():
        got = sha256(HERE / "data" / name)
        if got != want:
            problems.append(f"data/{name} differs from the live viewer's file")
    old = json.load(open(HERE / "data" / "meta.json"))
    new = json.load(open(HERE / "data_new" / "meta.json"))
    if [(g["probe"], g["shank"]) for g in old["segments"]] != [(g["probe"], g["shank"]) for g in new["segments"]]:
        problems.append("the two sortings do not list the same shanks in the same order")
    if old["fs"] != new["fs"] or old["t_start"] != new["t_start"] or old["t_end"] != new["t_end"]:
        problems.append("the two sortings are not on the same clock and time range")
    so = json.load(open(HERE / "data" / "sorting.json"))
    if len(so["ks_id"]) != old["n_rows"]:
        problems.append("data/sorting.json does not match data/meta.json")
    for d in ["data", "data_new"]:
        for f in (HERE / d).iterdir():
            if f.name in ("ticks.u32", "rows.u16"):
                continue                       # not in git (.gitignore)
            if f.stat().st_size > PART_LIMIT:
                problems.append(f"{d}/{f.name} is {f.stat().st_size:,} bytes (limit 45,000,000, as pack_data.py cuts parts)")
    return problems


def check_old(alf):
    """data/ (the live viewer's files) against a production ALF from build_alf.py."""
    sys.path.insert(0, str(HERE))
    from pack_data import load_spikes
    ticks, rows = load_spikes(HERE / "data")
    meta = json.load(open(HERE / "data" / "meta.json"))
    st = np.load(Path(alf) / "spikes.times.npy")
    sc = np.load(Path(alf) / "spikes.clusters.npy")
    assert st.size == ticks.size, f"{st.size} spikes in the ALF, {ticks.size} in data/"
    cl = np.asarray(meta["rows"]["cluster"])[rows]          # each live spike's cluster
    a = np.lexsort((ticks, cl)); b = np.lexsort((st, sc))
    same_clusters = np.array_equal(cl[a], sc[b])
    t_alf = np.round(st[b] * 30000).astype(np.int64)
    d = t_alf - ticks[a].astype(np.int64)
    off = np.flatnonzero(d)
    frac = st[b][off] * 30000 - np.floor(st[b][off] * 30000)
    print(f"old sorting vs {alf}: {st.size:,} spikes; clusters the same: {same_clusters}; "
          f"{off.size:,} spikes ({100 * off.size / st.size:.4f}%) on a tick {sorted(set(d[off].tolist()))} away, "
          f"of which {int((np.abs(frac - 0.5) < 1e-6).sum()):,} lie on a half tick; "
          f"no spike further than {int(np.abs(d).max())} tick")
    return same_clusters and np.abs(d).max() <= 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alf", default=str(DEFAULT_ALF), help="ALF folder of the new sorting")
    ap.add_argument("--no-refs", action="store_true", help="skip the self-test references")
    ap.add_argument("--check-old", default=None, metavar="ALF", help="only compare data/ with a production ALF")
    a = ap.parse_args()
    if a.check_old:
        sys.exit(0 if check_old(a.check_old) else 1)
    alf = Path(a.alf)
    if not (alf / "build.json").exists():
        sys.exit(f"{alf}: no build.json (an ALF folder from build_alf.py is needed)")
    build = json.load(open(alf / "build.json"))
    print(f"new sorting from {alf}: version {build.get('version')}, {build.get('n_clusters')} units, "
          f"{build.get('n_spikes')} spikes, {len(build.get('missing_shanks', []))} shanks not sorted yet", flush=True)
    sys.path.insert(0, str(HERE))
    from reference import shared_depth_frame
    frame0 = shared_depth_frame(HERE / "data", HERE / "data_new") if (HERE / "data_new" / "meta.json").exists() \
        else shared_depth_frame(HERE / "data")
    run("prep_data.py", "--alf", alf, "--key", "new", "--out", HERE / "data_new")
    run("pack_data.py", HERE / "data_new")
    problems = check_files()
    for p in problems:
        print("PROBLEM:", p)
    frame = shared_depth_frame(HERE / "data", HERE / "data_new")
    if not a.no_refs:
        run("make_refs.py", "--sorting", "new")
        run("make_refs.py", "--sorting", "both")
        if frame != shared_depth_frame(HERE / "data") or frame != frame0:
            print(f"the depth frame is now {frame[0] / 10} to {frame[1] / 10} um: remaking the old sorting's references")
            run("make_refs.py", "--sorting", "old")
        elif not (HERE / "refs" / "views.json").exists():
            print("no references of the old sorting yet: making them")
            run("make_refs.py", "--sorting", "old")
        elif not (HERE / "refs" / "source.json").exists():
            run("make_refs.py", "--sorting", "old", "--source-only")
    man = json.load(open(HERE / "data_new" / "manifest.json"))
    size = sum(p["bytes"] for s in man["streams"].values() for p in s["parts"])
    so = json.load(open(HERE / "data_new" / "sorting.json"))
    print(f"\ndone: new sorting {so['n_units']:,} units, {so['n_spikes']:,} spikes, {so['n_shanks_sorted']} of "
          f"{len(so['segments'])} shanks sorted; packed {size / 1e6:.1f} MB")
    print("next: python serve.py, open http://localhost:8771/?test=1, then commit data_new/ (git add data_new; git commit)")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
