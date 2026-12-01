"""Write one sorting's data files for the viewer, FD_016 2026-11-13/1 (about 1 min per sorting).

    python prep_data.py                                   # the live viewer's inputs -> data/
    python prep_data.py --alf ALF_DIR --key new --out data_new
    python prep_data.py --alf ALF_DIR --key old --out data --sorting-only
                        # only sorting.json, next to spike files already there (the old sorting
                        # keeps the live viewer's files; see the README, "Data provenance")

then python pack_data.py <out> to make the packed copies the viewer and the repository use
(make_compare_data.py runs both steps, and the checks, in one command).

Inputs, without --alf (the live viewer's):
         D:/temp/fd016_share/alf (spikes.times, spikes.clusters; 4,325 QC units)
         D:/temp/fd016_raster/units.npz (meta: probe, shank, median Kilosort spike y per unit,
         from the Breaking Barriers movie export; its unit index equals the ALF cluster index,
         checked 2026-11-21: per-unit counts in 1102-1182 s agree exactly)
With --alf: an ALF folder written by D:/Dropbox/projects/ks4test/build_alf.py, which holds
         spikes.times.npy, spikes.clusters.npy, units.npz (meta = probe, shank, y per cluster;
         unit_ids = probe, shank, Kilosort id), clusters.csv and build.json (version, and the
         shanks not sorted yet, "missing_shanks").
Outputs, in --out (default data/ next to this file):
  ticks.u32     spike times as 30 kHz sample counts on the Timeline clock, round(t * 30000),
                sorted ascending (uint32, little-endian)
  rows.u16      display row of each spike (uint16), same order
  meta.json     per-row table (cluster, probe, shank, depth, session mean rate, shank segment
                bounds), time extent, colormap tables, 1 s population rate for the overview.
                Same format as the live viewer's; from alf_production it is byte-identical.
  sorting.json  (with --alf) which sorting this is, its Kilosort unit id per row, and for each
                of the 28 shanks whether it is sorted (build.json "missing_shanks")

Display rows: probe, then shank, then y descending (shallow at top), the movie's order. y is the
median Kilosort spike position along the shank, in um above the deepest site (larger = closer
to the brain surface); it is not depth below the surface, which needs histology.
Each (probe, shank) is one "segment"; the viewer never averages across segment boundaries. All
28 segments are listed, in probe then shank order, also those without units (start = end): a
partial sorting then still lines up shank for shank with a complete one.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

HERE = Path(__file__).resolve().parent
LIVE_ALF = Path(r"D:/temp/fd016_share/alf")
MOVIE_NPZ = Path(r"D:/temp/fd016_raster/units.npz")
FS = 30000
T_START, T_END = 1.9685, 2430.811     # synced period (ALF README), seconds
PROBE_HUES = ["#14b899", "#ff6f4e", "#4ea8ff", "#f2c14e", "#b07cff", "#a4d65e", "#ff5fa2"]
N_PROBES, N_SHANKS = 7, 4             # FD_016: 7 NP2.0 Quad-Base probes
PROBE_NAMES = ["p1_imec0", "p1_imec1", "p1_imec2", "p1_imec3", "p2_imec0", "p2_imec1", "p2_imec2"]
SORTINGS = {   # key -> (menu label, what it is)
    "old": ("Old: production Kilosort 4",
            "The lab's production Kilosort 4 sort, as in the live viewer"),
    "new": ("New: patched Kilosort 4",
            "Kilosort 4 with patch v7 (SortingManager kilosort_patch widesub, PR #241): each "
            "unit's full measured mean waveform is subtracted during template matching, which "
            "removes redundant 'shadow' units"),
}


def main(alf=None, out=HERE / "data", key=None, sorting_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(alf) if alf else LIVE_ALF
    if sorting_only:
        return sorting_only_for(src, out, key)
    st = np.load(src / "spikes.times.npy")
    sc = np.load(src / "spikes.clusters.npy")
    units = np.load(src / "units.npz" if alf else MOVIE_NPZ)
    meta = units["meta"]
    n = meta.shape[0]
    assert sc.max() < n, "a spike's cluster has no unit"
    assert np.all(np.isfinite(meta)), "a unit has no position"
    assert np.all(np.diff(st) >= 0), "spike times must be sorted"
    assert np.all((meta[:, 0] >= 0) & (meta[:, 0] < N_PROBES) & (meta[:, 1] >= 0) & (meta[:, 1] < N_SHANKS))
    order = np.lexsort((-meta[:, 2], meta[:, 1], meta[:, 0]))   # row -> cluster
    row_of = np.empty(n, np.int64); row_of[order] = np.arange(n)

    ticks = np.round(st * FS).astype(np.uint32)
    assert np.all(np.diff(ticks.astype(np.int64)) >= 0)
    assert n < 65536, "rows are stored as uint16"
    rows = row_of[sc].astype(np.uint16)
    ticks.tofile(out / "ticks.u32")
    rows.tofile(out / "rows.u16")

    probe = meta[order, 0].astype(int); shank = meta[order, 1].astype(int)
    seg_id = probe * N_SHANKS + shank
    assert np.all(np.diff(seg_id) >= 0)
    seg_start = np.zeros(n, int); seg_end = np.zeros(n, int)
    segments = []
    for s in range(N_PROBES * N_SHANKS):       # every shank, also one without units
        a = int(np.searchsorted(seg_id, s, "left")); b = int(np.searchsorted(seg_id, s, "right"))
        seg_start[a:b] = a; seg_end[a:b] = b
        segments.append(dict(probe=s // N_SHANKS, shank=s % N_SHANKS, start=a, end=b))
    dur = T_END - T_START
    r0 = np.bincount(rows, minlength=n) / dur

    pop = np.bincount(np.floor(st).astype(int), minlength=int(np.ceil(T_END)) + 1)
    cmaps = {}
    for name in ["magma", "inferno", "viridis", "gray", "RdBu_r", "PuOr_r"]:
        lut = (matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).round()
        cmaps[name] = lut.astype(int).ravel().tolist()

    res = dict(
        dataset=f"FD_016 2026-11-13/1, {n:,} QC units on 7 NP2.0 Quad-Base probes",
        fs=FS, n_rows=n, n_spikes=int(len(ticks)), t_start=T_START, t_end=T_END,
        rows=dict(cluster=order.tolist(), probe=probe.tolist(), shank=shank.tolist(),
                  y_um=np.round(meta[order, 2], 1).tolist(),   # height above the shank's deepest site
                  r0=np.round(r0, 6).tolist(),
                  seg_start=seg_start.tolist(), seg_end=seg_end.tolist()),
        segments=segments, probe_hues=PROBE_HUES,
        pop_rate_1s=pop.tolist(), colormaps=cmaps,
    )
    json.dump(res, open(out / "meta.json", "w"))
    if alf:
        write_sorting(src, out, key, units, order, segments, len(ticks))
    print(f"{len(ticks):,} spikes, {n} rows, {sum(s['end'] > s['start'] for s in segments)} of "
          f"{len(segments)} segments with units; ticks {ticks[0]}..{ticks[-1]}; written to {out}")


def sorting_only_for(src, out, key):
    """Write only sorting.json, for spike files already in out (the old sorting keeps the live
    viewer's files byte for byte). First checks that the ALF's units are the rows of out/meta.json:
    the same clusters in the same display order, probe, shank and position."""
    m = json.load(open(out / "meta.json"))
    units = np.load(src / "units.npz")
    meta = units["meta"]
    order = np.lexsort((-meta[:, 2], meta[:, 1], meta[:, 0]))
    r = m["rows"]
    assert m["n_rows"] == len(meta), "a different number of units"
    assert r["cluster"] == order.tolist(), "a different display order"
    assert r["probe"] == meta[order, 0].astype(int).tolist() and r["shank"] == meta[order, 1].astype(int).tolist()
    assert r["y_um"] == np.round(meta[order, 2], 1).tolist(), "different positions"
    segs = m["segments"]
    assert [(g["probe"], g["shank"]) for g in segs] == [(p, s) for p in range(N_PROBES) for s in range(N_SHANKS)]
    n_alf = int(np.load(src / "spikes.clusters.npy", mmap_mode="r").shape[0])
    assert n_alf == m["n_spikes"], f"{n_alf} spikes in the ALF, {m['n_spikes']} in meta.json"
    write_sorting(src, out, key, units, order, segs, m["n_spikes"])
    print(f"{out / 'sorting.json'} written; the ALF's {len(meta)} units are the rows of meta.json")


def write_sorting(src, out, key, units, order, segments, n_spikes):
    """sorting.json: which sorting, the Kilosort unit id of each row, and which shanks are sorted."""
    build = json.load(open(src / "build.json"))
    ids = units["unit_ids"]
    meta = units["meta"]
    assert np.array_equal(ids[:, :2], meta[:, :2].astype(ids.dtype)), "unit_ids and meta disagree"
    csv_rows = list(csv.DictReader(open(src / "clusters.csv")))
    assert [int(r["cluster"]) for r in csv_rows] == list(range(len(meta)))
    assert [int(r["kilosort_unit_id"]) for r in csv_rows] == ids[:, 2].tolist()
    missing = set(build.get("missing_shanks", []))
    known = {f"{PROBE_NAMES[p]} shank {s}" for p in range(N_PROBES) for s in range(N_SHANKS)}
    assert missing <= known, f"unknown shank names in build.json: {missing - known}"
    folders = {}
    for r in csv_rows:
        assert r["probe_name"] == PROBE_NAMES[int(r["probe"])], "probe names disagree"
        folders[(int(r["probe"]), int(r["shank"]))] = r["sort_folder"]
    segs = []
    for g in segments:
        name = f"{PROBE_NAMES[g['probe']]} shank {g['shank']}"
        sorted_ = name not in missing
        assert sorted_ or g["end"] == g["start"], f"{name} is listed as not sorted but has units"
        segs.append(dict(probe=g["probe"], shank=g["shank"], probe_name=PROBE_NAMES[g["probe"]],
                         sorted=sorted_, n_units=g["end"] - g["start"],
                         sort_folder=folders.get((g["probe"], g["shank"]))))
    label, about = SORTINGS[key]
    json.dump(dict(key=key, label=label, about=about, alf=str(src).replace("\\", "/"),
                   version=build.get("version"), n_units=int(len(meta)), n_spikes=int(n_spikes),
                   n_shanks_sorted=sum(s["sorted"] for s in segs), missing_shanks=sorted(missing),
                   ks_id=ids[order, 2].astype(int).tolist(), segments=segs),
              open(out / "sorting.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alf", default=None, help="ALF folder from build_alf.py (default: the live viewer's inputs)")
    ap.add_argument("--key", choices=list(SORTINGS), default=None, help="which sorting it is (with --alf)")
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--sorting-only", action="store_true",
                    help="write only sorting.json, for the spike files already in --out (checked against the ALF)")
    a = ap.parse_args()
    if a.alf and not a.key:
        ap.error("--alf needs --key old or --key new")
    if a.sorting_only and not a.alf:
        ap.error("--sorting-only needs --alf")
    main(a.alf, a.out, a.key, a.sorting_only)
