"""Write reference cell values for the viewer's self-test (?test=1).

    python make_refs.py                   # the old sorting (data/)       -> refs/
    python make_refs.py --sorting new     # the new sorting (data_new/)   -> refs/new/
    python make_refs.py --sorting both    # both at once                  -> refs/both/
    python make_refs.py --out DIR         # elsewhere (e.g. to check that the old set is unchanged)
    python make_refs.py --sorting S --source-only   # only rewrite source.json of a set (no values)

For a set of views (fixed cases plus random ones), computes reference.Data.cell_values and
writes views.json plus one float32 file per view (H x W, row 0 at the top). Cases deliberately
include fractional row bounds, cells straddling shank boundaries, very deep zoom, very wide
grids, and both color modes, in each y-axis layout (rows = sorted by depth, depth = plotted by
depth, rastermap). Views without a "layout" field are rows views; the first 22 of the old set are
the original (rows-only) set, unchanged. The old set is the live viewer's, made by the same code.

The new sorting's set covers the same kinds of views (no Rastermap: it has none), plus its
shanks not sorted yet: a boundary between sorted shanks with the unsorted ones (no height)
between them, and plotted by depth a boundary of an unsorted shank and a view inside one (every
cell has no neuron, -2).

The set of both sortings at once is plotted by depth only. Its file is the new sorting's values
(the viewer's first output, drawn magenta) and file2 the old sorting's (second output, green),
each the reference of that sorting alone on the same grid.

The depth layout uses one frame for all sortings present (reference.shared_depth_frame), as the
viewer does. Each set also gets source.json: the spike checksums (from manifest.json) and the
SHA-256 of meta.json of the data it was made from, and the depth frame; the viewer reports a set
made from other data as stale. And, for one sorting, bursts.json: the number of burst spikes and onsets and the sums of
their indices from bursts/detect_bursts.py, which ?test=1 compares with the browser's detection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from reference import Data, DEPTH_H, shared_depth_frame
sys_path_bursts = Path(__file__).resolve().parent / "bursts"
import sys; sys.path.insert(0, str(sys_path_bursts))
from detect_bursts import by_unit, detect  # noqa: E402

BURST_PARAMS = (100.0, 4.0, 2)   # the viewer's default burst definition

HERE = Path(__file__).resolve().parent
OUT = HERE / "refs"
DIRS = {"old": HERE / "data", "new": HERE / "data_new"}


def burst_masks(D):
    """Burst spikes, tonic spikes and burst onsets of a sorting (default definition), and the
    checksums the viewer compares its own detection with."""
    order, _ = by_unit(D.ticks, D.rows.astype(np.int64), D.n)
    b_u, o_u, _ = detect(D.ticks[order], D.rows[order], *BURST_PARAMS, fs=D.fs)
    is_burst = np.zeros(D.ticks.size, bool); is_burst[order] = b_u
    is_onset = np.zeros(D.ticks.size, bool); is_onset[order] = o_u
    check = dict(params=list(BURST_PARAMS), n_burst=int(is_burst.sum()), n_onset=int(is_onset.sum()),
                 sum_index_burst=int(np.flatnonzero(is_burst).sum()),
                 sum_index_onset=int(np.flatnonzero(is_onset).sum()))
    return {"burst": is_burst, "tonic": ~is_burst, "onset": is_onset}, check


class Views:
    """The list of views of one set, with the same add() as the original make_refs.py."""
    def __init__(self, fs):
        self.fs, self.views = fs, []

    def add(self, name, t0, t1, n0, n1, W, H, norm=False, eps=0.1, layout=None, spikes=None):
        fs = self.fs
        v = dict(name=name, T0=t0 * fs, dT=(t1 - t0) * fs / W, n0=n0, n1=n1,
                 W=W, H=H, norm=norm, eps=eps)
        if spikes:
            v["spikes"] = spikes; v["burst_params"] = list(BURST_PARAMS)
        if layout:
            v["layout"] = layout
            if layout == "depth":
                v["h"] = DEPTH_H
        self.views.append(v)


def old_views(D, masks_of):
    """The live viewer's 60 views of the old sorting (unchanged). The live make_refs.py wrote the
    first 45; the 15 of the further orderings at the end were added to its refs/ by another
    script, and are made here with the same parameters."""
    fs, TS, TE, N = D.fs, D.meta["t_start"], D.meta["t_end"], D.n
    seg_starts = [s["start"] for s in D.meta["segments"]]
    V = Views(fs); add = V.add

    add("full_abs_1400x800", TS, TE, 0, N, 1400, 800)
    add("full_norm_1400x800", TS, TE, 0, N, 1400, 800, True, 0.1)
    add("full_abs_wide_3000x1500", TS, TE, 0, N, 3000, 1500)
    add("full_abs_block3_466x266", TS, TE, 0, N, 466, 266)
    add("60s_all_abs", 1102, 1162, 0, N, 1400, 800)
    add("4s_all_norm_eps0.5", 1102, 1106, 0, N, 1400, 800, True, 0.5)
    b = seg_starts[9]
    add("straddle_shank_boundary", 1500, 1530, b - 7.3, b + 6.9, 900, 9)
    add("deep_50ms_20rows", 1102, 1102.05, 1242.4, 1262.4, 1400, 800)
    hi = int(np.argmax(D.r0))   # highest-rate neuron, so the deep view is not empty
    add("deep_30ms_2rows_busiest", 1102.001, 1102.031, hi - 0.75, hi + 1.25, 1200, 700)
    add("late_window_large_ticks", TE - 2, TE, 3000.5, 3400.25, 1400, 800, True, 0.0)
    add("dT_1.5_ticks_70ms", 1102.0, 1102.0 + 1400 * 1.5 / fs, 1240, 1340, 1400, 300)
    add("dT_21_ticks_1s", 1200.0, 1201.0, 0, N, 1400, 800, True, 0.1)
    rng = np.random.default_rng(7)
    for i in range(10):
        span = 10 ** rng.uniform(-1.0, np.log10(TE - TS))
        t0 = rng.uniform(TS, TE - span)
        nspan = 10 ** rng.uniform(np.log10(3), np.log10(N))
        n0 = rng.uniform(0, N - nspan)
        W, H = int(rng.integers(200, 2500)), int(rng.integers(100, 1300))
        norm = bool(rng.integers(0, 2))
        add(f"random{i}", t0, t0 + span, n0, n0 + nspan, W, H, norm, float(rng.choice([0, 0.1, 1.0])))

    # plotted by depth (Y in um, to scale)
    seg_lo, seg_hi = D.layout("depth")[4:6]
    YD = D.extent("depth")
    add("depth_full_abs", TS, TE, 0, YD, 1400, 800, layout="depth")
    add("depth_full_norm", TS, TE, 0, YD, 1244, 651, True, 0.1, layout="depth")
    add("depth_one_shank_60s", 1102, 1162, seg_lo[10], seg_hi[10], 1400, 800, layout="depth")
    add("depth_straddle_shank", 1500, 1530, seg_lo[9] - 37.3, seg_lo[9] + 41.9, 900, 23,
        layout="depth")
    # deep zooms anchored on the busiest unit's band start, so cells hold spikes and partial
    # overlaps (hi, the busiest row, is defined above)
    lo_hi = D.layout("depth")[0][hi]
    add("depth_deep_30um_1s", 1102, 1103, lo_hi - 13.7, lo_hi + 16.3, 1200, 700,
        layout="depth")
    add("depth_2um_tiny_cells", 1102, 1104, lo_hi - 1.13, lo_hi + 0.87, 800, 600,
        True, 0.1, layout="depth")
    add("depth_whole_probe", 1000, 1300, seg_lo[4], seg_hi[7], 2000, 1200, layout="depth")
    # plotted in Rastermap order
    add("rastermap_full_abs", TS, TE, 0, N, 1400, 800, layout="rastermap")
    add("rastermap_full_norm", TS, TE, 0, N, 2488, 1190, True, 0.1, layout="rastermap")
    add("rastermap_200_neurons_10s", 1102, 1112, 2600.4, 2800.9, 1400, 800, layout="rastermap")
    add("rastermap_2_neurons_50ms", 1102, 1102.05, 1000.25, 1002.25, 1400, 700, layout="rastermap")
    for i in range(6):
        kind = ["depth", "rastermap"][i % 2]
        Y = D.extent(kind)
        span = 10 ** rng.uniform(-0.5, np.log10(TE - TS))
        t0 = rng.uniform(TS, TE - span)
        ysp = Y * 10 ** rng.uniform(-3.0, 0.0)
        y0 = rng.uniform(0, Y - ysp)
        W, H = int(rng.integers(200, 2500)), int(rng.integers(100, 1300))
        add(f"random_{kind}{i}", t0, t0 + span, y0, y0 + ysp, W, H, bool(rng.integers(0, 2)),
            float(rng.choice([0, 0.1, 1.0])), layout=kind)

    # burst / tonic views (default burst definition)
    masks_of(D)
    p6 = [s for s in D.meta["segments"] if s["probe"] == 5 and s["shank"] == 0][0]
    add("burst_full_abs", TS, TE, 0, N, 1400, 800, spikes="burst")
    add("tonic_full_norm", TS, TE, 0, N, 1244, 651, True, 0.1, spikes="tonic")
    add("onset_P6S0_60s", 1050, 1110, p6["start"], p6["end"], 1400, 800, spikes="onset")
    add("overlay_P6S0_screenshot", 1110.13, 1111.3, p6["start"], p6["end"], 1512, 590,
        spikes="overlay")
    add("burst_depth_full_norm", TS, TE, 0, D.extent("depth"), 900, 700, True, 0.1,
        layout="depth", spikes="burst")
    add("tonic_rastermap_10s", 1046, 1056, 0, N, 1400, 800, layout="rastermap", spikes="tonic")
    # the further orderings (data/orderings.json, added 2026-11-22): the Rastermap views again
    for key in D.orderings:
        add(f"extra_{key}_full_norm", TS, TE, 0, N, 1400, 800, True, 0.1, layout=key)
        add(f"extra_{key}_200_neurons_10s", 1102, 1112, 2600.4, 2800.9, 1400, 800, layout=key)
        add(f"extra_{key}_2_neurons_50ms", 1102, 1102.05, 1000.25, 1002.25, 1400, 700, layout=key)
    return V.views


def shank_index(D):
    """Indices of the shanks with units, and of the first shank without units that follows one."""
    segs = D.meta["segments"]
    full = [i for i, s in enumerate(segs) if s["end"] > s["start"]]
    empty = [i for i in range(1, len(segs)) if segs[i]["end"] == segs[i]["start"] and i - 1 in full]
    return full, (empty[0] if empty else None)


def depth_straddle(D, i, below=None):
    """A window plotted by depth across the top of shank i (its boundary with shank i - 1), from
    the deepest unit of shank i - 1 to the shallowest unit of shank i (or `below` um), so that the
    cells near the boundary have neurons on both sides. None if shank i - 1 has no units."""
    lo, hi, unit = D.layout("depth")[:3]
    segs, z = D.meta["segments"], D.layout("depth")[4][i]
    a, b = segs[i - 1]["start"], segs[i - 1]["end"]
    if b == a:
        return None
    d1 = z - (lo[a:b] + unit).max()                  # the band nearest the boundary above it
    c, e = segs[i]["start"], segs[i]["end"]
    d2 = (lo[c:e].min() - z) if e > c and below is None else (below or 41.9)
    return z - max(d1, 0) - 7.3, z + max(d2, 0) + 9.1


def random_depth_views(D, add, rng, n, name, on_units=True):
    """Random windows plotted by depth; on_units: centered in a shank with units (in a partial
    sorting most shanks have none, and a window there is all "no neuron")."""
    fs, TS, TE = D.fs, D.meta["t_start"], D.meta["t_end"]
    seg_lo, seg_hi = D.layout("depth")[4:6]
    YD = D.extent("depth")
    full = [i for i, s in enumerate(D.meta["segments"]) if s["end"] > s["start"]]
    for i in range(n):
        span = 10 ** rng.uniform(-0.5, np.log10(TE - TS))
        t0 = rng.uniform(TS, TE - span)
        ysp = YD * 10 ** rng.uniform(-3.0, np.log10(3 / len(seg_lo)) if on_units else 0.0)
        if on_units:
            g = full[int(rng.integers(0, len(full)))]
            yc = rng.uniform(seg_lo[g], seg_hi[g])
            y0 = min(max(0.0, yc - ysp / 2), YD - ysp)
        else:
            y0 = rng.uniform(0, YD - ysp)
        W, H = int(rng.integers(200, 2500)), int(rng.integers(100, 1300))
        add(f"{name}{i}", t0, t0 + span, y0, y0 + ysp, W, H, bool(rng.integers(0, 2)),
            float(rng.choice([0, 0.1, 1.0])), layout="depth")


def new_views(D, masks_of):
    """The new sorting: the same kinds of views as the old set, sized to its neurons, and its
    shanks not sorted yet."""
    fs, TS, TE, N = D.fs, D.meta["t_start"], D.meta["t_end"], D.n
    segs = D.meta["segments"]
    full, iu = shank_index(D)
    V = Views(fs); add = V.add
    clampN = lambda a, b: (max(0.0, a), min(float(N), b))   # noqa: E731
    add("new_full_abs_1400x800", TS, TE, 0, N, 1400, 800)
    add("new_full_norm_1400x800", TS, TE, 0, N, 1400, 800, True, 0.1)
    add("new_full_abs_block3_466x266", TS, TE, 0, N, 466, 266)
    add("new_60s_all_abs", 1102, 1162, 0, N, 1400, 800)
    add("new_4s_all_norm_eps0.5", 1102, 1106, 0, N, 1400, 800, True, 0.5)
    if len(full) > 1:                       # a boundary between two shanks with units
        b = segs[full[1]]["start"]
        add("new_straddle_shank_boundary", 1500, 1530, b - 7.3, b + 6.9, 900, 9)
    # the last shank with units: before it, shanks without units (no height when sorted by depth)
    b = segs[full[-1]]["start"]
    add("new_straddle_last_shank", 1500, 1530, b - 7.3, b + 6.9, 900, 9)
    hi = int(np.argmax(D.r0))
    add("new_deep_50ms_20rows", 1102, 1102.05, *clampN(hi - 10.4, hi + 9.6), 1400, 800)
    add("new_deep_30ms_2rows_busiest", 1102.001, 1102.031, *clampN(hi - 0.75, hi + 1.25), 1200, 700)
    add("new_late_window_large_ticks", TE - 2, TE, *clampN(0.5 * N - 100.5, 0.5 * N + 100.25), 1400, 800, True, 0.0)
    add("new_dT_1.5_ticks_70ms", 1102.0, 1102.0 + 1400 * 1.5 / fs, *clampN(hi - 50, hi + 50), 1400, 300)
    add("new_dT_21_ticks_1s", 1200.0, 1201.0, 0, N, 1400, 800, True, 0.1)
    rng = np.random.default_rng(11)
    for i in range(6):
        span = 10 ** rng.uniform(-1.0, np.log10(TE - TS))
        t0 = rng.uniform(TS, TE - span)
        nspan = 10 ** rng.uniform(np.log10(3), np.log10(N))
        n0 = rng.uniform(0, N - nspan)
        W, H = int(rng.integers(200, 2500)), int(rng.integers(100, 1300))
        add(f"new_random{i}", t0, t0 + span, n0, n0 + nspan, W, H, bool(rng.integers(0, 2)),
            float(rng.choice([0, 0.1, 1.0])))
    # plotted by depth
    seg_lo, seg_hi = D.layout("depth")[4:6]
    YD = D.extent("depth")
    i1 = full[1] if len(full) > 1 else full[0]
    add("new_depth_full_abs", TS, TE, 0, YD, 1400, 800, layout="depth")
    add("new_depth_full_norm", TS, TE, 0, YD, 1244, 651, True, 0.1, layout="depth")
    add("new_depth_one_shank_60s", 1102, 1162, seg_lo[i1], seg_hi[i1], 1400, 800, layout="depth")
    pairs = [i for i in full if i - 1 in full]
    if pairs:                               # the boundary of two shanks with units nearest to both
        w = min((depth_straddle(D, i) for i in pairs), key=lambda q: q[1] - q[0])
        add("new_depth_straddle_shank", 1500, 1530, *w, 900, 23, layout="depth")
    if iu is not None:                      # a shank not sorted yet: its boundary, and inside it
        add("new_depth_straddle_unsorted", 1500, 1530, *depth_straddle(D, iu, below=41.9), 900, 23,
            layout="depth")
        add("new_depth_inside_unsorted", 1102, 1104, seg_lo[iu] + 100, seg_hi[iu] - 100, 600, 300,
            layout="depth")
    lo_hi = D.layout("depth")[0][hi]
    add("new_depth_deep_30um_1s", 1102, 1103, lo_hi - 13.7, lo_hi + 16.3, 1200, 700, layout="depth")
    add("new_depth_2um_tiny_cells", 1102, 1104, lo_hi - 1.13, lo_hi + 0.87, 800, 600, True, 0.1,
        layout="depth")
    add("new_depth_whole_probe1", 1000, 1300, seg_lo[0], seg_hi[3], 2000, 1200, layout="depth")
    random_depth_views(D, add, rng, 4, "new_random_depth")
    # burst / tonic views (default burst definition)
    masks_of(D)
    g = segs[i1]
    add("new_burst_full_abs", TS, TE, 0, N, 1400, 800, spikes="burst")
    add("new_tonic_full_norm", TS, TE, 0, N, 1244, 651, True, 0.1, spikes="tonic")
    add("new_onset_one_shank_60s", 1050, 1110, g["start"], g["end"], 1400, 800, spikes="onset")
    add("new_overlay_one_shank", 1110.13, 1111.3, g["start"], g["end"], 1512, 590, spikes="overlay")
    add("new_burst_depth_full_norm", TS, TE, 0, YD, 900, 700, True, 0.1, layout="depth", spikes="burst")
    return V.views


def both_views(Dn):
    """Both sortings at once, plotted by depth (positions from the new sorting's shanks)."""
    fs, TS, TE = Dn.fs, Dn.meta["t_start"], Dn.meta["t_end"]
    full, iu = shank_index(Dn)
    seg_lo, seg_hi = Dn.layout("depth")[4:6]
    YD = Dn.extent("depth")
    i1 = full[1] if len(full) > 1 else full[0]
    V = Views(fs); add = V.add
    add("both_full_abs", TS, TE, 0, YD, 1400, 800, layout="depth")
    add("both_full_norm", TS, TE, 0, YD, 1244, 651, True, 0.1, layout="depth")
    add("both_one_shank_0.5s", 1125.0, 1125.5, seg_lo[i1], seg_hi[i1], 1332, 778, layout="depth")
    add("both_one_shank_800um_50ms", 1125.10, 1125.15, seg_lo[i1] + 500, seg_lo[i1] + 1300, 1332, 778,
        layout="depth")
    add("both_one_shank_60s_norm", 1102, 1162, seg_lo[i1], seg_hi[i1], 1400, 800, True, 0.1, layout="depth")
    if iu is not None:
        add("both_straddle_unsorted", 1500, 1530, *depth_straddle(Dn, iu, below=41.9), 900, 23, layout="depth")
    add("both_probe2_60s", 1000, 1060, seg_lo[4], seg_hi[7], 1000, 600, layout="depth")
    add("both_tonic_norm_probe1", TS, TE, seg_lo[0], seg_hi[3], 1244, 651, True, 0.1, layout="depth",
        spikes="tonic")
    add("both_burst_full_abs", TS, TE, 0, YD, 900, 700, layout="depth", spikes="burst")
    add("both_onset_one_shank_60s", 1050, 1110, seg_lo[i1], seg_hi[i1], 1400, 800, layout="depth",
        spikes="onset")
    rng = np.random.default_rng(13)
    random_depth_views(Dn, add, rng, 3, "both_random_depth_new_shank")    # on shanks of the new sorting
    random_depth_views(Dn, add, rng, 3, "both_random_depth", on_units=False)
    return V.views


def write(views, out, ref_of):
    """ref_of(v, spikes) -> the reference of output 1; for "overlay" and both sortings, out_2 too."""
    for i, v in enumerate(views):
        a, a2 = ref_of(v)
        v["file"] = f"view{i:02d}.f32"
        a.astype("<f4").tofile(out / v["file"])
        if a2 is not None:
            v["file2"] = f"view{i:02d}_b.f32"
            a2.astype("<f4").tofile(out / v["file2"])
        print(f"{v['name']:32s} {v['W']}x{v['H']}  max {a.max():.4g}  mean {a.mean():.4g}  "
              f"no-neuron cells {int((a == -2).sum())}  no-sample cols {int((a[0] == -1).sum())}", flush=True)
    json.dump(views, open(out / "views.json", "w"), indent=1)


def write_source(out, sorting, frame, n_views):
    """source.json: what a set of references was made from (checked by ?test=1)."""
    keys = ["old", "new"] if sorting == "both" else [sorting]
    checksums, meta_sha = {}, {}
    for k in keys:
        man = DIRS[k] / "manifest.json"
        assert man.exists(), f"{man} is missing: pack the spikes first (pack_data.py)"
        checksums[k] = json.load(open(man))["checksums"]
        meta_sha[k] = hashlib.sha256((DIRS[k] / "meta.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    json.dump(dict(sorting=sorting, checksums=checksums, meta_sha256=meta_sha,
                   depth_frame=dict(mn10=frame[0], mx10=frame[1]), n_views=n_views),
              open(Path(out) / "source.json", "w"), indent=1)


def cell_values(D, v, mask):
    return D.cell_values(v["T0"], v["dT"], v["n0"], v["n1"], v["W"], v["H"], v["norm"], v["eps"],
                         layout=v.get("layout", "rows"), h=v.get("h", DEPTH_H), mask=mask)


def main(sorting="old", out=None, source_only=False):
    present = [d for d in DIRS.values() if (d / "meta.json").exists()]
    frame = shared_depth_frame(*present)
    out = Path(out) if out else OUT if sorting == "old" else OUT / sorting
    if source_only:
        n = len(json.load(open(out / "views.json")))
        write_source(out, sorting, frame, n)
        print(f"{out / 'source.json'} written ({n} views)")
        return
    out.mkdir(parents=True, exist_ok=True)
    keys = ["old", "new"] if sorting == "both" else [sorting]
    D = {k: Data(DIRS[k], depth_frame=frame) for k in keys}
    masks, checks = {}, {}

    def masks_of(d):
        k = [q for q in keys if D[q] is d][0]
        if k not in masks:
            masks[k], checks[k] = burst_masks(d)
        return masks[k]

    def mask(k, spk):
        return None if spk is None else masks_of(D[k])[spk]

    if sorting == "both":
        views = both_views(D["new"])

        def ref_of(v):
            spk = v.get("spikes")
            return cell_values(D["new"], v, mask("new", spk)), cell_values(D["old"], v, mask("old", spk))
    else:
        views = (old_views if sorting == "old" else new_views)(D[sorting], masks_of)

        def ref_of(v):
            spk = v.get("spikes")
            a = cell_values(D[sorting], v, mask(sorting, "burst" if spk == "overlay" else spk))
            return a, cell_values(D[sorting], v, mask(sorting, "tonic")) if spk == "overlay" else None
    write(views, out, ref_of)
    if sorting != "both":
        json.dump(checks[sorting], open(out / "bursts.json", "w"), indent=1)
    write_source(out, sorting, frame, len(views))
    print(f"{len(views)} views of the {sorting} set written to {out}; depth frame {frame[0] / 10} to {frame[1] / 10} um")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sorting", choices=["old", "new", "both"], default="old")
    ap.add_argument("--out", default=None, help="folder (default refs/, refs/new/ or refs/both/)")
    ap.add_argument("--source-only", action="store_true", help="only rewrite the set's source.json")
    a = ap.parse_args()
    main(a.sorting, a.out, a.source_only)
