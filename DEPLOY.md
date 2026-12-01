# Publishing the comparison viewer

Target: https://www.steinmetzlab.net/rasterViewer_compare/ , served by GitHub Pages from the
`main` branch of a new repository, SteinmetzLab/rasterViewer_compare. Published 2026-12-01 with the
v7 sorting as ONE commit without the working history (branch `publish` here), so the data of the
abandoned patch v3 (in this folder's `compare` branch history) was never pushed. Steps as done then: This folder (`D:/temp/rasterViewer_compare`) is a clone of the live viewer's
working copy, with the comparison committed on the branch `compare`.

## Steps

1. **Create the repository** on GitHub: SteinmetzLab/rasterViewer_compare, public (as the live
   one; Pages on a private repository needs a paid plan), empty (no README, license or
   .gitignore, so that the first push is not rejected).

2. **Push the branch `compare` as `main`** (in Git Bash or PowerShell):

   ```
   cd D:/temp/rasterViewer_compare
   git remote rename origin work      # "origin" is now the local folder D:/temp/rasterViewer_work
   git remote add origin https://github.com/SteinmetzLab/rasterViewer_compare.git
   git push -u origin compare:main
   ```

   (2026-12-01: instead, `git checkout --orphan publish`, one commit, `git push origin publish:main`.)
   The push carries the live viewer's data (115 MB), `plan/` (8 MB) and the v7 sorting (116 MB). Every file is at most 45,000,000 bytes, under GitHub's 100 MB
   limit; `refs/` (the self-test references) and the raw `ticks.u32` / `rows.u16` are not in
   git (`.gitignore`).

3. **Turn on Pages**: the repository's Settings > Pages > Build and deployment > Source
   "Deploy from a branch", branch `main`, folder `/ (root)`, Save. Do not enter a custom domain
   for this repository: the organization's Pages site already has www.steinmetzlab.net, and a
   project repository is then served under it at `/<repository name>/`, the way the live
   viewer is at `/rasterViewer/`. `.nojekyll` is in the repository, so the files are served as
   they are.

4. **Check** after the first build (a few minutes; the Actions tab shows it):
   - https://www.steinmetzlab.net/rasterViewer_compare/ loads both sortings (the loading
     message counts about 135 MB), the Sorting menu offers Old, New and Both, X and B work.
   - https://www.steinmetzlab.net/rasterViewer_compare/?rawtest=1 passes (the raw voltage comes
     from the same bucket as the live viewer's; see below).
   - `?test=1` does not work online: it needs `refs/`, which is local only. Run it locally
     (`python serve.py`, http://localhost:8771/?test=1).

## Updating when the new sorting is complete

```
cd D:/temp/rasterViewer_compare
python make_compare_data.py --alf D:/temp/fd016_compare/alf_v7
python serve.py            # then open http://localhost:8771/?test=1 and check the status line
git add data_new
git commit -m "New sorting: all 28 shanks"
git push
```

`make_compare_data.py` stops with "PROBLEM" lines if the old sorting's files changed or a file is
too large. The partial new sorting stays in the repository's history (20 MB).

## What I checked, and what I am unsure about

- **Paths**: the page loads everything by relative address (`data/`, `data_new/`, `refs/`,
  the scripts), so it works under `/rasterViewer_compare/`. The only absolute address is the
  raw-voltage bucket (`https://pub-6f7885d91fac46b4a0aad6e22005454a.r2.dev/`, in
  `raw_underlay.js`, unchanged).
- **Raw voltage (CORS)**: according to `raw_underlay/README.md`, the bucket lets pages from the
  origins `https://www.steinmetzlab.net`, `https://steinmetzlab.net`, `http://localhost:8765`
  and `http://localhost:8771` read it. An origin has no path, so the new address is covered
  without any change to the bucket. Locally, `serve.py` now uses port 8771 for this reason. I did
  not look at the bucket's settings themselves, only at that README, and checked that the
  voltage loads on localhost:8771 (`?rawtest=1` passes).
- **Unsure: how www.steinmetzlab.net is served.** Step 3 assumes the organization's Pages site
  (normally the repository SteinmetzLab.github.io) holds the custom domain, so that every
  project repository with Pages appears under it. That is how GitHub serves project sites, and
  it is consistent with the live viewer's address, but I have not seen the organization's
  settings. If the domain is set up differently (for example a proxy), the new path may need
  the same setup as `/rasterViewer/`.
- **Unsure: traffic.** GitHub Pages has a soft limit of 100 GB of traffic a month (I believe per
  site). A visit downloads about 135 MB now and about 225 MB once the new sorting is complete,
  so about 440 visits a month. The `r2.dev` address of the bucket is rate-limited by Cloudflare;
  with more viewers it may need a custom domain (see the README, "Known limits").
- **Caching**: Pages serves files with a short cache time (10 min). Right after an update, a
  browser could combine an old `manifest.json` with new spike files; the viewer then stops with
  "spike data failed its checksum" rather than showing wrong data, and a reload a few minutes
  later fixes it.
- **Public data**: like the live viewer, everything in the repository is public, now including
  the patched sorting's spikes.
