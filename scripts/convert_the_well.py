"""Converts HDF5 files from The Well (e.g. active_matter) to the EHO episode format.

NOT yet tested with a real file (it was not downloaded in the environment where this was written). First
inspect a file; the script stops with a clear message if the structure is not the expected one.

    pip install h5py the_well
    # download a fraction (see the the_well documentation for the exact command for your version)
    python scripts/convert_the_well.py --inspect data/active_matter/train/<file>.hdf5
    python scripts/convert_the_well.py data/active_matter/train/*.hdf5 -o data/well_am.pt --grid 32

Expected structure (The Well format): groups "t0_fields" (scalar fields [traj, t, x, y]),
"t1_fields" (vector fields [traj, t, x, y, 2]), optional "t2_fields", and "scalars" or attributes with the
physical parameters. Each FILE has one set of parameters (in active_matter, α and ζ): it is a regime.

Output: one .pt per regime or a combined one (with --split, one per file), with
    points  [B, G², 2 + c]   (x, y, fields at t) on a coarse G × G grid
    fields  [B, G², c]       fields at t + Δ
    scalars [B, 2]           log mean kinetic energy and log variance of the concentration at t + Δ
    cond    [B, 1]           normalized t
    episode [B]              group of samples from the same file (shared hidden parameters)
    params  [B, p]           physical parameters (for analysis only; the model does not see them)
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def inspect(path):
    import h5py
    with h5py.File(path, "r") as f:
        print("root attributes:", dict(f.attrs))
        f.visititems(lambda n, o: print(f"  {n}: {getattr(o, 'shape', '(group)')} {dict(o.attrs) if o.attrs else ''}"))


def _fields(f):
    """List of (name, dataset) with shape [traj, t, x, y, (c)]."""
    out = []
    for group in ("t0_fields", "t1_fields"):
        if group not in f:
            continue
        for name, ds in f[group].items():
            if ds.ndim >= 4:
                out.append((f"{group}/{name}", ds))
    if not out:
        sys.exit(f"no recognizable t0_fields/t1_fields; use --inspect and adapt _fields()")
    return out


def _parameters(f):
    vals = []
    if "scalars" in f:
        for k, ds in f["scalars"].items():
            try:
                vals.append(float(ds[()]))
            except Exception:
                pass
    for k in f.attrs.get("simulation_parameters", []):
        k = k.decode() if isinstance(k, bytes) else k
        if k in f.attrs:
            vals.append(float(f.attrs[k]))
    return torch.tensor(vals or [0.0])


def convert(path, grid, n_samples, per_episode, delta, gen):
    import h5py
    with h5py.File(path, "r") as f:
        fields = _fields(f)
        n_traj, n_t = fields[0][1].shape[:2]
        params = _parameters(f)
        traj = torch.randint(n_traj, (n_samples,), generator=gen)
        t = torch.randint(0, n_t - delta, (n_samples,), generator=gen)
        X, Y = [], []
        for i, ti in zip(traj.tolist(), t.tolist()):
            def take(tt):
                chans = []
                for _, ds in fields:
                    a = torch.as_tensor(ds[i, tt]).float()                  # [x, y] or [x, y, c]
                    a = a.unsqueeze(-1) if a.dim() == 2 else a.reshape(*a.shape[:2], -1)
                    chans.append(a)
                a = torch.cat(chans, -1).permute(2, 0, 1).unsqueeze(0)    # [1, c, x, y]
                return F.adaptive_avg_pool2d(a, grid)[0].permute(1, 2, 0).reshape(grid * grid, -1)
            X.append(take(ti))
            Y.append(take(ti + delta))
    X, Y = torch.stack(X), torch.stack(Y)
    g1 = torch.linspace(-1, 1, grid)
    xy = torch.stack(torch.meshgrid(g1, g1, indexing="ij"), -1).reshape(-1, 2).expand(X.shape[0], -1, -1)
    # convention: channel 0 = concentration (t0) and the next 2 = velocity (t1), if present
    vel = Y[..., 1:3] if Y.shape[-1] >= 3 else Y
    ke = vel.pow(2).sum(-1).mean(-1).clamp(min=1e-10).log()
    cv = Y[..., 0].var(-1).clamp(min=1e-10).log()
    n_ep = n_samples // per_episode
    m = n_ep * per_episode
    return {"points": torch.cat([xy, X], -1)[:m], "fields": Y[:m], "scalars": torch.stack([ke, cv], -1)[:m],
            "cond": ((t.float() / max(n_t - delta, 1) - 0.5) / 0.3).unsqueeze(-1)[:m],
            "episode": torch.arange(n_ep).repeat_interleave(per_episode),
            "params": params.expand(m, -1).clone()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("-o", "--output", default="data/the_well.pt")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--samples", type=int, default=160, help="samples per file")
    ap.add_argument("--per-episode", type=int, default=8)
    ap.add_argument("--delta", type=int, default=4, help="time steps between input and output")
    ap.add_argument("--split", action="store_true", help="one .pt per file (one regime per file)")
    a = ap.parse_args()
    if a.inspect:
        for r in a.paths:
            inspect(r)
        return
    gen = torch.Generator().manual_seed(0)
    parts, offset = [], 0
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    for r in a.paths:
        d = convert(r, a.grid, a.samples, a.per_episode, a.delta, gen)
        print(f"{Path(r).name}: {d['episode'].numel()} samples, parameters {d['params'][0].tolist()}", flush=True)
        if a.split:
            torch.save(d, Path(a.output).with_name(Path(r).stem + ".pt"))
        else:
            d["episode"] = d["episode"] + offset
            offset = int(d["episode"].max()) + 1
            parts.append(d)
    if parts:
        torch.save({k: torch.cat([p[k] for p in parts]) for k in parts[0]}, a.output)
        print("saved to", a.output)


if __name__ == "__main__":
    main()
