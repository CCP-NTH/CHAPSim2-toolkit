#!/usr/bin/env python3
"""
Check that a case's window averages agree, then combine them into one.

CHAPSim2 writes t_avg (3D) and tsp_avg (plane) statistics as averages of raw
moments: <u>, <uu>, <uuu>, <p u>, ... Each file is taken to be an independent
window, the average over the steps since the previous file, so window k
carries weight step_k - step_(k-1). Raw moments combine exactly as a weighted
mean, and Reynolds stresses worked out from the combined moments include the
slow, between-window fluctuations that no single window saw.

Convergence is judged on each window's mean velocity U_i and Reynolds stresses
R_ij = <u_i u_j> - U_i U_j, as fractions of the largest |U| or normal stress in
the domain:
  scatter - rms over the domain of (window - weighted mean of the windows);
  drift   - rms of the difference between the weighted means of the windows
            in the first and the second half of the record. A transient (a
            thermal one, say) shows here even when every window is long.
The friction velocity at each wall, u_tau = sqrt(|dU/dy|_wall / Re) from the
first cell's velocity, is checked the same way relative to its mean (Re_tau is
u_tau times a constant, so this checks it too). It uses the reference
viscosity: the wall gradient is what changes between windows.
The mean velocity and u_tau have to pass to within --tol-mean (default 5%) and the
stresses, which short windows of noisy turbulence settle far more slowly, to
within --tol-stress (default 10%). Leading windows are dropped until the rest
pass. The result is written
beside the originals with 'combined' where the step usually is
(domain1_tsp_avg_flow_zi1_combined.xdmf), so the toolkit reads it as a timestep.

Usage:
    chapsim2-combine CASE [--tier tsp_avg|t_avg] [--tol-mean 0.05] [--tol-stress 0.1]
                     [--range START [END]] [--first-start STEP] [--Re RE] [--check-only]
"""

import argparse
import math
import os
import re
import shutil

import numpy as np

from chapsim2_toolkit import mesh_analysis as ma
from chapsim2_toolkit import operations as op
from chapsim2_toolkit import utils as ut

#: Raw moments the convergence check reads: enough for U_i and R_ij.
CHECKED = ['u1', 'u2', 'u3', 'uu11', 'uu12', 'uu13', 'uu22', 'uu23', 'uu33']

#: Points per field the check keeps; denser fields are read with a stride.
CHECK_POINTS = 200_000


def find_windows(xdmf_dir, tier, group):
    """{step: xdmf path} of one tier and physics group, in step order."""
    # tsp_avg of a flow with one periodic direction is a plane tagged with it (zi1).
    plane_tag = r'(?:_[xyz]i1)?' if tier == 'tsp_avg' else ''
    pattern = re.compile(rf'^domain1_{tier}_{group}{plane_tag}_(\d+)\.xdmf$')
    found = {}
    for name in os.listdir(xdmf_dir):
        match = pattern.match(name)
        if match:
            found[int(match.group(1))] = os.path.join(xdmf_dir, name)
    return dict(sorted(found.items()))


def load_checked(xdmf_path, tier, Re, geometry):
    """Mean velocity and Reynolds stresses of one window on a thinned grid, and
    the friction velocity along each wall."""
    meta, grid = ut.parse_xdmf_metadata(xdmf_path)
    raw = {}
    for name in CHECKED:
        params = meta.get(f'{tier}_{name}')
        if params is None:
            raise ValueError(f'{os.path.basename(xdmf_path)} has no {tier}_{name}, which the check needs.')
        dims = params['dims']
        stride = max(1, math.ceil((np.prod(dims) / CHECK_POINTS) ** (1 / len(dims))))
        raw[name] = ut._read_binary(params, stride=stride).astype(float)
    U = [raw['u1'], raw['u2'], raw['u3']]
    Q = {f'U{i + 1}': U[i] for i in range(3)}
    for ij in ('11', '12', '13', '22', '23', '33'):
        i, j = int(ij[0]) - 1, int(ij[1]) - 1
        Q[f'R{ij}'] = raw[f'uu{ij}'] - U[i] * U[j]

    # The wall rows at full resolution: a strided read can miss the last one.
    params = meta[f'{tier}_u1']
    u1 = np.memmap(params['bin_path'], dtype=params['dtype'], mode='r', offset=params['seek'], shape=params['dims'])
    y_nodes = np.asarray(grid['grid_y'], dtype=float)
    y = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    lower, upper = op.wall_positions(y, geometry, y_nodes)
    shear = [] if lower is None else [u1[:, 0, :] / (y[0] - lower)]      # a pipe's lower end is its axis
    shear.append(u1[:, -1, :] / (upper - y[-1]))
    Q['u_tau'] = np.sqrt(np.abs(np.array(shear, dtype=float)) / Re)
    return Q


def convergence(Q, windows):
    """Per-window scatter and per-quantity drift, as fractions of the velocity,
    normal-stress or mean u_tau scale. Q holds each quantity stacked over the windows."""
    weights = np.array([end - start for start, end in windows], dtype=float)
    w = weights / weights.sum()
    mean = {name: np.tensordot(w, stack, axes=1) for name, stack in Q.items()}
    u_scale = np.sqrt(mean['U1'] ** 2 + mean['U2'] ** 2 + mean['U3'] ** 2).max()
    r_scale = max(mean['R11'].max(), mean['R22'].max(), mean['R33'].max())
    # A window is in the first half when its centre is; the first and last windows
    # always fall on opposite sides, so neither half is empty.
    middle = (windows[0][0] + windows[-1][1]) / 2
    early = np.array([(start + end) / 2 < middle for start, end in windows])
    scatter, drift = {}, {}
    for name, stack in Q.items():
        scale = mean[name].mean() if name == 'u_tau' else u_scale if name.startswith('U') else r_scale
        dev = (stack - mean[name]).reshape(len(w), -1) / scale
        scatter[name] = np.sqrt((dev ** 2).mean(axis=1))
        change = w[~early] @ dev[~early] / w[~early].sum() - w[early] @ dev[early] / w[early].sum()
        drift[name] = np.sqrt((change ** 2).mean())
    return scatter, drift


def combine_group(xdmf_paths, weights, tier):
    """Write the weighted mean of every field in xdmf_paths beside the last one."""
    template = xdmf_paths[-1]
    step = re.search(r'_(\d+)\.xdmf$', template).group(1)
    metas = [ut.parse_xdmf_metadata(path)[0] for path in xdmf_paths]
    w = weights / weights.sum()

    copied = set()
    for name, params in metas[-1].items():
        out_bin = params['bin_path'].replace(f'_{step}.bin', '_combined.bin')
        if out_bin == params['bin_path']:
            raise ValueError(f"{params['bin_path']} does not carry the step {step}, "
                             f"so the combined file cannot be named after it.")
        # Copy the template's file first: it keeps any header and any other
        # fields packed into the same .bin, and each field is then overwritten in place.
        if out_bin not in copied:
            shutil.copyfile(params['bin_path'], out_bin)
            copied.add(out_bin)
        missing = [os.path.basename(p) for p, m in zip(xdmf_paths, metas) if name not in m]
        if missing:
            raise ValueError(f"{name} is missing from {', '.join(missing)}.")
        out = np.memmap(out_bin, dtype=params['dtype'], mode='r+', offset=params['seek'], shape=params['dims'])
        sources = [np.memmap(m[name]['bin_path'], dtype=m[name]['dtype'], mode='r',
                             offset=m[name]['seek'], shape=m[name]['dims']) for m in metas]
        # A slab at a time, so a 3D field never has to fit in memory.
        rows = max(1, int(1e7 // max(1, np.prod(out.shape[1:]))))
        for start in range(0, out.shape[0], rows):
            out[start:start + rows] = sum(wk * src[start:start + rows] for wk, src in zip(w, sources))
        out.flush()
        del out, sources

    with open(template) as f:
        text = f.read()
    out_xdmf = template[:-len(f'{step}.xdmf')] + 'combined.xdmf'
    with open(out_xdmf, 'w') as f:
        f.write(text.replace(f'_{step}.bin', '_combined.bin'))
    return out_xdmf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('case', help='case folder (holding 1_data/ and 2_visu/)')
    parser.add_argument('--tier', choices=['tsp_avg', 't_avg'], default='tsp_avg',
                        help='which averages to combine (default tsp_avg)')
    parser.add_argument('--tol-mean', type=float, default=0.05,
                        help='largest scatter and drift of the mean velocity, as a fraction of max |U| (default 0.05)')
    parser.add_argument('--tol-stress', type=float, default=0.10,
                        help='largest scatter and drift of the Reynolds stresses, as a fraction of '
                             'the largest normal stress (default 0.1)')
    parser.add_argument('--range', type=int, nargs='+', metavar='STEP',
                        help='START [END]: only the windows lying within steps START-END, '
                             'or from START to the last file (default all)')
    parser.add_argument('--first-start', type=int,
                        help='step the first window began at; without it the first file only '
                             'marks where the second window starts')
    parser.add_argument('--Re', type=float, help="bulk Reynolds number; default the case's input_chapsim.ini")
    parser.add_argument('--check-only', action='store_true', help='report convergence, write nothing')
    args = parser.parse_args(argv)

    xdmf_dir = ut.resolve_case_dirs(args.case)['xdmf']
    flow = find_windows(xdmf_dir, args.tier, 'flow')
    steps = list(flow)
    first_start = args.first_start if args.first_start is not None and steps and args.first_start < steps[0] else None
    if args.range and len(args.range) > 2:
        parser.error('--range takes a start step and, optionally, an end step.')
    lo, hi = (args.range + [math.inf])[:2] if args.range else (-math.inf, math.inf)
    windows = []
    for start, end in zip([first_start] + steps[:-1], steps):
        if not (lo <= (end if start is None else start) and end <= hi):
            continue
        if start is None:
            print(f'Window ending {end} left out: its start is unknown (give --first-start).')
            continue
        windows.append((start, end))
    if len(windows) < 2:
        where = f' within steps {lo}-{hi}' if args.range else ''
        print(f'Need at least two {args.tier} windows with known starts{where} in {xdmf_dir}; found {len(windows)}.')
        return 1

    case_params = ma.read_case_parameters(ut.resolve_case_dirs(args.case)['case']) or {}
    Re = args.Re or case_params.get('Re')
    if not Re:
        print('No Reynolds number: the case has no input_chapsim.ini, so give --Re.')
        return 1
    geometry = case_params.get('geometry') or 'channel'

    print(f'Reading {len(windows)} {args.tier} windows for the convergence check (Re = {Re:g})...')
    loaded = [load_checked(flow[end], args.tier, Re, geometry) for _start, end in windows]
    Q_all = {name: np.stack([q[name] for q in loaded]) for name in loaded[0]}

    # The earliest window from which every later one passes.
    tols = {'U': args.tol_mean, 'R': args.tol_stress, 'u_tau': args.tol_mean}
    print(f'\nWorst scatter (quantity @ window) and drift (quantity); '
          f'tolerance {args.tol_mean:.3g} on U and u_tau, {args.tol_stress:.3g} on R.')
    print(f"{'from window':>22}  {'mean velocity U':^34}  {'Reynolds stresses R':^34}  {'u_tau':^34}")
    keep = None
    for first in range(len(windows) - 1):
        scatter, drift = convergence({k: v[first:] for k, v in Q_all.items()}, windows[first:])
        row, passed = f'{windows[first][0]:>10}-{windows[first][1]:<11}', True
        for family, tol in tols.items():
            names = [name for name in scatter if name.startswith(family)]
            worst_s = max(names, key=lambda name: scatter[name].max())
            worst_k = first + int(scatter[worst_s].argmax())
            worst_d = max(names, key=drift.get)
            passed = passed and scatter[worst_s].max() <= tol and drift[worst_d] <= tol
            row += (f'  {scatter[worst_s].max():6.3f} ({worst_s} @{windows[worst_k][1]})'
                    f' {drift[worst_d]:6.3f} ({worst_d})')
        print(f'{row}  {"pass" if passed else "fail"}')
        if passed:
            keep = first
            break

    if keep is None:
        print('\nNot converged: no run of trailing windows passes. Nothing written.')
        return 1
    kept = windows[keep:]
    print(f'\nConverged over {kept[0][0]}-{kept[-1][1]} ({len(kept)} windows, '
          f'{kept[-1][1] - kept[0][0]} steps)' + (f'; left out the first {keep}.' if keep else '.'))
    # Re_tau = u_tau Re h, h the half-height (a pipe's radius), over the kept windows.
    _, grid = ut.parse_xdmf_metadata(flow[kept[-1][1]])
    y_nodes = np.asarray(grid['grid_y'], dtype=float)
    lower, upper = op.wall_positions(0.5 * (y_nodes[:-1] + y_nodes[1:]), geometry, y_nodes)
    h = upper if lower is None else (upper - lower) / 2
    w = np.array([end - start for start, end in kept], dtype=float)
    u_tau = np.tensordot(w / w.sum(), Q_all['u_tau'][keep:], axes=1)
    for wall, values in zip(['wall'] if lower is None else ['lower wall', 'upper wall'], u_tau):
        Re_tau = values * Re * h
        print(f'  Re_tau, {wall}: mean {Re_tau.mean():.1f}, range {Re_tau.min():.1f}-{Re_tau.max():.1f}')
    if args.check_only:
        return 0

    weights = np.array([end - start for start, end in kept], dtype=float)
    lines = [f'{args.tier} windows combined into the "combined" timestep (start, end, weight):']
    lines += [f'  {start} {end} {end - start}' for start, end in kept]
    for group in ut.VISU_GROUPS:
        paths = find_windows(xdmf_dir, args.tier, group)
        if not paths:
            continue
        absent = [end for _start, end in kept if end not in paths]
        if absent:
            print(f'{group}: no file for step(s) {absent}; not combined.')
            continue
        out = combine_group([paths[end] for _start, end in kept], weights, args.tier)
        print(f'{group}: wrote {out}')
        lines.append(f'{group}: {os.path.basename(out)}')
    record = os.path.join(xdmf_dir, f'domain1_{args.tier}_combined_windows.txt')
    with open(record, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Windows used are listed in {record}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
