#!/usr/bin/env python3
"""
Shift the iteration label of turbulence-generator inflow files.

The generator writes one file per outlet plane and velocity component at each
saved iteration, e.g. domain1_outlet1_qx_60000.bin. This renames every such
file in a folder (or only those within --range) by adding --shift to the
iteration, keeping the outlet and variable: with --shift -100000,
domain1_outlet2_qy_110000.bin becomes domain1_outlet2_qy_10000.bin.

The planned renames are listed and confirmed before anything changes. A rename
that would overwrite a file outside the set, or give a negative iteration,
stops the whole run.

Usage:
    python -m chapsim2_toolkit.timestep_shift FOLDER --shift -100000 [--range START [END]] [--yes]
"""

import argparse
import math
import os
import re

#: domain1_<outlet>_<variable>_<iteration>.bin, e.g. domain1_outlet1_qx_60000.bin
FILE_RE = re.compile(r'^domain1_(outlet\d+)_(\w+?)_(\d+)\.bin$')


def plan_renames(folder, shift, lo=-math.inf, hi=math.inf):
    """(old name, new name) for every generator file with an iteration in [lo, hi],
    ordered so that no file is renamed onto one still waiting to be renamed."""
    renames = []
    for name in os.listdir(folder):
        match = FILE_RE.match(name)
        if match and lo <= int(match.group(3)) <= hi:
            outlet, variable, step = match.group(1), match.group(2), int(match.group(3))
            if step + shift < 0:
                raise ValueError(f'{name} would get a negative iteration ({step + shift}).')
            renames.append((step, name, f'domain1_{outlet}_{variable}_{step + shift}.bin'))
    # Shifting down, take the lowest iteration first, so each target has
    # already been vacated if it was itself in the set; shifting up, the highest.
    renames.sort(reverse=shift > 0)
    sources = {old for _step, old, _new in renames}
    clashes = [new for _step, _old, new in renames if new not in sources and os.path.exists(os.path.join(folder, new))]
    if clashes:
        raise ValueError(f"Would overwrite {', '.join(sorted(clashes))}, which are not being renamed.")
    return [(old, new) for _step, old, new in renames]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('folder', help='folder holding the domain1_outlet*_q*_<iteration>.bin files')
    parser.add_argument('--shift', type=int, required=True,
                        help='added to every iteration, e.g. -100000 turns 110000 into 10000')
    parser.add_argument('--range', type=int, nargs='+', metavar='STEP',
                        help='START [END]: only files with iterations from START to END, '
                             'or from START on (default all)')
    parser.add_argument('--yes', action='store_true', help='rename without asking')
    args = parser.parse_args(argv)
    if args.range and len(args.range) > 2:
        parser.error('--range takes a start step and, optionally, an end step.')
    lo, hi = (args.range + [math.inf])[:2] if args.range else (-math.inf, math.inf)

    try:
        renames = plan_renames(args.folder, args.shift, lo, hi)
    except ValueError as error:
        print(f'Nothing renamed: {error}')
        return 1
    if not renames:
        print(f'No domain1_outlet*_<variable>_<iteration>.bin files to rename in {args.folder}.')
        return 1

    for old, new in renames:
        print(f'  {old} -> {new}')
    if not args.yes:
        try:
            answer = input(f'Rename these {len(renames)} files? [y/N] ')
        except EOFError:          # no terminal to answer from, as in a batch job
            print('\nNothing renamed: no answer could be read. Use --yes to rename without asking.')
            return 1
        if answer.strip().lower() != 'y':
            print('Nothing renamed.')
            return 1
    for old, new in renames:
        os.rename(os.path.join(args.folder, old), os.path.join(args.folder, new))
    print(f'Renamed {len(renames)} files.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
