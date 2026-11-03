import contextlib
import io
import os
import tempfile

import numpy as np

from chapsim2_toolkit import combine_averages as ca
from chapsim2_toolkit import utils as ut

NY, NX = 40, 8
FIELDS = ca.CHECKED + ['pr', 'uuu111']


def write_window(case, step, fields):
    """One tsp_avg flow window in CHAPSim2's layout: an XDMF in 2_visu, a .bin per field in 1_data."""
    data_dir, visu_dir = os.path.join(case, '1_data'), os.path.join(case, '2_visu')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(visu_dir, exist_ok=True)
    geometry = ''
    for axis, n in (('x', NX + 1), ('y', NY + 1), ('zi1', 2)):
        path = os.path.join(data_dir, f'domain1_grid_{axis}.bin')
        with open(path, 'wb') as f:
            f.write(b'\0' * 4 + np.linspace(0.0, 1.0, n).tobytes())     # 4-byte record marker
        geometry += (f'<DataItem ItemType="Uniform" Dimensions="{n}" NumberType="Float" Precision="8" '
                     f'Format="Binary" Seek="4">../1_data/domain1_grid_{axis}.bin</DataItem>\n')
    attributes = ''
    for name, value in fields.items():
        np.asarray(value, dtype=np.float64).tofile(os.path.join(data_dir, f'domain1_tsp_avg_{name}_zi1_{step}.bin'))
        attributes += (f'<Attribute Name="tsp_avg_{name}" AttributeType="Scalar" Center="Cell">'
                       f'<DataItem ItemType="Uniform" NumberType="Float" Precision="8" Format="Binary" '
                       f'Dimensions="1 {NY} {NX}">../1_data/domain1_tsp_avg_{name}_zi1_{step}.bin</DataItem></Attribute>\n')
    with open(os.path.join(visu_dir, f'domain1_tsp_avg_flow_zi1_{step}.xdmf'), 'w') as f:
        f.write(f'<?xml version="1.0" ?>\n<Xdmf Version="3.0"><Domain>'
                f'<Grid Name="tsp_avg_flow_zi1" GridType="Uniform">'
                f'<Topology TopologyType="3DRectMesh" Dimensions="2 {NY + 1} {NX + 1}"/>'
                f'<Geometry GeometryType="VXVYVZ">{geometry}</Geometry>{attributes}</Grid></Domain></Xdmf>\n')


def window_fields(rng, offset=0.0, wall=1.0):
    """Raw moments of a channel-like window: U ~ 1, u'u' ~ 0.1, with sampling noise.
    `wall` scales U1 in the cells next to the walls."""
    noise = lambda: 0.002 * rng.standard_normal((1, NY, NX))
    u = [1.0 + offset + noise(), noise(), noise()]
    u[0][:, [0, -1], :] *= wall
    fields = {f'u{i + 1}': u[i] for i in range(3)}
    for ij in ('11', '12', '13', '22', '23', '33'):
        i, j = int(ij[0]) - 1, int(ij[1]) - 1
        fields[f'uu{ij}'] = u[i] * u[j] + (0.1 if i == j else -0.02) + noise()
    fields['pr'], fields['uuu111'] = noise(), u[0] ** 3 + noise()
    return fields


def run(case, *args):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        status = ca.main([case, '--Re', '180', *args])
    return status, printed.getvalue()


def test_a_transient_window_is_dropped_and_the_rest_combined_exactly():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as case:
        steps = [1000, 2000, 3000, 5000, 6000]
        windows = {1000: window_fields(rng), 2000: window_fields(rng, offset=0.3)}   # 2000: still in a transient
        windows.update({s: window_fields(rng) for s in steps[2:]})
        for step, fields in windows.items():
            write_window(case, step, fields)

        status, printed = run(case)
        assert status == 0, printed
        assert 'Window ending 1000 left out' in printed, 'its start is unknown'
        assert 'Converged over 2000-6000' in printed and 'left out the first 1' in printed, printed

        kept, weights = [3000, 5000, 6000], np.array([1000.0, 2000.0, 1000.0])
        meta, _ = ut.parse_xdmf_metadata(os.path.join(case, '2_visu', 'domain1_tsp_avg_flow_zi1_combined.xdmf'))
        for name in FIELDS:
            expected = sum(w * windows[s][name] for w, s in zip(weights, kept)) / weights.sum()
            assert np.allclose(ut._read_binary(meta[f'tsp_avg_{name}']), expected), name
        assert ut.find_available_timesteps(case)[-1] == 'combined', 'the toolkit lists it as a timestep'


def test_nothing_is_written_when_the_windows_disagree():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as case:
        for k, step in enumerate([1000, 2000, 3000, 4000]):
            write_window(case, step, window_fields(rng, offset=0.1 * k))                 # a steady drift
        status, printed = run(case, '--first-start', '0')
        assert status == 1 and 'Not converged' in printed, printed
        assert not any('combined' in name for name in os.listdir(os.path.join(case, '2_visu')))


def test_a_drift_in_wall_friction_alone_fails():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as case:
        for k, step in enumerate([1000, 2000, 3000, 4000]):
            write_window(case, step, window_fields(rng, wall=1 + 0.08 * k))  # only the wall cells change
        status, printed = run(case, '--first-start', '0')
        assert status == 0 and 'left out the first 2' in printed, 'the windows with the most friction drift go'

        windows = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
        visu = os.path.join(case, '2_visu')
        loaded = [ca.load_checked(os.path.join(visu, f'domain1_tsp_avg_flow_zi1_{end}.xdmf'), 'tsp_avg', 180.0, 'channel')
                  for _start, end in windows]
        scatter, drift = ca.convergence({name: np.stack([q[name] for q in loaded]) for name in loaded[0]}, windows)
        assert drift["u_tau"] > 0.05, "u_tau drifts by ~4% a window"
        assert max(drift[name] for name in drift if name != 'u_tau') < 0.05, 'U and R alone would pass'


def test_a_range_limits_the_windows_combined():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as case:
        for step in [1000, 2000, 3000, 4000, 5000]:
            write_window(case, step, window_fields(rng))
        status, printed = run(case, '--range', '2000', '4000')
        assert status == 0 and 'Converged over 2000-4000 (2 windows' in printed, printed
        with open(os.path.join(case, '2_visu', 'domain1_tsp_avg_combined_windows.txt')) as f:
            assert f.read().split('\n')[1:3] == ['  2000 3000 1000', '  3000 4000 1000']
        status, printed = run(case, '--range', '3000')
        assert status == 0 and 'Converged over 3000-5000 (2 windows' in printed, 'no end: to the last file'
