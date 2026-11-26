import contextlib
import io
import os
import tempfile

from chapsim2_toolkit import timestep_shift as ts


def make_files(folder, steps):
    """Generator files for both outlets and all three components, each holding its own name."""
    for step in steps:
        for outlet in ('outlet1', 'outlet2'):
            for variable in ('qx', 'qy', 'qz'):
                name = f'domain1_{outlet}_{variable}_{step}.bin'
                with open(os.path.join(folder, name), 'w') as f:
                    f.write(name)


def contents(folder):
    """{file name: the name it was created with}."""
    result = {}
    for name in os.listdir(folder):
        with open(os.path.join(folder, name)) as f:
            result[name] = f.read()
    return result


def run(folder, *args):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        status = ts.main([folder, '--yes', *args])
    return status, printed.getvalue()


def test_every_outlet_and_component_is_shifted():
    with tempfile.TemporaryDirectory() as folder:
        make_files(folder, [110000, 120000, 130000])
        status, printed = run(folder, '--shift', '-100000')
        assert status == 0 and 'Renamed 18 files.' in printed, printed
        assert contents(folder) == {
            f'domain1_{o}_{v}_{s - 100000}.bin': f'domain1_{o}_{v}_{s}.bin'
            for s in (110000, 120000, 130000) for o in ('outlet1', 'outlet2') for v in ('qx', 'qy', 'qz')}


def test_a_shift_smaller_than_the_spacing_renames_in_a_safe_order():
    for shift in (-10000, 10000):
        with tempfile.TemporaryDirectory() as folder:
            make_files(folder, [110000, 120000, 130000])
            status, printed = run(folder, '--shift', str(shift))
            assert status == 0, printed
            moved = contents(folder)
            assert len(moved) == 18, f'{shift}: no file was overwritten'
            assert all(new.endswith(f'_{int(old.rsplit("_", 1)[1][:-4]) + shift}.bin')
                       for new, old in moved.items()), shift


def test_nothing_is_renamed_onto_a_file_outside_the_set_or_below_zero():
    with tempfile.TemporaryDirectory() as folder:
        make_files(folder, [10000, 110000])
        before = contents(folder)
        status, printed = run(folder, '--shift', '-100000', '--range', '110000')
        assert status == 1 and 'Would overwrite' in printed, printed
        status, printed = run(folder, '--shift', '-20000')
        assert status == 1 and 'negative iteration' in printed, printed
        assert contents(folder) == before
