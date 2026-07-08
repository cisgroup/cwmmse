import numpy as np

from cwmmse.orbits import orbit_segments, parse_tle

_ISS = (
    "ISS (ZARYA)\n"
    "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991\n"
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482\n"
)


def test_parse_tle_three_line(tmp_path):
    path = tmp_path / "iss.tle"
    path.write_text(_ISS)
    tles = parse_tle(path)
    assert len(tles) == 1
    assert tles[0][0] == "ISS (ZARYA)"
    assert tles[0][1].startswith("1 25544")
    assert tles[0][2].startswith("2 25544")


def test_orbit_segments_shape_and_leo_speed(tmp_path):
    path = tmp_path / "iss.tle"
    path.write_text(_ISS)
    segs = orbit_segments(parse_tle(path), n_steps=30, step_seconds=60.0)
    assert len(segs) == 1
    assert segs[0].shape == (30, 3)
    assert np.isfinite(segs[0]).all()
    speed = np.linalg.norm(segs[0], axis=1)
    assert np.all((speed > 6.5) & (speed < 8.5))
