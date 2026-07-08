import numpy as np

from cwmmse.cyclones import load_ibtracs

_SAMPLE = """SID,SEASON,BASIN,ISO_TIME,LAT,LON
,Year,,,degrees_north,degrees_east
A1,1995,NA,1995-08-01 00:00:00,15.0,-40.0
A1,1995,NA,1995-08-01 03:00:00,15.5,-41.0
B2,2010,NA,2010-09-01 00:00:00,20.0,-50.0
B2,2010,NA,2010-09-01 03:00:00,20.4,-50.6
B2,2010,NA,2010-09-01 06:00:00, ,
"""


def test_load_ibtracs_filters_and_normalizes(tmp_path):
    path = tmp_path / "ibtracs.NA.csv"
    path.write_text(_SAMPLE)
    df = load_ibtracs(path, min_season=2000)
    assert set(df["sid"]) == {"B2"}
    assert len(df) == 2
    assert list(df.columns) == ["sid", "basin", "time", "time_s", "lat", "lon"]
    assert np.isclose(df["lat"].iloc[0], 20.0)
    assert df["time_s"].iloc[1] > df["time_s"].iloc[0]
