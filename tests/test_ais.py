from cwmmse.ais import load_ais_csv, vessel_category


def test_vessel_category_mapping():
    assert vessel_category(70) == "cargo"
    assert vessel_category(85) == "tanker"
    assert vessel_category(30) == "fishing"
    assert vessel_category(31) == "towing"
    assert vessel_category(60) == "passenger"
    assert vessel_category("not-a-number") == "other"


def test_load_ais_csv_normalizes(tmp_path):
    csv = (
        "MMSI,BaseDateTime,LAT,LON,SOG,COG,VesselType\n"
        "111,2022-07-01T00:00:00,33.7,-118.2,12.0,90.0,70\n"
        "111,2022-07-01T00:01:00,33.7,-118.1,12.0,90.0,70\n"
        "222,2022-07-01T00:00:00,33.5,-118.3,3.0,180.0,30\n"
    )
    path = tmp_path / "ais.csv"
    path.write_text(csv)
    df = load_ais_csv(path)
    assert {"id", "time", "time_s", "lat", "lon", "category"} <= set(df.columns)
    assert df[df["id"] == 111]["category"].iloc[0] == "cargo"
    assert df[df["id"] == 222]["category"].iloc[0] == "fishing"
