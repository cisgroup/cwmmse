from cwmmse.physionet import diagnostic_label, load_index


def test_diagnostic_label():
    assert diagnostic_label("{'NORM': 100.0, 'SR': 0.0}") == "NORM"
    assert diagnostic_label("{'IMI': 100.0}") == "MI"
    assert diagnostic_label("{'ASMI': 50.0}") == "MI"
    assert diagnostic_label("{'STTC': 100.0}") == "other"


def test_load_index(tmp_path):
    csv = (
        "ecg_id,patient_id,scp_codes,filename_lr,filename_hr\n"
        "1,1,\"{'NORM': 100.0}\",records100/00000/00001_lr,records500/00000/00001_hr\n"
    )
    path = tmp_path / "ptbxl.csv"
    path.write_text(csv)
    df = load_index(path)
    assert list(df.columns) == ["ecg_id", "scp_codes", "filename_lr"]
    assert df["filename_lr"].iloc[0] == "records100/00000/00001_lr"
