"""FILL_EMPTY_DETECTED_ON (common/detected_on.py): empty silver detected_on -> the survey's one date
(e.g. N/02017/04002/RJ P1 C2: every table empty except master_pothole, 2026-01-28)."""
import pandas as pd
import pytest

from ris_kpi import config
from ris_kpi.common.silver import load_silver

SURVEY = {"Zone": "B", "Phase": "1", "Cycle": "2", "UPC": "N/1"}
OTHER = {"Zone": "B", "Phase": "1", "Cycle": "1", "UPC": "N/1"}


def _write(root, cycle, table, dates):
    folder = root / f"Zone=B/Phase=1/Cycle={cycle}/UPC=N_1/dlm_kpi_new"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [str(i) for i in range(len(dates))], "upc": "N/1", "phase": "1", "cycle": cycle,
                  "detected_on": dates}).to_parquet(folder / f"{table}.parquet")


@pytest.fixture
def silver(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FILL_EMPTY_DETECTED_ON", True)
    _write(tmp_path, "2", "master_roughness_parent", [None, "", None])
    _write(tmp_path, "2", "master_cracking_10m", [None, None])
    _write(tmp_path, "2", "master_pothole", ["2026-01-28 00:00:00", "2026-01-28"])
    _write(tmp_path, "2", "geometry_child", ["2020-01-01"])          # not a table of the run: not counted
    _write(tmp_path, "1", "master_roughness_parent", ["2025-05-05"])  # other survey folder: not counted
    return tmp_path


def test_empty_dates_get_the_survey_date(silver):
    df = load_silver(silver, "master_roughness_parent", scope=SURVEY)
    assert df["detected_on"].tolist() == ["2026-01-28"] * 3
    assert load_silver(silver, "master_cracking_10m", scope=SURVEY)["detected_on"].tolist() == ["2026-01-28"] * 2
    assert load_silver(silver, "master_pothole", scope=SURVEY)["detected_on"].tolist() == ["2026-01-28"] * 2
    assert load_silver(silver, "master_roughness_parent", scope=OTHER)["detected_on"].tolist() == ["2025-05-05"]


def test_rows_with_a_date_are_kept(silver):
    _write(silver, "2", "master_rutting_parent", ["2026-01-28", None])
    assert load_silver(silver, "master_rutting_parent", scope=SURVEY)["detected_on"].tolist() == ["2026-01-28"] * 2


def test_several_dates_stop_the_run(silver):
    _write(silver, "2", "master_rutting_parent", ["2026-02-02"])
    with pytest.raises(ValueError, match=r"several dates \['2026-01-28', '2026-02-02'\]"):
        load_silver(silver, "master_roughness_parent", scope=SURVEY)


def test_no_date_at_all_left_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FILL_EMPTY_DETECTED_ON", True)
    _write(tmp_path, "2", "master_roughness_parent", [None, None])
    assert load_silver(tmp_path, "master_roughness_parent", scope=SURVEY)["detected_on"].isna().all()


def test_setting_off_changes_nothing(silver, monkeypatch):
    monkeypatch.setattr(config, "FILL_EMPTY_DETECTED_ON", False)
    assert load_silver(silver, "master_roughness_parent", scope=SURVEY)["detected_on"].isna().sum() == 2


def test_on_s3(fake_s3, monkeypatch):
    monkeypatch.setattr(config, "FILL_EMPTY_DETECTED_ON", True)
    root = "s3://bucket/Silver"
    base = f"{root}/Zone=B/Phase=1/Cycle=2/UPC=N_1/dlm_kpi_new"
    fake_s3.put(f"{base}/master_roughness_parent.csv", "id,upc,phase,cycle,detected_on\n1,N/1,1,2,\n")
    fake_s3.put(f"{base}/master_pothole.csv", "id,upc,phase,cycle,detected_on\n1,N/1,1,2,2026-01-28\n")
    assert load_silver(root, "master_roughness_parent", scope=SURVEY)["detected_on"].tolist() == ["2026-01-28"]
