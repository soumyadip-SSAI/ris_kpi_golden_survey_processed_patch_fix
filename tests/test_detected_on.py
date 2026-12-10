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


# --- a date given per survey (detected_on_fill.csv) ---------------------------------------------------------------

def _given(tmp_path, monkeypatch, rows):
    path = tmp_path / "detected_on_fill.csv"
    path.write_text("zone,phase,cycle,upc,detected_on\n" + "".join(f"{r}\n" for r in rows))
    monkeypatch.setattr(config, "DETECTED_ON_FILL_FILE", path)


def test_given_date_when_silver_has_none(tmp_path, monkeypatch):
    _write(tmp_path, "1", "master_roughness_parent", [None, ""])
    _write(tmp_path, "1", "master_pothole", [None])
    _write(tmp_path, "2", "master_roughness_parent", [None])         # other survey: not listed
    _given(tmp_path, monkeypatch, ["B,1.0,1,N_1,2025-01-17"])
    assert load_silver(tmp_path, "master_roughness_parent", scope=OTHER)["detected_on"].tolist() == ["2025-01-17"] * 2
    assert load_silver(tmp_path, "master_pothole", scope=OTHER)["detected_on"].tolist() == ["2025-01-17"]
    assert load_silver(tmp_path, "master_roughness_parent", scope=SURVEY)["detected_on"].isna().all()


def test_given_date_used_even_with_the_setting_off(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FILL_EMPTY_DETECTED_ON", False)
    _write(tmp_path, "1", "master_roughness_parent", [None])
    _given(tmp_path, monkeypatch, ["B,1,1,N/1,2025-01-17"])
    assert load_silver(tmp_path, "master_roughness_parent", scope=OTHER)["detected_on"].tolist() == ["2025-01-17"]


def test_given_date_conflicting_with_silver_stops(silver, monkeypatch):
    _given(silver, monkeypatch, ["B,1,2,N/1,2025-01-17"])              # silver of cycle 2 has 2026-01-28
    with pytest.raises(ValueError, match="two dates in one survey"):
        load_silver(silver, "master_roughness_parent", scope=SURVEY)


def test_given_date_same_as_silver_is_fine(silver, monkeypatch):
    _given(silver, monkeypatch, ["B,1,2,N/1,2026-01-28"])
    assert load_silver(silver, "master_roughness_parent", scope=SURVEY)["detected_on"].tolist() == ["2026-01-28"] * 3


def test_given_date_for_an_aliased_survey(tmp_path, monkeypatch):
    alias = tmp_path / "upc_aliases.csv"
    alias.write_text("zone,phase,cycle,upc,silver_upc_folder,wfm_upc\nB,1,1,N/9,N_9_N_8,N/7\n")
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", alias)
    folder = tmp_path / "Zone=B/Phase=1/Cycle=1/UPC=N_9_N_8/dlm_kpi_new"
    folder.mkdir(parents=True)
    pd.DataFrame({"id": ["1"], "upc": ["x"], "phase": ["1"], "cycle": ["1"], "detected_on": [None]}).to_parquet(
        folder / "master_roughness_parent.parquet")
    _given(tmp_path, monkeypatch, ["B,1,1,N/9,2025-01-17"])
    df = load_silver(tmp_path, "master_roughness_parent", scope={"Zone": "B", "Phase": "1", "Cycle": "1", "UPC": "N/9"})
    assert df["detected_on"].tolist() == ["2025-01-17"] and df["upc"].tolist() == ["N/9"]


def test_bad_given_date_is_an_error(tmp_path, monkeypatch):
    _write(tmp_path, "1", "master_roughness_parent", [None])
    _given(tmp_path, monkeypatch, ["B,1,1,N/1,17-01-2025"])
    with pytest.raises(ValueError, match="yyyy-mm-dd"):
        load_silver(tmp_path, "master_roughness_parent", scope=OTHER)
