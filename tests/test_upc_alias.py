"""UPC aliases (common/upc_alias.py): the KPIs of N/02017/04002/RJ from the silver folder
UPC=N_02017_04002_RJ_N_02017_04003_GJ, with the survey_id of the WFM survey N/02017/04001/GJ."""
import pandas as pd
import pytest

from ris_kpi import config
from ris_kpi.common import upc_alias
from ris_kpi.common.db_ids import survey_id_lookup
from ris_kpi.common.silver import find_silver_files, load_silver
from ris_kpi.common.surveys import output_dir
from ris_kpi.ris_view.status import add_status, case_status

RJ, GJ_WFM, FOLDER = "N/02017/04002/RJ", "N/02017/04001/GJ", "N_02017_04002_RJ_N_02017_04003_GJ"
SURVEY = {"Zone": "B", "Phase": "1", "Cycle": "1", "UPC": RJ}
ALIASES = ("zone,phase,cycle,upc,silver_upc_folder,wfm_upc\n"
           f"B,1,1,{RJ},{FOLDER},{GJ_WFM}\nB,1.0,2,{RJ},UPC={FOLDER},{GJ_WFM}\n")
CSV = "id,defect_id,upc,phase,cycle,detected_on\n7,d7,N/02017/04002/RJ_N/02017/04003/GJ,1,1,2026-01-01\n" \
      "8,,N/02017/04002/RJ_N/02017/04003/GJ,1,1,2026-01-01\n"


@pytest.fixture
def aliased(tmp_path, monkeypatch):
    path = tmp_path / "upc_aliases.csv"
    path.write_text(ALIASES)
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", path)
    silver = tmp_path / "silver"
    for cycle in ("1", "2"):
        folder = silver / f"Zone=B/Phase=1/Cycle={cycle}/UPC={FOLDER}/dlm_kpi_new"
        folder.mkdir(parents=True)
        (folder / "master_roughness_parent.csv").write_text(CSV.replace(",1,1,", f",1,{cycle},"))
    other = silver / "Zone=B/Phase=1/Cycle=1/UPC=N_02017_04002_RJ/dlm_kpi_new"     # must not be read
    other.mkdir(parents=True)
    (other / "master_roughness_parent.csv").write_text(CSV)
    return silver


def test_aliases_read_and_found(aliased):
    a = upc_alias.find("B", "1.0", "2", "n_02017_04002_rj")
    assert a["silver_upc_folder"] == FOLDER and a["wfm_upc"] == GJ_WFM
    assert upc_alias.find("B", "1", "3", RJ) is None and upc_alias.find("A", "1", "1", RJ) is None


def test_no_alias_file_means_no_alias(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", tmp_path / "missing.csv")
    assert upc_alias.aliases() == [] and upc_alias.name_map() == {}


def test_silver_read_from_the_alias_folder_with_the_kpi_upc(aliased):
    files = find_silver_files(aliased, "master_roughness_parent", SURVEY)
    assert len(files) == 1 and f"UPC={FOLDER}" in str(files[0]) and "Cycle=1" in str(files[0])
    df = load_silver(aliased, "master_roughness_parent", scope=SURVEY)
    assert df["upc"].tolist() == [RJ, RJ] and df["cycle"].tolist() == ["1", "1"]
    both = load_silver(aliased, "master_roughness_parent", scope=[SURVEY, {**SURVEY, "Cycle": "2"}])
    assert sorted(both["cycle"]) == ["1", "1", "2", "2"] and set(both["upc"]) == {RJ}


def test_output_folder_keeps_the_kpi_upc(aliased):
    assert str(output_dir(SURVEY, "out")).replace("\\", "/").endswith("Zone=B/Phase=1/Cycle=1/UPC=N_02017_04002_RJ")


def test_survey_id_from_the_wfm_upc(aliased):
    wfm = pd.DataFrame({"id": ["gj11", "gj12", "rj11", "gj21"],
                        "upc": [GJ_WFM, GJ_WFM, RJ, GJ_WFM], "survey_phase": ["1", "1", "1", "2"],
                        "survey_cycle": ["1", "2", "1", "1"], "current_status": ["Survey Final Approved"] * 4})
    out = survey_id_lookup(wfm)
    got = {(u, p, c): s for u, p, c, s in zip(out["_upc"], out["_phase"], out["_cycle"], out["survey_id"])}
    assert got[(RJ, "1", "1")] == "gj11"            # the WFM upc's id replaces RJ's own
    assert got[(RJ, "1", "2")] == "gj12"
    assert got[(GJ_WFM, "2", "1")] == "gj21"         # the WFM upc itself is unchanged
    assert (RJ, "2", "1") not in got                 # phase 2 is not aliased


def test_survey_id_empty_when_the_wfm_upc_is_not_approved(aliased):
    wfm = pd.DataFrame({"id": ["rj11"], "upc": [RJ], "survey_phase": ["1"], "survey_cycle": ["1"],
                        "current_status": ["Survey Final Approved"]})
    out = survey_id_lookup(wfm)
    assert out[(out["_upc"] == RJ) & (out["_cycle"] == "1")].empty   # RJ's own id is not used


@pytest.mark.parametrize("ref_upc", [RJ, "N_02017_04002_RJ_N_02017_04003_GJ", "N/02017/04002/RJ_N/02017/04003/GJ"])
def test_status_matches_references_filed_under_any_name(aliased, ref_upc):
    silver = load_silver(aliased, "master_roughness_parent", scope=SURVEY)
    ref = pd.DataFrame({"id": ["r7"], "defect_collection": ["roughness_parent"], "defect_id": ["d7"],
                        "upc": [ref_upc]})
    cases = case_status(pd.DataFrame({"defect_reference_id": ["r7"], "current_status": ["CLOSED"]}))
    out = add_status(silver, "roughness_parent", ref, cases, silver_key="defect_id")
    assert out["defect_reference_id"].tolist()[0] == "r7" and out["final_status"].tolist() == ["Closed", "Open"]
    assert out["upc"].tolist() == [RJ, RJ]


def test_other_upcs_untouched(aliased):
    ref = pd.DataFrame({"id": ["r7"], "defect_collection": ["roughness_parent"], "defect_id": ["d7"],
                        "upc": ["N/99999/00001/XX"]})
    silver = pd.DataFrame({"id": ["7"], "defect_id": ["d7"], "upc": [RJ]})
    cases = case_status(pd.DataFrame({"defect_reference_id": ["r7"], "current_status": ["CLOSED"]}))
    out = add_status(silver, "roughness_parent", ref, cases, silver_key="defect_id")
    assert out["final_status"].tolist() == ["Open"]   # another UPC's reference does not match


def test_status_does_not_use_the_wfm_upc(aliased):
    """The WFM upc can be another real project: its references must not count as the survey's."""
    silver = load_silver(aliased, "master_roughness_parent", scope=SURVEY)
    ref = pd.DataFrame({"id": ["r7"], "defect_collection": ["roughness_parent"], "defect_id": ["d7"],
                        "upc": [GJ_WFM]})
    cases = case_status(pd.DataFrame({"defect_reference_id": ["r7"], "current_status": ["CLOSED"]}))
    out = add_status(silver, "roughness_parent", ref, cases, silver_key="defect_id")
    assert out["final_status"].tolist() == ["Open", "Open"]


def test_wfm_only_alias(tmp_path, monkeypatch):
    """Silver under the survey's own upc (silver_upc_folder empty), only survey_id from another WFM upc."""
    path = tmp_path / "upc_aliases.csv"
    path.write_text("zone,phase,cycle,upc,silver_upc_folder,wfm_upc\nA,1,1,N/05012/04004/PB,,N/05012/04001/PB\n"
                    "A,1,2,N/05012/04004/PB,,N/05012/02006/PB\n")
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", path)
    folder = tmp_path / "silver/Zone=A/Phase=1/Cycle=1/UPC=N_05012_04004_PB"
    folder.mkdir(parents=True)
    (folder / "master_pothole.csv").write_text("id,upc,phase,cycle,detected_on\n1,N/05012/04004/PB,1,1,2026-01-01\n")
    one = {"Zone": "A", "Phase": "1", "Cycle": "1", "UPC": "N/05012/04004/PB"}
    assert load_silver(tmp_path / "silver", "master_pothole", scope=one)["upc"].tolist() == ["N/05012/04004/PB"]
    assert upc_alias.name_map() == {}
    wfm = pd.DataFrame({"id": ["w1", "w2", "own2"], "upc": ["N/05012/04001/PB", "N/05012/02006/PB", "N/05012/04004/PB"],
                        "survey_phase": ["1", "1", "1"], "survey_cycle": ["1", "2", "2"],
                        "current_status": ["Survey Final Approved"] * 3})
    out = survey_id_lookup(wfm)
    got = {(u, c): s for u, c, s in zip(out["_upc"], out["_cycle"], out["survey_id"])}
    assert got[("N/05012/04004/PB", "1")] == "w1" and got[("N/05012/04004/PB", "2")] == "w2"


MASTER_ALIASES = ("zone,phase,cycle,upc,silver_upc_folder,wfm_upc,master_upc\n"
                  "A,2,1,N/03008/05001/HR,,N/02001/19005/DL,N/02001/19005/DL\n"
                  "A,2,2,N/05012/01018/PB,,N/05012/01005/PB,n_05012_01005_pb\n")
MASTER = pd.DataFrame({"id": ["dl", "pb", "x"], "upc": ["N/02001/19005/DL", "N/05012/01005/PB", "N/01001/01001/XX"],
                       "length_km": ["10.5", "20", "1"], "lane_length_km": ["42", "80", "4"]})


@pytest.fixture
def master_aliased(tmp_path, monkeypatch):
    path = tmp_path / "upc_aliases.csv"
    path.write_text(MASTER_ALIASES)
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", path)
    return tmp_path


def test_master_upc_read(master_aliased):
    a = upc_alias.find("A", "2", "1", "N/03008/05001/HR")
    assert a["master_upc"] == "N/02001/19005/DL" and a["silver_upc_folder"] == "N_03008_05001_HR"
    assert upc_alias.find("A", "2", "2", "N/05012/01018/PB")["master_upc"] == "N/05012/01005/PB"


def test_master_row_copied_under_the_survey_upc(master_aliased):
    out = upc_alias.apply_to_master(MASTER)
    got = out.set_index("upc")
    assert got.loc["N/03008/05001/HR", "id"] == "dl" and got.loc["N/03008/05001/HR", "lane_length_km"] == "42"
    assert got.loc["N/05012/01018/PB", "id"] == "pb" and got.loc["N/05012/01018/PB", "length_km"] == "20"
    # the source rows stay, others untouched
    assert got.loc["N/02001/19005/DL", "id"] == "dl" and got.loc["N/01001/01001/XX", "id"] == "x"
    assert len(out) == 5


def test_master_upc_through_load_db_tables_and_upc_id(master_aliased, tmp_path):
    from ris_kpi.common.db_ids import upc_lookup
    from ris_kpi.common.db_tables import load_db_tables
    db = tmp_path / "db"
    db.mkdir()
    MASTER.to_csv(db / "master_upc_project.csv", index=False)
    master = load_db_tables(db, ["master_upc_project"])["master_upc_project"]
    lk = upc_lookup(master, "upc_id").set_index("upc")["upc_id"]
    assert lk["N/03008/05001/HR"] == "dl" and lk["N/05012/01018/PB"] == "pb"


def test_master_upc_missing_source_leaves_master_alone(tmp_path, monkeypatch):
    path = tmp_path / "upc_aliases.csv"
    path.write_text("zone,phase,cycle,upc,silver_upc_folder,wfm_upc,master_upc\nA,1,1,N/01007/04002/DL,,,N/09999/09999/ZZ\n")
    monkeypatch.setattr(config, "UPC_ALIAS_FILE", path)
    assert upc_alias.apply_to_master(MASTER).equals(MASTER)


def test_six_column_file_still_read(aliased):
    assert upc_alias.find("B", "1", "1", RJ)["master_upc"] == RJ
    assert upc_alias.apply_to_master(MASTER).equals(MASTER)
