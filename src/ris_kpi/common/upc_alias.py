"""Surveys whose silver folder and / or WFM survey are filed under another UPC name than the one the KPIs are written
for (config.UPC_ALIAS_FILE, upc_aliases.csv in the project root; no file = no aliases):

    zone,phase,cycle,upc,silver_upc_folder,wfm_upc,master_upc
    B,1,1,N/02017/04002/RJ,N_02017_04002_RJ_N_02017_04003_GJ,N/02017/04001/GJ,
    A,2,1,N/03008/05001/HR,,N/02001/19005/DL,N/02001/19005/DL

The survey is listed in upc_to_run.csv under `upc` (N/02017/04002/RJ,1,1,B). Then:
  silver      read from <silver>/Zone=B/Phase=1/Cycle=1/UPC=<silver_upc_folder>/ instead of UPC=N_02017_04002_RJ;
              the upc column of every row read there is set to `upc` (whatever the files hold), so every KPI table
              and the output folder carry `upc`
  upc_id      master_upc_project.id of `upc` (as for any survey), or, when master_upc is filled, of master_upc: its
              master_upc_project row is copied under `upc` (id, length_km, lane_length_km), so upc_id and the UPC
              lengths come from master_upc while every KPI row keeps `upc` (apply_to_master, on every load)
  survey_id   wfm_survey_schedule.id of `wfm_upc` + phase + cycle, 'Survey Final Approved' (instead of `upc`'s)
  status      udm_defect_reference rows filed under a silver-side name of the survey (upc, the silver folder name and
              the upc values found in its silver files) count as `upc` when the statuses are matched. wfm_upc is not
              used here: the references come from the silver data, and wfm_upc can be another real project
Empty silver_upc_folder / wfm_upc / master_upc (column optional) = the usual one (same as upc), e.g. a survey whose silver is under its own upc and
only its WFM survey under another upc.
"""
import logging
from functools import lru_cache
from pathlib import Path, PurePosixPath

import pandas as pd

from ris_kpi import config

log = logging.getLogger(__name__)

COLUMNS = ["zone", "phase", "cycle", "upc", "silver_upc_folder", "wfm_upc"]
OPTIONAL_COLUMNS = ["master_upc"]

# upc values found in the silver files of an aliased folder: {normalised name: upc}, filled while reading silver
_seen_names = {}


def _upc(value):
    """'N_02017_04002_RJ' / ' n/02017/04002/rj ' -> 'N/02017/04002/RJ' (the form the lookups compare)."""
    return str(value or "").strip().replace("_", "/").upper()


def _id(value):
    value = str(value or "").strip()
    return value[:-2] if value.endswith(".0") else value


@lru_cache(maxsize=None)
def _read(path):
    path = Path(path)
    if not path.is_file():
        return ()
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", skipinitialspace=True)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing} (needed: {', '.join(COLUMNS)})")
    for c in OPTIONAL_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    rows = []
    for r in df[COLUMNS + OPTIONAL_COLUMNS].itertuples(index=False):
        zone, phase, cycle, upc, folder, wfm, master = (str(v).strip() for v in r)
        if not any((zone, phase, cycle, upc)):
            continue
        if not all((zone, phase, cycle, upc)):
            raise ValueError(f"{path}: every alias needs zone, phase, cycle and upc: {list(r)}")
        rows.append({"zone": zone, "phase": _id(phase), "cycle": _id(cycle), "upc": _upc(upc),
                     "silver_upc_folder": folder.replace("UPC=", "").replace("/", "_") or upc.replace("/", "_"),
                     "wfm_upc": _upc(wfm) or _upc(upc), "master_upc": _upc(master) or _upc(upc)})
    log.info("UPC aliases (%s): %s", path.name, "; ".join(
        f"{a['upc']} P{a['phase']} C{a['cycle']} Zone {a['zone']}: silver UPC={a['silver_upc_folder']}, "
        f"WFM {a['wfm_upc']}, master {a['master_upc']}" for a in rows) or "none")
    return tuple(rows)


def aliases():
    """The aliases of config.UPC_ALIAS_FILE (empty when the file does not exist)."""
    return list(_read(str(config.UPC_ALIAS_FILE)))


def find(zone, phase, cycle, upc):
    """The alias of one survey, or None."""
    key = (str(zone or "").strip(), _id(phase), _id(cycle), _upc(upc))
    for a in aliases():
        if (a["zone"], a["phase"], a["cycle"], a["upc"]) == key:
            return a
    return None


# --- silver ------------------------------------------------------------------------------------------------------

def silver_folder(scope):
    """'UPC=<silver_upc_folder>' for an aliased survey scope {"Zone", "Phase", "Cycle", "UPC"}, else None."""
    a = find(scope.get("Zone"), scope.get("Phase"), scope.get("Cycle"), scope.get("UPC"))
    return f"UPC={a['silver_upc_folder']}" if a else None


def upc_for_path(location):
    """The KPI upc of a silver file that lies in an aliased folder (Zone= / Phase= / Cycle= / UPC=<folder>), else
    None."""
    parts = set(PurePosixPath(str(location).replace("\\", "/")).parts)
    for a in aliases():
        if {f"Zone={a['zone']}", f"Phase={a['phase']}", f"Cycle={a['cycle']}",
                f"UPC={a['silver_upc_folder']}"} <= parts:
            return a["upc"]
    return None


def set_silver_upc(df, location, name):
    """df read from location: when it is an aliased folder, its upc column becomes the alias upc (the values it had
    are remembered as names of that survey, for the status match). Returns df."""
    target = upc_for_path(location)
    if target is None:
        return df
    before = sorted(set(df["upc"].dropna().astype(str).str.strip())) if "upc" in df.columns else []
    for value in before:
        if value:
            _seen_names[_upc(value)] = target
    df = df.copy()
    df["upc"] = target
    log.info("%s: silver folder of %s (alias) — upc %s -> %s", name, target, before or "(no upc column)", target)
    return df


# --- status match (udm_defect_reference.upc) ---------------------------------------------------------------------

def name_map():
    """{other name of an aliased survey (normalised): its upc}: the silver folder name and the upc values seen in its
    silver files (not wfm_upc: see the module doc)."""
    out = {}
    for a in aliases():
        if _upc(a["silver_upc_folder"]) != a["upc"]:
            out[_upc(a["silver_upc_folder"])] = a["upc"]
    out.update({k: v for k, v in _seen_names.items() if k != v})
    return out


def map_names(series):
    """Normalised upc values (as status._upc gives them) with the other names of an aliased survey replaced by its
    upc."""
    names = name_map()
    return series.replace(names) if names else series


# --- survey_id (wfm_survey_schedule) -----------------------------------------------------------------------------

def apply_to_survey_lookup(lookup):
    """lookup: _upc / _phase / _cycle / survey_id (common/db_ids._schedule_lookup). For every alias with another
    wfm_upc, the survey_id of wfm_upc + phase + cycle is used for upc + phase + cycle (replacing upc's own, if any)."""
    for a in aliases():
        if a["wfm_upc"] == a["upc"]:
            continue
        same = (lookup["_phase"] == a["phase"]) & (lookup["_cycle"] == a["cycle"])
        source = lookup[(lookup["_upc"].str.upper() == a["wfm_upc"]) & same]
        own = (lookup["_upc"].str.upper() == a["upc"]) & same
        if source.empty:
            log.warning("survey_id for %s P%s C%s: no 'Survey Final Approved' row for its WFM upc %s phase %s cycle %s",
                        a["upc"], a["phase"], a["cycle"], a["wfm_upc"], a["phase"], a["cycle"])
        else:
            log.info("survey_id for %s P%s C%s: %s from WFM upc %s (alias)%s", a["upc"], a["phase"], a["cycle"],
                     source["survey_id"].iloc[0], a["wfm_upc"],
                     f"; its own id {lookup.loc[own, 'survey_id'].iloc[0]} not used" if own.any() else "")
        lookup = pd.concat([lookup[~own.to_numpy()], source.assign(_upc=a["upc"])], ignore_index=True)
    return lookup


# --- upc_id + UPC lengths (master_upc_project) -------------------------------------------------------------------

def apply_to_master(master):
    """master_upc_project with, for every alias with another master_upc, a copy of master_upc's row under the alias
    upc (id, length_km, lane_length_km unchanged): the UPC filter, upc_id and the UPC lengths then find the survey
    under its own upc. A row the alias upc already has is replaced. Other rows untouched."""
    targets = {}
    for a in aliases():
        if a["master_upc"] != a["upc"]:
            targets.setdefault(a["upc"], a["master_upc"])
    if not targets or "upc" not in master.columns:
        return master
    norm = master["upc"].map(_upc)
    copies = []
    for upc, source in targets.items():
        rows = master[norm == source]
        if len(rows) != 1:
            log.warning("master_upc_project: %s row(s) for master_upc %s (alias of %s): upc_id not taken from it",
                        len(rows), source, upc)
            continue
        own = int((norm == upc).sum())
        copies.append(rows.assign(upc=upc))
        log.info("master_upc_project: %s takes the row of %s (alias): id %s, length_km %s, lane_length_km %s%s",
                 upc, source, rows["id"].iloc[0], rows["length_km"].iloc[0] if "length_km" in rows else "-",
                 rows["lane_length_km"].iloc[0] if "lane_length_km" in rows else "-",
                 f"; its own {own} row(s) not used" if own else "")
    if not copies:
        return master
    replaced = norm.isin({c["upc"].iloc[0] for c in copies})
    return pd.concat([master[~replaced.to_numpy()], *copies], ignore_index=True)
