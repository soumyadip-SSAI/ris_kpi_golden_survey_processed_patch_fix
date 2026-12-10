"""FILL_EMPTY_DETECTED_ON (.env / environment, default True in this patch repo): silver rows with an empty detected_on get the survey's one date.

A survey = one silver folder Zone= / Phase= / Cycle= / UPC=. When a silver file read for the run has rows with an
empty detected_on, the detected_on values of every silver table the run uses (config.SURVEY_DATE_TABLES) in the same
survey folder are collected:
  exactly one date   the empty rows get it (logged as a warning, with the counts)
  several dates      error: which date the empty rows belong to is not known (the run stops)
  no date at all     left empty (logged as a warning)
Rows that have a detected_on are never changed. With the setting off, nothing is filled (as before).

A date given for the survey in config.DETECTED_ON_FILL_FILE (detected_on_fill.csv: zone, phase, cycle, upc,
detected_on; upc = the KPI upc, as in upc_to_run.csv) is used instead, also when the silver tables have no date (and
also with the setting off). When the survey's silver tables hold another date, the run stops (two dates in one
survey). E.g. N/02017/04002/RJ P1 C1: no detected_on in any silver table -> 2025-01-17.

Why: one survey = upc + phase + cycle + detected_on, so empty dates split a survey in two and break the joins
(e.g. N/02017/04002/RJ P1 C2: every table empty except master_pothole, 2026-01-28).
"""
import logging
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath

import pandas as pd

from ris_kpi import config
from ris_kpi.common import s3, upc_alias
from ris_kpi.common.io import local_file

log = logging.getLogger(__name__)

SUFFIXES = (".parquet", ".csv", ".xlsx")          # one copy per folder, in this order (as silver.one_per_folder)
_dates = {}                                        # survey folder -> sorted distinct dates (cached for the run)


def _parts(location):
    return PurePosixPath(str(location).replace("\\", "/")).parts


def _empty(series):
    return series.isna() | (series.astype("string").str.strip().fillna("") == "")


def survey_folder(location):
    """The survey folder of a silver file: its path up to the UPC=... folder (S3 URI or local path), or None."""
    text = str(location).replace("\\", "/")
    parts = text.split("/")
    for i, part in enumerate(parts):
        if part.startswith("UPC="):
            return "/".join(parts[:i + 1])
    return None


def _files(folder):
    """The silver files of SURVEY_DATE_TABLES under folder: {table: one location} (.parquet first)."""
    wanted = set(config.SURVEY_DATE_TABLES)
    if s3.is_s3_uri(folder):
        locations = s3.list_uris(folder)
    else:
        locations = [p for p in Path(folder).rglob("*") if p.is_file()] if Path(folder).exists() else []
    found = {}
    for loc in locations:
        name = PurePosixPath(_parts(loc)[-1])
        if name.stem in wanted and name.suffix.lower() in SUFFIXES:
            found.setdefault(name.stem, []).append(loc)
    return {t: sorted(locs, key=lambda l: SUFFIXES.index(PurePosixPath(_parts(l)[-1]).suffix.lower()))[0]
            for t, locs in found.items()}


def _read_dates(location):
    with local_file(location) as path:
        suffix = Path(path).suffix.lower()
        try:
            if suffix == ".parquet":
                col = pd.read_parquet(path, columns=["detected_on"])["detected_on"]
            elif suffix == ".xlsx":
                col = pd.read_excel(path, dtype=str, usecols=["detected_on"])["detected_on"]
            else:
                col = pd.read_csv(path, dtype=str, usecols=["detected_on"], encoding="utf-8-sig")["detected_on"]
        except (KeyError, ValueError):
            return set()                           # no detected_on column
    col = col[~_empty(col)].astype(str).str.strip().str[:10]
    return set(col)


def survey_dates(folder):
    """Distinct detected_on dates (yyyy-mm-dd) of the survey's silver tables, cached per folder; also logged."""
    if folder not in _dates:
        per_table = {t: _read_dates(loc) for t, loc in sorted(_files(folder).items())}
        _dates[folder] = sorted(set().union(*per_table.values())) if per_table else []
        log.info("detected_on in %s: %s", folder, "; ".join(
            f"{t} {sorted(d) or 'empty'}" for t, d in per_table.items()) or "no silver table found")
    return _dates[folder]


FILL_COLUMNS = ["zone", "phase", "cycle", "upc", "detected_on"]


def _id(value):
    value = str(value or "").strip()
    return value[:-2] if value.endswith(".0") else value


@lru_cache(maxsize=None)
def _given(path):
    """detected_on_fill.csv -> {(zone, phase, cycle, upc): 'yyyy-mm-dd'} (no file = {})."""
    path = Path(path)
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", skipinitialspace=True)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in FILL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing} (needed: {', '.join(FILL_COLUMNS)})")
    out = {}
    for r in df[FILL_COLUMNS].itertuples(index=False):
        zone, phase, cycle, upc, day = (str(v).strip() for v in r)
        if not any((zone, phase, cycle, upc, day)):
            continue
        if not all((zone, phase, cycle, upc)) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            raise ValueError(f"{path}: every row needs zone, phase, cycle, upc and detected_on as yyyy-mm-dd: {list(r)}")
        out[(zone, _id(phase), _id(cycle), upc.replace("_", "/").upper())] = day
    log.info("detected_on given (%s): %s", path.name, "; ".join(f"{k[3]} P{k[1]} C{k[2]} Zone {k[0]}: {v}"
                                                               for k, v in out.items()) or "none")
    return out


def given_date(location):
    """The date detected_on_fill.csv gives for the survey of a silver file (its Zone= / Phase= / Cycle= / UPC= folders;
    an aliased folder counts as its KPI upc), or None."""
    given = _given(str(config.DETECTED_ON_FILL_FILE))
    if not given:
        return None
    keys = {p.split("=", 1)[0]: p.split("=", 1)[1] for p in _parts(location) if "=" in p}
    if not all(k in keys for k in ("Zone", "Phase", "Cycle", "UPC")):
        return None
    upc = upc_alias.upc_for_path(location) or keys["UPC"].replace("_", "/")
    return given.get((keys["Zone"], _id(keys["Phase"]), _id(keys["Cycle"]), upc.upper()))


def fill_empty(df, location, name):
    """df read from location (one silver file): empty detected_on -> the date given in detected_on_fill.csv, else
    the survey's one date (see the module doc). Returns df."""
    if "detected_on" not in df.columns or df.empty:
        return df
    given = given_date(location)
    if given is None and not config.FILL_EMPTY_DETECTED_ON:
        return df
    empty = _empty(df["detected_on"])
    if not empty.any():
        return df
    folder = survey_folder(location)
    dates = survey_dates(folder) if folder else []
    if given is not None:
        other = [d for d in dates if d != given]
        if other:
            raise ValueError(f"{name}: {folder} has detected_on {other} in its silver tables, but {given} is given in "
                             f"{config.DETECTED_ON_FILL_FILE.name}: two dates in one survey")
        return _fill(df, empty, given, name, f"given in {config.DETECTED_ON_FILL_FILE.name}")
    if len(dates) > 1:
        raise ValueError(f"{name}: {int(empty.sum()):,} row(s) without detected_on in {folder}, and its silver tables "
                         f"have several dates {dates}: which one is not known (FILL_EMPTY_DETECTED_ON)")
    if not dates:
        log.warning("%s: %s row(s) without detected_on, and no date in any silver table of %s — left empty", name,
                    f"{int(empty.sum()):,}", folder)
        return df
    return _fill(df, empty, dates[0], name, "the survey's only date (FILL_EMPTY_DETECTED_ON)")


def _fill(df, empty, day, name, why):
    df = df.copy()
    df["detected_on"] = df["detected_on"].astype(object)
    df.loc[empty.to_numpy(), "detected_on"] = day
    log.warning("%s: detected_on empty on %s of %s row(s) -> %s, %s", name, f"{int(empty.sum()):,}", f"{len(df):,}",
                day, why)
    return df
