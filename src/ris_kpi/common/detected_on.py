"""FILL_EMPTY_DETECTED_ON (.env / environment, default True in this patch repo): silver rows with an empty detected_on get the survey's one date.

A survey = one silver folder Zone= / Phase= / Cycle= / UPC=. When a silver file read for the run has rows with an
empty detected_on, the detected_on values of every silver table the run uses (config.SURVEY_DATE_TABLES) in the same
survey folder are collected:
  exactly one date   the empty rows get it (logged as a warning, with the counts)
  several dates      error: which date the empty rows belong to is not known (the run stops)
  no date at all     left empty (logged as a warning)
Rows that have a detected_on are never changed. With the setting off, nothing is filled (as before).

Why: one survey = upc + phase + cycle + detected_on, so empty dates split a survey in two and break the joins
(e.g. N/02017/04002/RJ P1 C2: every table empty except master_pothole, 2026-01-28).
"""
import logging
from pathlib import Path, PurePosixPath

import pandas as pd

from ris_kpi import config
from ris_kpi.common import s3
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


def fill_empty(df, location, name):
    """df read from location (one silver file): empty detected_on -> the survey's one date (see the module doc).
    Returns df."""
    if not config.FILL_EMPTY_DETECTED_ON or "detected_on" not in df.columns or df.empty:
        return df
    empty = _empty(df["detected_on"])
    if not empty.any():
        return df
    folder = survey_folder(location)
    dates = survey_dates(folder) if folder else []
    if len(dates) > 1:
        raise ValueError(f"{name}: {int(empty.sum()):,} row(s) without detected_on in {folder}, and its silver tables "
                         f"have several dates {dates}: which one is not known (FILL_EMPTY_DETECTED_ON)")
    if not dates:
        log.warning("%s: %s row(s) without detected_on, and no date in any silver table of %s — left empty", name,
                    f"{int(empty.sum()):,}", folder)
        return df
    df = df.copy()
    df["detected_on"] = df["detected_on"].astype(object)
    df.loc[empty.to_numpy(), "detected_on"] = dates[0]
    log.warning("%s: detected_on empty on %s of %s row(s) -> %s, the survey's only date (FILL_EMPTY_DETECTED_ON)",
                name, f"{int(empty.sum()):,}", f"{len(df):,}", dates[0])
    return df
