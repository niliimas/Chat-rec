# /content/recsys_unified.py — v1.9 (v24-aligned: engine API for LLM orchestrator)
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import json
import time
import math
import importlib.util
from dataclasses import dataclass
from typing import Any, Optional, Dict, Iterable, Tuple, List
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# ============================================================
# Safe LightFM import guard — enables module import without lightfm
# ============================================================
LIGHTFM_AVAILABLE = False
_LF_IMPORT_ERR = None
try:
    from lightfm import LightFM as _LightFM
    from lightfm.data import Dataset as _Dataset
    LIGHTFM_AVAILABLE = True
except Exception as _e_lfm:
    _LightFM = None
    _Dataset = None
    _LF_IMPORT_ERR = _e_lfm

def _get_LightFM():
    if not LIGHTFM_AVAILABLE:
        raise ImportError(f"_get_LightFM() unavailable: {_LF_IMPORT_ERR!r}")
    return _LightFM

def _get_Dataset():
    if not LIGHTFM_AVAILABLE:
        raise ImportError(f"lightfm.data.Dataset unavailable: {_LF_IMPORT_ERR!r}")
    return _Dataset

# ============================================================
# Paper-aligned fixed LightFM helper (lazy import from file)
# ============================================================
if "/content" not in os.sys.path:
    os.sys.path.insert(0, "/content")

try:
    import lightfm_chatrec_paper_fixed as LFP
except ModuleNotFoundError:
    LFP_PATH = "/content/lightfm_chatrec_paper_fixed.py"
    if not os.path.exists(LFP_PATH):
        raise ModuleNotFoundError(
            "lightfm_chatrec_paper_fixed not found. Ensure /content/lightfm_chatrec_paper_fixed.py exists."
        )
    spec = importlib.util.spec_from_file_location("lightfm_chatrec_paper_fixed", LFP_PATH)
    LFP = importlib.util.module_from_spec(spec)
    os.sys.modules["lightfm_chatrec_paper_fixed"] = LFP
    spec.loader.exec_module(LFP)

# ============================================================
# Globals
# ============================================================
CAND_K = 20
MIN_CAND = 40
SOFT_MIN = 10  # retained for compatibility elsewhere; not used in hard_filter_rows

# ============================================================
# Year utils
# ============================================================
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

def _extract_year_from_title(title: str) -> Optional[int]:
    t = str(title or "")
    m = _YEAR_RE.search(t)
    return int(m.group(0)) if m else None

def _attach_year_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cand = None

    if "release_year" in d.columns:
        cand = pd.to_numeric(d["release_year"], errors="coerce")
    elif "year" in d.columns:
        cand = pd.to_numeric(d["year"], errors="coerce")
    elif "release_date" in d.columns:
        cand = pd.to_numeric(d["release_date"].astype(str).str.slice(0, 4), errors="coerce")
    elif "premiered" in d.columns:
        cand = pd.to_numeric(d["premiered"].astype(str).str.slice(0, 4), errors="coerce")

    if cand is None:
        cand = pd.Series(pd.NA, index=d.index, dtype="float")

    need_idx = cand.isna()
    if "title" in d.columns and need_idx.any():
        extracted = d.loc[need_idx, "title"].apply(_extract_year_from_title).astype("float")
        cand.loc[need_idx] = extracted

    d["year_int"] = pd.Series(cand, index=d.index).astype("Int64")
    d["year"] = d["year_int"].astype("Int64").astype("string").fillna("")
    return d

def _safe_year_from_row(r: dict, *, return_flag: bool = False) -> Optional[int] | Tuple[Optional[int], bool]:
    """Parse year from multiple fields or title; return year or (year, has_year) if return_flag=True."""
    def _normalize_to_year(val) -> tuple[Optional[int], bool]:
        if isinstance(val, (int, float)):
            y = int(val)
            return (y, True) if 1800 <= y <= 2100 else (None, False)
        s = str(val).strip()
        if not s:
            return None, False
        try:
            y = int(float(s))
            if 1800 <= y <= 2100:
                return y, True
        except Exception:
            pass
        if len(s) >= 4 and s[:4].isdigit():
            try:
                y = int(s[:4])  # e.g. "1996-09-01"
                if 1800 <= y <= 2100:
                    return y, True
            except Exception:
                pass
        m = re.search(r"\b(18|19|20)\d{2}\b", s)
        if m:
            try:
                y = int(m.group(0))
                if 1800 <= y <= 2100:
                    return y, True
            except Exception:
                pass
        return None, False

    for key in ("year_int", "year", "release_year", "release_date", "premiered", "date"):
        v = r.get(key)
        if v is None:
            continue
        y, ok = _normalize_to_year(v)
        if ok:
            return (y, True) if return_flag else y

    title = str(r.get("title") or "").strip()
    if title:
        y, ok = _normalize_to_year(title)
        if ok:
            return (y, True) if return_flag else y

    return (None, False) if return_flag else None

# ============================================================
# Genre/keyword dictionaries
# ============================================================
_KW_CANON_MAP = {
    "heist": ["heist","bank robbery","robbery","bank heist","robberies","heists","armored truck","caper","burglary","crew","mastermind"],
    "time travel": ["time travel","time-travel","timetravel","time machine","go back in time","time loop","temporal","timeline","paradox"],
    "post apocalyptic": ["post apocalyptic","post-apocalyptic","postapocalyptic","post apocalypse","after the apocalypse"],
    "supernatural": ["supernatural","paranormal","occult","magic","witch","witchcraft"],
    "ghost": ["ghost","ghosts","haunted","haunting"],
    "vampire": ["vampire","vampires"],
    "zombie": ["zombie","zombies","undead"],
    "werewolf": ["werewolf","werewolves"],
    "serial killer": ["serial killer","serial killers","serial-killer","serial murder"],
    "espionage": ["espionage","spy","spies","spying","intelligence agency"],
    "mafia": ["mafia","gangster","gangsters","organized crime","mob"],
    "courtroom": ["courtroom","trial","court drama","legal thriller"],
    "revenge": ["revenge","vengeance","payback"],
    "alien": ["alien","aliens","extraterrestrial","ufo","first contact"],
    "space": ["space","spaceship","space ship","space travel","space mission"],
    "ai": ["ai","artificial intelligence","robot","robots","android","machine intelligence"],
}

_GEN_SYNONYMS = {
    "action": ["action", "actions"],
    "adventure": ["adventure", "adventures"],
    "animation": ["animation", "animated"],
    "comedy": ["comedy", "comedies"],
    "crime": ["crime", "criminal"],
    "documentary": ["documentary", "documentaries", "doc"],
    "drama": ["drama", "dramas"],
    "fantasy": ["fantasy", "fantasies"],
    "film-noir": ["film noir", "film-noir", "noir"],
    "horror": ["horror", "horrors"],
    "musical": ["musical", "musicals"],
    "mystery": ["mystery", "mysteries"],
    "romance": ["romance", "romances", "romantic"],
    "sci-fi": ["sci fi", "sci-fi", "science fiction", "science-fiction", "scifi"],
    "thriller": ["thriller", "thrillers"],
    "war": ["war", "warfare"],
    "western": ["western", "westerns"],
    "family": ["family", "children", "children's", "kids", "kid friendly", "kid-friendly"],
}
_GEN_TERM2CANON = {}
for canon, terms in _GEN_SYNONYMS.items():
    for t in terms + [canon]:
        _GEN_TERM2CANON[t.lower()] = canon
_GEN_ALL_TERMS = sorted(_GEN_TERM2CANON.keys(), key=len, reverse=True)
_GEN_TERMS_RE = re.compile(r"\b(" + "|".join(map(re.escape, _GEN_ALL_TERMS)) + r")\b", re.I)

_KEYWORD_TO_GENRES = {
    "heist": {"crime","thriller","action"},
    "spy": {"thriller","action"},
    "detective": {"mystery","crime","thriller"},
    "courtroom": {"drama","crime"},
    "psychological": {"thriller","drama"},
    "slow-burn": {"thriller","drama"},
    "slow burn": {"thriller","drama"},
    "time travel": {"sci-fi"},
    "time-travel": {"sci-fi"},
    "post-apocalyptic": {"sci-fi","thriller"},
    "post apocalyptic": {"sci-fi","thriller"},
    "zombie": {"horror","thriller"},
    "vampire": {"horror","fantasy"},
    "ghost": {"horror","fantasy"},
    "supernatural": {"horror","fantasy"},
    "animated": {"animation","family"},
    "friendship": {"family","animation","drama"},
    "biopic": {"drama"},
    "sports": {"drama"},
}

def _kw_norm(s: str) -> str:
    return re.sub(r"[\s\-]+", " ", (s or "").strip().lower())

_VAR2CANON = {}
for _canon, _vars in _KW_CANON_MAP.items():
    for _v in _vars:
        _VAR2CANON[_kw_norm(_v)] = _canon

def _kw_variants(s: str) -> list:
    s = str(s or "").lower().strip()
    out = {s}
    if " " in s: out.add(s.replace(" ", "-"))
    if "-" in s: out.add(s.replace("-", " "))
    return sorted(out)

def _canon_gen(g: str) -> str:
    g0 = (str(g) or "").strip().lower()
    if not g0: return g0
    if g0 in _GEN_TERM2CANON: return _GEN_TERM2CANON[g0]
    if g0 in ("children", "children's"): return "family"
    return g0

def _titlecase_gen(g: str) -> str:
    g0 = _canon_gen(g)
    return "Sci-Fi" if g0 == "sci-fi" else g0.title()

# ============================================================
# One-hot genre support (for datasets with per-genre columns)
# ============================================================
_ONEHOT_GEN_COLS = {
    "Action","Adventure","Animation","Children","Children's","Comedy","Crime","Documentary",
    "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi",
    "War","Western","Family","Science Fiction"
}

def _extract_onehot_genres_from_mapping(row_like: dict | pd.Series) -> list[str]:
    out = []
    get = row_like.get if isinstance(row_like, dict) else (lambda k: row_like[k] if k in row_like else None)
    for col in _ONEHOT_GEN_COLS:
        v = get(col)
        on = False
        try:
            if isinstance(v, str):
                on = v.strip() not in ("", "0", "0.0", "false", "False")
            elif v is not None:
                on = float(v) != 0.0
        except Exception:
            on = False
        if on:
            label = "Sci-Fi" if col.lower() in {"sci-fi","science fiction"} else _titlecase_gen(col)
            out.append(label)
    seen, deduped = set(), []
    for g in out:
        if g not in seen:
            deduped.append(g); seen.add(g)
    return deduped

# ============================================================
# Constraint normalization and extraction (local/fallback)
# ============================================================
def normalize_constraints(cons: dict) -> dict:
    c_in = dict(cons or {})

    if "hard_constraints" in c_in and isinstance(c_in["hard_constraints"], dict):
        base = dict(c_in["hard_constraints"])
        base.update({k: v for k, v in c_in.items() if k != "hard_constraints"})
        c_in = base

    alias_map = {
        "include_genres": "genres.include",
        "exclude_genres": "genres.exclude",
        "forbid_genres":  "genres.exclude",
        "max_minutes":    "runtime.max",
        "runtime_max":    "runtime.max",
        "year_from":      "year.min",
        "year_to":        "year.max",
        "keywords.not":   "keywords.not",
    }
    c_stage = {}
    for k, v in c_in.items():
        c_stage[alias_map.get(k, k)] = v

    def _as_list(v):
        if v is None: return []
        if isinstance(v, (list, tuple, set)): return [str(x).strip() for x in v if str(x).strip()]
        s = str(v).strip()
        return [s] if s else []

    def _to_int(x):
        if x is None: return None
        s = str(x).strip()
        s = s.replace("≤", "").replace("—", "-").replace("–", "-")
        s = s.replace("<=", "").replace(">=", "")
        try:
            return int(float(s))
        except Exception:
            return None

    gi = [_titlecase_gen(g) for g in _as_list(c_stage.get("genres.include"))]
    ge = [_titlecase_gen(g) for g in _as_list(c_stage.get("genres.exclude"))]
    gi = sorted(set(g for g in gi if g))
    ge = sorted(set(g for g in ge if g))

    gany_raw = _as_list(c_stage.get("genres.any"))
    gany = sorted({ _titlecase_gen(g) for g in gany_raw if _titlecase_gen(g) })

    if gany:
        gi = [g for g in gi if g not in set(gany)]


    kw_pos = [k.lower() for k in _as_list(c_stage.get("keywords"))]
    kw_ex1 = [k.lower() for k in _as_list(c_stage.get("keywords.exclude"))]
    kw_ex2 = [k.lower() for k in _as_list(c_stage.get("keywords.not"))]
    kw_ex = sorted(set(kw_ex1 + kw_ex2))
    kw_pos = sorted(set(kw_pos))

    y_min = _to_int(c_stage.get("year.min"))
    y_max = _to_int(c_stage.get("year.max"))
    if y_min is not None and y_max is not None and y_min > y_max:
        y_min, y_max = y_max, y_min
    r_max = _to_int(c_stage.get("runtime.max"))

    pace = c_stage.get("pace")
    if isinstance(pace, str):
        pace = pace.strip().lower()
        if pace not in {"slow", "fast"}:
            pace = None

    out = {}
    if gi: out["genres.include"] = gi
    if ge: out["genres.exclude"] = ge
    if gany: out["genres.any"] = gany
    if kw_pos: out["keywords"] = kw_pos
    if kw_ex: out["keywords.not"] = kw_ex
    if y_min is not None: out["year.min"] = int(y_min)
    if y_max is not None: out["year.max"] = int(y_max)
    if r_max is not None and r_max > 0: out["runtime.max"] = int(r_max)
    if pace: out["pace"] = pace
    for k in ("_similar_to", "_relax_year_unknown", "_topk_need"):
        if k in c_stage:
            out[k] = c_stage[k]
    return out

def _extract_genre_mentions(low_text: str):
    inc, exc = set(), set()
    neg_pat = re.compile(
        r"\b(?:no|without|avoid)\s+(?P<term>(" + "|".join(map(re.escape, _GEN_ALL_TERMS)) + r"))\b",
        re.I
    )
    for m in neg_pat.finditer(low_text):
        term = m.group("term").lower()
        exc.add(_titlecase_gen(_GEN_TERM2CANON.get(term, term)))
    for m in _GEN_TERMS_RE.finditer(low_text):
        term = m.group(1).lower()
        inc.add(_titlecase_gen(_GEN_TERM2CANON.get(term, term)))
    inc = {g for g in inc if g not in exc}
    return inc, exc

def extract_constraints_from_instruction(text: str) -> dict:
    CURRENT_YEAR = 2025
    RECENT_YEARS = 15
    MIN_RECENT = max(2010, CURRENT_YEAR - RECENT_YEARS)

    t = (text or "")
    t = t.replace("≤", "<=").replace("–", "-").replace("—", "-")
    low = t.lower()
    cons = {"genres.include": [], "genres.exclude": []}

    m = re.search(r"\b(20\d{2}|19\d{2})\s*-\s*(20\d{2}|19\d{2})\b", t)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        cons["year.min"], cons["year.max"] = min(y1, y2), max(y1, y2)

    m = re.search(r"\bfrom\s*(20\d{2}|19\d{2})\s*(?:to|until|through|-)\s*(20\d{2}|19\d{2})(?:\b|[.,])", low)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        cons["year.min"], cons["year.max"] = min(y1, y2), max(y1, y2)

    m = re.search(r"\bbetween\s*(20\d{2}|19\d{2})\s*(?:and|to|till|until|through|-)\s*(20\d{2}|19\d{2})(?:\b|[.,])", low)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        cons["year.min"], cons["year.max"] = min(y1, y2), max(y1, y2)

    m = re.search(r"\bafter\s*(20\d{2}|19\d{2})\b", low)
    if m:
        y = int(m.group(1))
        cons["year.min"] = max(y + 1, cons.get("year.min", 0))
    m = re.search(r"\bsince\s*(20\d{2}|19\d{2})\b", low)
    if m:
        y = int(m.group(1))
        cons["year.min"] = max(y, cons.get("year.min", 0))
    m = re.search(r"\bbefore\s*(20\d{2}|19\d{2})\b", low)
    if m:
        y = int(m.group(1))
        cons["year.max"] = min(y - 1, cons.get("year.max", 9999)) if "year.max" in cons else (y - 1)

    m = re.search(r"\b(19|20)(\d)0s\b", low) or re.search(r"\bfrom\s+the\s+(19|20)(\d)0s\b", low)
    if m:
        decade = int(m.group(1) + m.group(2) + "0")
        cons["year.min"], cons["year.max"] = decade, decade + 9

    rt = None
    m = re.search(r"\b(under|<=|< =|less\s+than|at\s*most|max|up\s*to)\s*(\d{2,3})\s*(min|mins|minutes?)\b", low, re.I)
    if m:
        rt = int(m.group(2))
    else:
        m = re.search(r"\b(\d{1,2})\s*h(?:ours?)?(?:\s*(\d{1,2})\s*m(?:in(?:s|utes)?)?)?\b", low)
        if m:
            hh = int(m.group(1)); mm = int(m.group(2) or 0)
            rt = hh * 60 + mm
        else:
            m = re.search(r"\b(\d{2,3})\s*m(?:in(?:s|utes)?)?\b", low)
            if m:
                rt = int(m.group(1))
    if rt is not None and rt > 0:
        cons["runtime.max"] = rt


    inc_g, exc_g = _extract_genre_mentions(low)

    # Extra negative patterns like "remove horror and fantasy"
    if "remove horror" in low:
        exc_g.add("Horror")
    if "remove fantasy" in low:
        exc_g.add("Fantasy")

    if inc_g:
        cons["genres.include"] = sorted(
            set((cons.get("genres.include") or []) + list(inc_g))
        )
    if exc_g:
        cons["genres.exclude"] = sorted(
            set((cons.get("genres.exclude") or []) + list(exc_g))
        )


    genre_terms = [g.lower() for g in _GEN_TERM2CANON.keys()]
    def _canon_gen_local(x: str) -> str:
        x0 = (x or "").lower()
        return _titlecase_gen(_GEN_TERM2CANON.get(x0, x0))
    or_sep = r"(?:or|\/|\|)"
    _or_gen_pat = re.compile(
        r"\b(?:either\s+|focus\s+on\s+)?(" + "|".join(map(re.escape, genre_terms)) + r")\s*"
        + or_sep +
        r"\s*(" + "|".join(map(re.escape, genre_terms)) + r")\b",
        re.I
    )
    any_set = set()
    for m_or in _or_gen_pat.finditer(low):
        g1 = _canon_gen_local(m_or.group(1))
        g2 = _canon_gen_local(m_or.group(2))
        if g1 and g2 and g1 != g2:
            any_set.update([g1, g2])
    if any_set:
        cons["genres.any"] = sorted(any_set)
        if cons.get("genres.include"):
            cons["genres.include"] = [g for g in cons["genres.include"] if g not in cons["genres.any"]]

    if re.search(r"\bheist\b", low, re.I):
        cons.setdefault("keywords", [])
        cons["keywords"] = sorted(set(cons["keywords"] + ["heist"]))
        cons["genres.include"] = sorted(set((cons.get("genres.include", []) or []) + [_titlecase_gen(g) for g in _KEYWORD_TO_GENRES["heist"]]))
    if re.search(r"\btime[-\s]?travel\b", low, re.I):
        cons.setdefault("keywords", [])
        cons["keywords"] = sorted(set(cons["keywords"] + ["time travel", "time-travel"]))
        cons["genres.include"] = sorted(set((cons.get("genres.include", []) or []) + ["Sci-Fi"]))
    if re.search(r"\bpost[-\s]?apoc", low, re.I):
        cons.setdefault("keywords", [])
        cons["keywords"] = sorted(set(cons["keywords"] + ["post-apocalyptic"]))
        cons["genres.include"] = sorted(set((cons.get("genres.include", []) or []) + [_titlecase_gen(g) for g in _KEYWORD_TO_GENRES["post-apocalyptic"]]))

    def _canon_kw_list(vals):
        if not vals: return []
        out = set()
        for x in vals:
            x_norm = _kw_norm(x)
            if x_norm in _VAR2CANON:
                out.add(_VAR2CANON[x_norm])
            else:
                for var_norm, canon in _VAR2CANON.items():
                    if f" {var_norm} " in f" {x_norm} ":
                        out.add(canon)
        return sorted(out)
    if cons.get("keywords"):
        cons["keywords"] = _canon_kw_list(cons["keywords"])
    if cons.get("keywords.not"):
        cons["keywords.not"] = _canon_kw_list(cons["keywords.not"])

    gi = set(cons.get("genres.include", []) or []); ge = set(cons.get("genres.exclude", []) or [])
    inter = gi & ge
    if inter:
        cons["genres.include"] = sorted(gi - inter)
        cons["genres.exclude"] = sorted(ge)

    if re.search(r"\b(?:slow[-\s]?burn|slow\s*paced?)\b", low):
        cons["pace"] = "slow"
    if re.search(r"\b(?:fast[-\s]?paced|faster|quick(?:er)?)\b", low):
        cons["pace"] = "fast"

    if re.search(r"\b(contemporary|modern|recent|nowadays|today)\b", low):
        y_min_prev = cons.get("year.min")
        MIN_RECENT = max(2010, 2025 - 15)
        try:
            if y_min_prev is None or int(y_min_prev) < MIN_RECENT:
                cons["year.min"] = MIN_RECENT
        except Exception:
            cons["year.min"] = MIN_RECENT

    return cons

def expand_keywords(cons: dict) -> dict:
    c = dict(cons or {})
    gi = set(c.get("genres.include", []))
    kws = {k.lower() for k in (c.get("keywords") or [])}
    def _add_for(kw):
        for g in _KEYWORD_TO_GENRES.get(kw, set()):
            gi.add(_titlecase_gen(g))
    for k in list(kws):
        _add_for(k)
        for v in _kw_variants(k):
            _add_for(v)
    if ("time travel" in kws or "time-travel" in kws):
        gi.add("Sci-Fi")
    c["genres.include"] = sorted(gi)
    return c

# ============================================================
# Hard filter on rows (robust, legacy)
# ============================================================
def hard_filter_rows(rows: list, cons: dict) -> list:
    if not cons:
        return rows or []

    RELAX_YEAR_UNKNOWN = bool(cons.get("_relax_year_unknown", False))

    def _norm(s: str) -> str:
        return re.sub(r"[\s\-]+", " ", (s or "").strip().lower())

    KW_MAP = globals().get("_KW_CANON_MAP", {})

    def _to_int(x):
        try:
            return int(float(str(x)))
        except Exception:
            return None

    Ymin = _to_int(cons.get("year.min"))
    Ymax = _to_int(cons.get("year.max"))
    Rmax = cons.get("runtime.max")
    try:
        Rmax = float(Rmax) if Rmax is not None and str(Rmax).strip() != "" else None
    except Exception:
        Rmax = None

    g_in  = set(_canon_gen(x) for x in (cons.get("genres.include", []) or []))
    g_any = set(_canon_gen(x) for x in (cons.get("genres.any", []) or []))
    g_ex  = set(_canon_gen(x) for x in (cons.get("genres.exclude", []) or []))

    kw_pos = set(map(str.lower, cons.get("keywords", []) or []))
    kw_neg = set(map(str.lower, cons.get("keywords.not", []) or []))

    # If user bans "supernatural", expand to related entities and genres
    if any(_norm(k) == "supernatural" for k in kw_neg):
        kw_neg |= {
            "ghost",
            "vampire",
            "zombie",
            "werewolf",
            "occult",
            "paranormal",
            "undead",
        }
        g_ex |= {"Horror", "Fantasy"}


    CORE_KWS = {"heist", "post apocalyptic", "post-apocalyptic", "time travel", "time-travel"}
    asked_core = any(k in kw_pos for k in CORE_KWS)

    def has_all(gs, need: set) -> bool:
        if not need:
            return True
        gset = {_canon_gen(x) for x in (gs or []) if str(x).strip()}
        return need.issubset(gset)

    def has_any(gs, anyset: set) -> bool:
        if not anyset:
            return True
        gset = {_canon_gen(x) for x in (gs or []) if str(x).strip()}
        return bool(gset & anyset)

    def has_none(gs, ban: set) -> bool:
        gset = {_canon_gen(x) for x in (gs or []) if str(x).strip()}
        return not bool(gset & ban)

    def _txt_norm(r):
        title = str(r.get("title", "") or "")
        overview = str(r.get("overview", "") or "")
        genres_list = [str(g) for g in (r.get("genres") or [])]
        t = " ".join([title, overview] + genres_list)
        return f" {_norm(t)} "

    def _kw_all(textN: str, kws: set) -> bool:
        if not kws:
            return True
        for k in kws:
            canon = _norm(k)
            variants = KW_MAP.get(canon, [canon])
            if not any(f" {_norm(v)} " in textN for v in variants):
                return False
        return True

    def _kw_any(textN: str, kws: set) -> bool:
        if not kws:
            return False
        for k in kws:
            canon = _norm(k)
            variants = KW_MAP.get(canon, [canon])
            if any(f" {_norm(v)} " in textN for v in variants):
                return True
        return False

    def _base_checks(r, *, relax_kw=False, relax_gin=False) -> bool:
        y, has_y = _safe_year_from_row(r, return_flag=True)

        if (Ymin is not None) or (Ymax is not None):
            if not has_y:
                return False
            if (Ymin is not None) and (y is not None) and (y < Ymin):
                return False
            if (Ymax is not None) and (y is not None) and (y > Ymax):
                return False
        else:
            if not RELAX_YEAR_UNKNOWN and not has_y:
                return False

        gs = r.get("genres") or []
        if g_ex and not has_none(gs, g_ex):
            return False
        if (not relax_gin) and g_in and not has_all(gs, g_in):
            return False
        if g_any and not has_any(gs, g_any):
            return False

        txtN = _txt_norm(r)
        if not relax_kw and kw_pos and not _kw_all(txtN, kw_pos):
            return False
        if kw_neg and _kw_any(txtN, kw_neg):
            return False

        return True

    rows = rows or []

    filt = [r for r in rows if _base_checks(r, relax_kw=False, relax_gin=False)]
    if asked_core:
        return filt

    NEED = max(10, int(cons.get("_topk_need", 5)), MIN_CAND)
    if len(filt) >= NEED or not rows:
        return filt

    filt2 = [r for r in rows if _base_checks(r, relax_kw=True, relax_gin=False)]
    if len(filt2) >= NEED:
        return filt2

    filt3 = [r for r in rows if _base_checks(r, relax_kw=True, relax_gin=True)]
    if len(filt3) >= NEED:
        return filt3

    def _stable_sort_key(r):
        try:
            pop = float(r.get("popularity", 0.0) or 0.0)
            pop_bucket = 0
        except Exception:
            pop = 0.0
            pop_bucket = 1

        y, has_y = _safe_year_from_row(r, return_flag=True)
        y_key = y if (has_y and y is not None) else -1

        t = _norm(str(r.get("title") or ""))

        iid = r.get("item_id") or r.get("movie_id") or r.get("id")
        try:
            iid_key = (0, int(iid))
        except Exception:
            iid_key = (1, str(iid) if iid is not None else "")

        return (pop_bucket, -pop, -y_key, t, iid_key)

    try:
        rows_sorted = sorted(rows, key=_stable_sort_key)
    except Exception:
        rows_sorted = list(rows)

    strict_sorted = [r for r in rows_sorted if _base_checks(r, relax_kw=True, relax_gin=True)]
    return strict_sorted[:NEED]

# ============================================================
# Small helpers
# ============================================================
def _parse_genres_value(val):
    if val is None or (isinstance(val, float) and np.isnan(val)): return []
    if isinstance(val, list): return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s: return []
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
    except Exception:
        pass
    if "|" in s:  return [t.strip() for t in s.split("|") if t.strip()]
    if "," in s:  return [t.strip() for t in s.split(",") if t.strip()]
    return [s]

def _short(s, n):
    s = (s or "").strip()
    return (s[:n] + "…") if len(s) > n else s

def _dedup_preserve_order(seq):
    out, seen = [], set()
    for x in (seq or []):
        if x not in seen:
            out.append(x); seen.add(x)
    return out

def _ensure_list_rows_from_df(movies_df):
    try:
        if isinstance(movies_df, pd.DataFrame):
            rows = []
            cols = set(movies_df.columns)
            has_gen_list = "genres" in cols
            has_onehot = bool(_ONEHOT_GEN_COLS & cols)
            for idx, r in movies_df.iterrows():
                if has_gen_list:
                    g_list = _parse_genres_value(r.get("genres"))
                elif has_onehot:
                    g_list = _extract_onehot_genres_from_mapping(r)
                else:
                    g_list = []
                rows.append({
                    "id":           r.get("id") or r.get("movieId") or r.get("imdb_id") or idx,
                    "title":        r.get("title", ""),
                    "overview":     r.get("overview", ""),
                    "genres":       g_list,
                    "runtime":      r.get("runtime"),
                    "year":         r.get("year") if "year" in r else r.get("release_year"),
                    "release_year": r.get("release_year"),
                    "popularity":   r.get("popularity", 0.0),
                    "score_cf":     r.get("score_cf", 0.0),
                    "score_emb":    r.get("score_emb", 0.0),
                })
            return rows
    except Exception:
        pass
    return movies_df

def _safe_display_title(row: dict, fallback: str = "Untitled") -> str:
    try:
        r = _fix_item_meta_row(row or {})
    except Exception:
        r = row or {}

    t = str(r.get("title") or "").strip()
    y_raw = r.get("year") or r.get("release_year") or r.get("year_int") or ""
    y = str(y_raw).strip()[:4]

    if not t:
        return fallback

    try:
        y_int = int(y)
    except Exception:
        y_int = None

    # If year is invalid, just return the raw title
    if not (y_int and 1800 <= y_int <= 2100):
        return t

    # Normalize double-paren case like "Seven (Se7en) (1995)"
    m = re.match(
        r"^(?P<a>.+?)\s*\((?P<b>[^()]+)\)\s*\(\s*(?P<y>\d{4})\s*\)\s*$",
        t
    )
    if m:
        base_a = m.group("a").strip()
        base_b = m.group("b").strip()
        # Prefer the inner variant if it looks like the stylized title
        # (length heuristic; if equal, prefer inner)
        core = base_b if base_b and len(base_b) <= len(base_a) + 2 else base_a
        return f"{core} ({y_int})"

    # If already ends with "(YYYY)" in a clean way, keep it
    if re.search(r"\(\s*\d{4}\s*\)$", t):
        return t

    # Otherwise, append year once
    return f"{t} ({y_int})"



# ============================================================
# RecSysEngine (LightFM)
# ============================================================
class RecSysEngine:
    def __init__(self,
                 ratings_path: str = None,
                 movies_meta_path: str = None,
                 genre_columns: list = None,
                 embeddings_path: str = None,
                 top_users=None,
                 min_pos_rating: int = None,
                 artifacts_dir: str = "/content/artifacts_lfm",
                 seed: int = 42):
        np.random.seed(seed)
        self.seed = seed
        self.min_pos = int(min_pos_rating) if min_pos_rating is not None else LFP.POS_THRESHOLD

        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)

        self.model: Optional[Any] = None
        self.ds = None
        self.u_feats = None
        self.i_feats = None
        self.users_df = None
        self.items_df = None
        self.train_df = None
        self.val_df = None
        self.test_df = None
        self._u2id = None
        self._i2id = None
        self._id2i = None
        self._train_pos_by_u: Dict[int, set] = {}
        self.min_year = None
        self.max_year = None

        if self._load_artifacts_ok():
            return
        self.fit()
        self._save_artifacts()

    def _art(self, name: str) -> str:
        os.makedirs(self.artifacts_dir, exist_ok=True)
        return os.path.join(self.artifacts_dir, name)

    def _save_artifacts(self) -> None:
        import pickle
        with open(self._art("lightfm_model.pkl"), "wb") as f: pickle.dump(self.model, f)
        with open(self._art("dataset.pkl"), "wb") as f: pickle.dump(self.ds, f)
        with open(self._art("u_feats.pkl"), "wb") as f: pickle.dump(self.u_feats, f)
        with open(self._art("i_feats.pkl"), "wb") as f: pickle.dump(self.i_feats, f)
        self.users_df.to_pickle(self._art("users_df.pkl"))
        self.items_df.to_pickle(self._art("items_df.pkl"))
        self.train_df.to_pickle(self._art("train_df.pkl"))
        self.val_df.to_pickle(self._art("val_df.pkl"))
        self.test_df.to_pickle(self._art("test_df.pkl"))
        u2id, uf2id, i2id, if2id = self.ds.mapping()
        with open(self._art("mappings.pkl"), "wb") as f:
            pickle.dump({"u2id": u2id, "i2id": i2id}, f)

    def _load_artifacts_ok(self) -> bool:
        import pickle
        need = [
            "lightfm_model.pkl","dataset.pkl","u_feats.pkl","i_feats.pkl",
            "users_df.pkl","items_df.pkl","train_df.pkl","val_df.pkl","test_df.pkl","mappings.pkl"
        ]
        if not all(os.path.exists(self._art(n)) for n in need):
            return False
        try:
            with open(self._art("lightfm_model.pkl"), "rb") as f: self.model = pickle.load(f)
            with open(self._art("dataset.pkl"), "rb") as f: self.ds = pickle.load(f)
            with open(self._art("u_feats.pkl"), "rb") as f: self.u_feats = pickle.load(f)
            with open(self._art("i_feats.pkl"), "rb") as f: self.i_feats = pickle.load(f)
            self.users_df = pd.read_pickle(self._art("users_df.pkl"))
            self.items_df = pd.read_pickle(self._art("items_df.pkl"))
            self._normalize_items_df()
            try:
                ys = pd.to_numeric(self.items_df["year_int"], errors="coerce").dropna()
                if len(ys):
                    self.min_year, self.max_year = int(ys.min()), int(ys.max())
            except Exception:
                self.min_year = self.max_year = None

            self.train_df = pd.read_pickle(self._art("train_df.pkl"))
            self.val_df   = pd.read_pickle(self._art("val_df.pkl"))
            self.test_df  = pd.read_pickle(self._art("test_df.pkl"))
            with open(self._art("mappings.pkl"), "rb") as f:
                maps = pickle.load(f)
            self._u2id = maps["u2id"]; self._i2id = maps["i2id"]; self._id2i = {v:k for k,v in self._i2id.items()}

            self._train_pos_by_u = {}
            for u,i,y in self.train_df[["user_id","item_id","y"]].itertuples(index=False):
                if y == 1:
                    self._train_pos_by_u.setdefault(int(u), set()).add(int(i))
            return True
        except Exception:
            return False

    def fit(self):
        ratings, items, users = LFP.load_data()
        ratings = LFP.binarize(ratings, pos_threshold=self.min_pos).sort_values(["user_id","timestamp"])

        uc = ratings["user_id"].value_counts()
        eligible = uc[uc >= 3].index.tolist()
        rng = np.random.default_rng(LFP.SEED)
        sampled_users = list(rng.choice(eligible, size=min(LFP.ACTIVE_USERS, len(eligible)), replace=False))
        ratings = ratings[ratings["user_id"].isin(sampled_users)].copy()
        users_sub = users[users["user_id"].isin(sampled_users)].copy()

        cols = ["user_id","item_id","rating","timestamp","y"]
        ratings = (ratings
                   .groupby("user_id", group_keys=False)[cols]
                   .apply(lambda df: LFP.per_user_random_split_min_test_pos(
                       df, ratios=LFP.SPLIT_RATIOS,
                       ensure_test_pos=LFP.ENSURE_POS_IN_TEST,
                       ensure_val_pos=LFP.ENSURE_POS_IN_VAL
                   )))

        train_df = ratings[ratings["split"]=="train"].copy()
        val_df   = ratings[ratings["split"]=="val"].copy()
        test_df  = ratings[ratings["split"]=="test"].copy()

        ds, inter_tr, inter_vl, inter_te, u_feats, i_feats = LFP.build_features_and_dataset(
            users_sub, items, train_df, val_df, test_df
        )

        model = _get_LightFM()(loss=LFP.FIXED_LOSS, no_components=LFP.FIXED_COMPONENTS, learning_rate=LFP.FIXED_LR,
                        user_alpha=LFP.FIXED_USER_ALPHA, item_alpha=LFP.FIXED_ITEM_ALPHA,
                        random_state=LFP.SEED, max_sampled=LFP.FIXED_MAX_SAMPLED)
        model.fit(inter_tr, user_features=u_feats, item_features=i_feats,
                  epochs=LFP.FINAL_EPOCHS, num_threads=LFP.NUM_THREADS)

        self.model = model
        self.ds = ds
        self.u_feats = u_feats
        self.i_feats = i_feats
        self.users_df = users_sub.reset_index(drop=True)

        items = items.reset_index(drop=True)
        self.items_df = items
        self._normalize_items_df()

        self.train_df = train_df.reset_index(drop=True)
        self.val_df = val_df.reset_index(drop=True)
        self.test_df = test_df.reset_index(drop=True)

        u2id, uf2id, i2id, if2id = ds.mapping()
        self._u2id = u2id
        self._i2id = i2id
        self._id2i = {v:k for k,v in i2id.items()}

        self._train_pos_by_u = {}
        for u,i,y in train_df[["user_id","item_id","y"]].itertuples(index=False):
            if y == 1:
                self._train_pos_by_u.setdefault(int(u), set()).add(int(i))

        try:
            ys = pd.to_numeric(self.items_df["year_int"], errors="coerce").dropna()
            if len(ys):
                self.min_year, self.max_year = int(ys.min()), int(ys.max())
        except Exception:
            self.min_year = self.max_year = None
        return self

    def _normalize_items_df(self):
        d = getattr(self, "items_df", None)
        if d is None or getattr(d, "empty", True):
            return
        d = _attach_year_columns(d)
        if "genres" not in d.columns and (_ONEHOT_GEN_COLS & set(d.columns)):
            d = d.copy()
            d["genres"] = d.apply(_extract_onehot_genres_from_mapping, axis=1)
        elif "genres" in d.columns:
            d = d.copy()
            d["genres"] = d["genres"].apply(_parse_genres_value)
        if "title" not in d.columns and "movie_title" in d.columns:
            d = d.copy()
            d["title"] = d["movie_title"]
        if "year" not in d.columns and "release_year" in d.columns:
            d = d.copy()
            d["year"] = d["release_year"]
        if "movie_id" in d.columns:
            d = d.copy()
            d["movie_id"] = d["movie_id"].astype(str)
        self.items_df = d

    def has_user_history(self, user_id: int) -> bool:
        try:
            return len(self._train_pos_by_u.get(int(user_id), set())) > 0
        except Exception:
            return False

    def base_candidates(self, user_id:int, cand_k=CAND_K) -> List[int]:
        uid = self._u2id.get(int(user_id))
        if uid is None: return []
        scores = LFP.score_all_items_for_user(self.model, uid, len(self._i2id),
                                              user_features=self.u_feats, item_features=self.i_feats)
        ranked_internal = np.argsort(-scores)
        seen = self._train_pos_by_u.get(int(user_id), set())
        ranked_external = [int(self._id2i[iid]) for iid in ranked_internal if int(self._id2i[iid]) not in seen]
        return list(map(int, ranked_external[:cand_k]))

    def liked_history(self, user_id:int, max_hist=5) -> List[int]:
        df = self.train_df
        if df is None or df.empty:
            return []
        g = df[df["user_id"] == int(user_id)].copy()
        if "y" in g.columns:
            g = g[g["y"] == 1]
        elif "rating" in g.columns:
            g = g[g["rating"] >= 4]
        if g.empty:
            return []
        if "timestamp" in g.columns:
            g = g.sort_values("timestamp", ascending=False)
        else:
            g = g.reset_index().sort_values("index", ascending=False)
        col = "movie_id" if "movie_id" in g.columns else ("item_id" if "item_id" in g.columns else None)
        if not col:
            return []
        try:
            return [int(x) for x in g[col].tolist()[:max_hist]]
        except Exception:
            return []

    def item_meta(self, movie_id: str | int) -> dict:
        mid = str(int(movie_id))
        df = getattr(self, "items_df", None)
        if df is None or df.empty:
            return {"movie_id": int(mid), "item_id": int(mid), "title": "", "year": "", "genres": [], "overview": ""}
        d = df.copy()
        if "movie_id" not in d.columns and "item_id" in d.columns:
            d = d.rename(columns={"item_id": "movie_id"})
        d["movie_id"] = d["movie_id"].astype(str)
        row = d[d["movie_id"] == mid].head(1)
        if row.empty:
            return {"movie_id": int(mid), "item_id": int(mid), "title": "", "year": "", "genres": [], "overview": ""}
        r = row.iloc[0].to_dict()
        r.setdefault("item_id", r.get("movie_id"))
        return _fix_item_meta_row(r)

    def get_items_rows_by_ids(self, ids: List[int]) -> List[dict]:
        ids = [str(int(x)) for x in (ids or [])]
        if not ids:
            return []

        df = getattr(self, "items_df", None)
        if df is None or df.empty:
            rows = []
            for mid in ids:
                try:
                    r = self.item_meta(mid)
                except Exception:
                    r = {"movie_id": int(mid), "item_id": int(mid), "title": "", "year": "", "genres": [], "overview": ""}
                rows.append(_fix_item_meta_row(r))
            return rows

        d = df.copy()

        if "movie_id" not in d.columns and "item_id" in d.columns:
            d = d.rename(columns={"item_id": "movie_id"})
        d["movie_id"] = d["movie_id"].astype(str)

        d = d[d["movie_id"].isin(ids)]
        if d.empty:
            return [_fix_item_meta_row(self.item_meta(mid)) for mid in ids]

        if "title" not in d.columns and "movie_title" in d.columns:
            d["title"] = d["movie_title"]
        if "year" not in d.columns and "release_year" in d.columns:
            d["year"] = d["release_year"]

        for col in ("genres", "cast", "keywords"):
            if col in d.columns:
                d[col] = d[col].apply(_parse_genres_value)

        if ("genres" not in d.columns) or d["genres"].map(lambda x: not bool(x)).all():
            if _ONEHOT_GEN_COLS & set(d.columns):
                d["genres"] = d.apply(_extract_onehot_genres_from_mapping, axis=1)
            else:
                d["genres"] = [[] for _ in range(len(d))]

        if "item_id" not in d.columns:
            d["item_id"] = d["movie_id"]

        d = _attach_year_columns(d)

        order = {m: i for i, m in enumerate(ids)}
        d["_ord"] = d["movie_id"].map(order)
        d = d.sort_values("_ord").drop(columns=["_ord"])

        cols = [c for c in [
            "movie_id", "item_id", "title", "year", "release_year", "year_int",
            "genres", "overview", "director", "cast", "keywords", "runtime", "popularity"
        ] if c in d.columns]

        rows = d[cols].to_dict("records")
        return [_fix_item_meta_row(r) for r in rows]

    # ---------- New orchestrator-facing API ----------

    def recommend_with_filters(self, user_id: int, filters: dict | None, topn: int = 50) -> List[dict]:
        """
        CF recommendation with only hard genre bans at this layer.
        Year/runtime constraints are applied by the LLM orchestrator.
        """
        filters = filters or {}
        bans = {str(x).strip().lower() for x in filters.get("genres.exclude", []) if str(x).strip()}
        cand_ids = self.base_candidates(user_id, cand_k=max(topn * 3, 100))
        rows = self.get_items_rows_by_ids(cand_ids)
        out: List[dict] = []
        for r in rows:
            if bans:
                g = r.get("genres") or []
                gstr = ",".join(str(gg).lower() for gg in g)
                if any(b in gstr for b in bans):
                    continue
            if "score" not in r:
                r["score"] = float(r.get("score_cf") or 0.0)
            out.append(r)
            if len(out) >= topn:
                break
        return out

    def recommend(self, user_id: int, topn: int = 50) -> List[dict]:
        """
        Plain CF recommendation without any hard filters.
        """
        cand_ids = self.base_candidates(user_id, cand_k=max(topn * 3, 100))
        rows = self.get_items_rows_by_ids(cand_ids)
        for r in rows:
            if "score" not in r:
                r["score"] = float(r.get("score_cf") or 0.0)
        return rows[:topn]

    def recommend_popular(self, topn: int = 50) -> List[dict]:
        """
        Global popularity-based fallback, if needed.
        """
        df = self.train_df
        if df is None or df.empty:
            return []
        col = "movie_id" if "movie_id" in df.columns else "item_id"
        df_pos = df
        if "y" in df.columns:
            df_pos = df[df["y"] == 1]
        elif "rating" in df.columns:
            df_pos = df[df["rating"] >= 4]
        if df_pos.empty:
            df_pos = df
        vc = df_pos[col].value_counts()
        ids = [int(x) for x in vc.index.tolist()[:max(topn * 2, topn)]]
        rows = self.get_items_rows_by_ids(ids)
        for r in rows:
            if "score" not in r:
                r["score"] = float(r.get("score_cf") or 0.0)
        return rows[:topn]

# ============================================================
# EmbeddingEngine
# ============================================================
import pickle as _pkl

def pickle_load(fh_or_path):
    if isinstance(fh_or_path, str):
        with open(fh_or_path,"rb") as f: return _pkl.load(f)
    return _pkl.load(fh_or_path)

def std_split_df(df):
    if df is None: return None
    df = df.copy()
    if "movie_id" not in df.columns and "item_id" in df.columns:
        df.rename(columns={"item_id":"movie_id"}, inplace=True)
    df["movie_id"]=df["movie_id"].astype(int).astype(str)
    if "y" not in df.columns:
        df["y"]=(df["rating"]>=4).astype(int)
    return df

class EmbeddingEngine:
    def __init__(self, root: str):
        self.root = root
        meta_path = os.path.join(root, "dense_cooc_knn_final_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta not found: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        if root not in os.sys.path:
            os.sys.path.insert(0, root)
        try:
            from dense_knn_cooc_infer import DenseKNNCoocRecommender
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"Cannot import dense_knn_cooc_infer from {root}. Ensure embedding_setup.py wrote the module."
            ) from e
        self.rec = DenseKNNCoocRecommender(root)

        movies_csv = self.meta.get("movies_csv", os.path.join(root, "movies_full_final.csv"))
        if not os.path.exists(movies_csv):
            raise FileNotFoundError(f"movies csv not found: {movies_csv}")
        df = pd.read_csv(movies_csv)

        if "year" not in df.columns and "release_date" in df.columns:
            df["year"] = df["release_date"].astype(str).str.slice(0, 4)
        if "year" not in df.columns and "premiered" in df.columns:
            df["year"] = df["premiered"].astype(str).str.slice(0, 4)
        df = _attach_year_columns(df)

        if "movie_id" not in df.columns:
            raise ValueError("movies csv must contain 'movie_id'")
        df["movie_id"] = df["movie_id"].astype(int).astype(str)

        if "title" not in df.columns and "movie_title" in df.columns:
            df["title"] = df["movie_title"]
        if "year" not in df.columns and "release_year" in df.columns:
            df["year"] = df["release_year"]

        if ("genres" not in df.columns) and (_ONEHOT_GEN_COLS & set(df.columns)):
            df["genres"] = df.apply(_extract_onehot_genres_from_mapping, axis=1)
        elif "genres" in df.columns:
            df["genres"] = df["genres"].apply(_parse_genres_value)

        if "overview" not in df.columns:
            df["overview"] = ""
        self.movies_df = df

        split_path = self.meta.get("split_path", os.path.join(root, "lightfm_split.pkl"))
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"split not found: {split_path}")
        with open(split_path, "rb") as f:
            sp = pickle_load(f)

        self.train_df = std_split_df(sp["train_df"])
        self.test_df = std_split_df(sp.get("test_df")) if sp.get("test_df") is not None else None

        self._train_pos_by_u = defaultdict(set)
        for u, g in self.train_df.groupby("user_id"):
            for mid in g["movie_id"].tolist():
                self._train_pos_by_u[int(u)].add(str(mid))

    def base_candidates(self, user_id: int, cand_k=CAND_K) -> List[int]:
        items = self.rec.recommend_for_user(int(user_id), topn=int(cand_k)) or []
        return [int(x) for x in items]

    def recommend_for_user(self, user_id: int, topn: int = 20) -> List[int]:
        raw = self.base_candidates(user_id, cand_k=max(topn * 2, 50))
        seen, out = set(), []
        for m in raw:
            if m in seen:
                continue
            seen.add(m)
            out.append(m)
            if len(out) >= topn:
                break
        return out

    def recommend_for_user_scored(self, user_id: int, topn: int = 20) -> List[dict]:
        rows = []
        if hasattr(self.rec, "recommend_for_user_scored"):
            try:
                rows = self.rec.recommend_for_user_scored(int(user_id), topn=int(topn)) or []
                out = []
                for r in rows:
                    mid = r.get("movie_id") or r.get("item_id") or r.get("id")
                    if mid is None:
                        continue
                    out.append({"movie_id": int(mid), "score": float(r.get("score", 0.0))})
                return out
            except Exception:
                rows = []
        ids = self.recommend_for_user(user_id, topn=topn)
        return [{"movie_id": int(m), "score": 0.0} for m in ids]

    def liked_history(self, user_id:int, max_hist=5) -> List[int]:
        g = self.train_df[
            (self.train_df["user_id"] == int(user_id)) & (self.train_df["y"] == 1)
        ][["movie_id", "timestamp"]].copy()
        g = g.sort_values("timestamp", ascending=False)
        return [int(m) for m in g["movie_id"].tolist()[:max_hist]]

    def has_user_history(self, user_id: int) -> bool:
        return len(self._train_pos_by_u.get(int(user_id), set())) > 0

    def item_meta(self, movie_id: str | int) -> dict:
        mid = str(int(movie_id))
        df = self.movies_df
        row = df[df["movie_id"] == mid].head(1)
        if row.empty:
            return {"movie_id": mid, "item_id": mid, "title": "", "year": "", "genres": [], "overview": ""}
        r = row.iloc[0].to_dict()
        r.setdefault("item_id", r.get("movie_id"))
        if "genres" in r and not isinstance(r["genres"], list):
            r["genres"] = _parse_genres_value(r["genres"])
        return _fix_item_meta_row(r)

    def get_items_rows_by_ids(self, ids: List[int]) -> List[dict]:
        ids = [str(int(x)) for x in (ids or [])]
        if not ids: return []
        df = self.movies_df[self.movies_df["movie_id"].isin(ids)].copy()
        if df.empty:
            return [self.item_meta(m) for m in ids]
        df["item_id"] = df["movie_id"]
        if "year" not in df.columns and "release_year" in df.columns:
            df["year"] = df["release_year"]
        for col in ("genres", "cast", "keywords"):
            if col in df.columns:
                df[col] = df[col].apply(_parse_genres_value)
        order = {m: i for i, m in enumerate(ids)}
        df["_ord"] = df["movie_id"].map(order)
        df = df.sort_values("_ord").drop(columns=["_ord"])
        df = _attach_year_columns(df)
        cols = [c for c in [
            "item_id", "movie_id", "title", "year", "release_year","year_int",
            "genres", "overview", "director", "cast", "keywords", "runtime", "popularity"
        ] if c in df.columns]
        rows = df[cols].to_dict("records")
        return [_fix_item_meta_row(r) for r in rows]

    def get_user_row(self, user_id: int) -> dict:
        return {"user_id": int(user_id)}

    # ---------- New helpers for orchestrator ----------

    def _wrap_items(self, movie_ids: List[int], base_score: float = 0.0) -> List[dict]:
        rows: List[dict] = []
        for mid in movie_ids:
            try:
                meta = self.item_meta(mid)
            except Exception:
                continue
            meta.setdefault("score", float(base_score))
            rows.append(meta)
        return rows

    def similar_to(self, seed_title: str, top_m: int = 50) -> List[dict]:
        """
        Simple title-based similarity for 'similar_to' queries.
        """
        if not seed_title:
            return []
        t = seed_title.strip().lower()
        df = self.movies_df
        titles = df["title"].astype(str).str.lower()

        exact = df[titles == t]
        contains = df[titles.str.contains(t, na=False)]
        cand = pd.concat([exact, contains]).drop_duplicates(subset=["movie_id"]).head(top_m)

        if cand.empty:
            base = re.sub(r"\(\s*\d{4}\s*\)\s*$", "", t).strip()
            if base:
                cand = df[titles.str.contains(base, na=False)].head(top_m)

        if cand.empty:
            return []
        ids = [int(x) for x in cand["movie_id"].tolist()]
        return self._wrap_items(ids, base_score=1.0)

    def search_keywords(self, keywords: List[str], top_m: int = 50) -> List[dict]:
        """
        Keyword search over title and overview.
        """
        if not keywords:
            return []
        df = self.movies_df
        titles = df["title"].astype(str).str.lower()
        over = df["overview"].astype(str).str.lower() if "overview" in df.columns else None

        mask = False
        for kw in keywords:
            k = str(kw).lower().strip()
            if not k:
                continue
            if over is not None:
                mask = mask | titles.str.contains(k, na=False) | over.str.contains(k, na=False)
            else:
                mask = mask | titles.str.contains(k, na=False)

        sub = df[mask].head(top_m)
        if sub.empty:
            return []
        ids = [int(x) for x in sub["movie_id"].tolist()]
        return self._wrap_items(ids, base_score=0.9)

    def search(self, query: str, top_m: int = 50) -> List[dict]:
        """
        Free-text search hook used by the LLM orchestrator.
        """
        if not query:
            return []
        tokens = [w for w in re.split(r"\W+", query.lower()) if w]
        if not tokens:
            return []
        return self.search_keywords(tokens, top_m=top_m)

# ============================================================
# LLM Client — simplified temperature setup
# ============================================================
try:
    from groq import Groq
    _HAS_GROQ = True
except Exception:
    _HAS_GROQ = False

class LLMClient:
    def __init__(self, api_key: str = None, base_url: str = None,
                 model: str = None, temperature: float = None, top_p: float = None, max_tokens: int = None,
                 timeout: int = None, max_retries: int = 2, backoff_seconds: float = 0.75):
        self.api_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        self.model = (model or os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile")
        self.temperature = float(os.getenv("GROQ_TEMPERATURE", "0.0")) if temperature is None else float(temperature)
        self.top_p = float(os.getenv("GROQ_TOP_P", "1.0")) if top_p is None else float(top_p)
        self.max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "512")) if max_tokens is None else int(max_tokens)
        self.timeout = int(os.getenv("GROQ_TIMEOUT", "25")) if timeout is None else int(timeout)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)

        self.last_error = None
        self._client = None
        self.client = None

        try:
            if not self.api_key:
                self.last_error = "No GROQ_API_KEY set."
            elif not _HAS_GROQ:
                self.last_error = "groq SDK not installed."
            else:
                self._client = Groq(api_key=self.api_key)
                self.client = self._client
        except Exception as e:
            self.last_error = f"LLM init failed: {e!r}"
            self._client = None
            self.client = None

    @property
    def has_client(self) -> bool:
        try:
            return self._client is not None
        except Exception:
            return False

    def _call_chat_once(self, *, messages: list, model: str, temperature: float, top_p: float, max_tokens: int, timeout: int) -> str:
        resp = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        return (resp.choices[0].message.content or "").strip()

    def chat(self, messages: list, model: str = None, temperature: float = None,
            top_p: float = None, max_tokens: int = None, timeout: int = None) -> str:
        if self._client is None:
            self.last_error = "No client available."
            return ""
        mdl = model or self.model
        tmp = self.temperature if temperature is None else float(temperature)
        tp  = self.top_p if top_p is None else float(top_p)
        mx  = self.max_tokens if max_tokens is None else int(max_tokens)
        to  = self.timeout if timeout is None else int(timeout)

        retries = max(1, int(self.max_retries))
        last_exc = None
        for attempt in range(1, retries + 1):
            try:
                return self._call_chat_once(messages=messages, model=mdl, temperature=tmp, top_p=tp, max_tokens=mx, timeout=to)
            except Exception as e:
                last_exc = e
                self.last_error = f"LLM chat failed (attempt {attempt}/{retries}): {e!r}"
                if attempt < retries:
                    try:
                        time.sleep(self.backoff_seconds * attempt)
                    except Exception:
                        pass
        return ""

# ============================================================
# LLM Front-of-Pipeline — intent-first (v24-style + fixes)
# ============================================================
class LLMFront:
    """
    Two-stage front end:
      1) extract_intent: ask the LLM for a STRICT intent JSON (genres, similar_to, mood, filters)
      2) decide: map intent -> normalized constraints + route + why
    """
    def __init__(self, llm_client: "LLMClient", model: str = None):
        self.llm = llm_client
        self.model = model or llm_client.model
        self.max_tokens = 600

    @staticmethod
    def _maybe_extract_json(text: str) -> str:
        t = (text or "").strip()
        if not t:
            return ""
        if "{" in t and "}" in t:
            i = t.find("{"); j = t.rfind("}")
            if j > i:
                return t[i:j+1]
        return t

    def _chat_json(self, system_msg: str, user_msg: str) -> dict:
        if not getattr(self.llm, "has_client", False):
            return {}
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]
        raw = self.llm.chat(
            messages=messages,
            model=self.model,
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.max_tokens,
            timeout=25
        ) or ""
        try:
            return json.loads(raw)
        except Exception:
            pass
        try:
            return json.loads(self._maybe_extract_json(raw))
        except Exception:
            return {}

    def extract_intent(self, user_text: str,
                       *,
                       user_profile: dict | None,
                       dialogue_snippets: list[str] | None,
                       recent_items: list[str] | None,
                       catalog_bounds: tuple[Optional[int], Optional[int]] = (None, None)) -> dict:
        y0, y1 = catalog_bounds
        bounds_line = ""
        if y0 is not None and y1 is not None:
            bounds_line = f"Catalog years are [{y0}, {y1}]. Clamp any requested years to this range. "

        profile_line = f"User profile: {json.dumps(user_profile or {}, ensure_ascii=False)}"
        dialogue_line = f"Recent dialogue: {json.dumps(dialogue_snippets or [], ensure_ascii=False)}"
        items_line = f"Recent items: {json.dumps(recent_items or [], ensure_ascii=False)}"

        system_msg = (
            "You are the intent extractor for a movie recommender. "
            "Reply with STRICT JSON and nothing else. Use this schema exactly:\n"
            "{"
            "\"genres\": [string], "
            "\"similar_to\": string, "
            "\"mood\": string, "
            "\"filters\": {"
            "\"year.min\": int|null, \"year.max\": int|null, "
            "\"runtime.max\": int|null, "
            "\"genres.include\": [string], \"genres.exclude\": [string], "
            "\"genres.any\": [string], "
            "\"keywords\": [string], \"keywords.not\": [string]"
            "}"
            "}\n"
            "If something is unknown, return empty array, empty string, or null accordingly. "
            + bounds_line
        )

        user_msg = (
            f"{profile_line}\n{dialogue_line}\n{items_line}\n"
            f"Current user request: {user_text}\n"
            "Return only the JSON object. No explanations."
        )

        intent = self._chat_json(system_msg, user_msg)
        intent = intent if isinstance(intent, dict) else {}
        intent.setdefault("genres", [])
        intent.setdefault("similar_to", "")
        intent.setdefault("mood", "")
        filt = intent.get("filters") or {}
        for k in ["genres.include","genres.exclude","genres.any","keywords","keywords.not"]:
            filt.setdefault(k, [])
        for k in ["year.min","year.max","runtime.max"]:
            filt[k] = filt.get(k, None)
        intent["filters"] = filt
        return intent

    def _intent_to_constraints(self, intent: dict,
                               catalog_bounds: tuple[Optional[int], Optional[int]]) -> tuple[dict, str]:
        y0, y1 = catalog_bounds
        genres_top = intent.get("genres") or []
        mood = (intent.get("mood") or "").strip().lower()
        sim = (intent.get("similar_to") or "").strip()
        filt = intent.get("filters") or {}

        cons = dict(filt)

        if genres_top and not cons.get("genres.include"):
            cons["genres.include"] = list(genres_top)

        gi = set(cons.get("genres.include", []) or [])
        gany = set(cons.get("genres.any", []) or [])
        if gany:
            gi = {g for g in gi if g not in gany}
            cons["genres.include"] = sorted(gi)

        if sim:
            kws = list(cons.get("keywords") or [])
            if sim not in kws:
                kws.append(sim)
            cons["keywords"] = kws
            cons["_similar_to"] = sim

        def _clamp_year(y):
            if y is None: return None
            try:
                y = int(y)
            except Exception:
                return None
            if y0 is not None: y = max(y0, y)
            if y1 is not None: y = min(y1, y)
            return y

        if cons.get("year.min") is not None:
            cons["year.min"] = _clamp_year(cons["year.min"])
        if cons.get("year.max") is not None:
            cons["year.max"] = _clamp_year(cons["year.max"])

        if any(tok in mood for tok in ["contemporary","modern","recent","nowadays","today"]):
            min_recent = max(2010, 2025 - 15)
            if cons.get("year.min") is None or int(cons["year.min"]) < min_recent:
                cons["year.min"] = min_recent

        why_bits = []
        if cons.get("genres.include"):
            why_bits.append(f"focus on {', '.join(cons['genres.include'])}")
        if mood:
            why_bits.append(f"mood {mood}")
        if cons.get("year.min") or cons.get("year.max"):
            why_bits.append(f"year bounds {cons.get('year.min')}–{cons.get('year.max')}")
        if cons.get("runtime.max"):
            why_bits.append(f"runtime ≤{cons['runtime.max']} min")
        if sim:
            why_bits.append(f"similar to {sim}")
        if cons.get("keywords"):
            why_bits.append(f"keywords: {', '.join(cons['keywords'][:3])}")
        why = "; ".join([w for w in why_bits if w])

        cons = normalize_constraints(cons)
        return cons, (why or "derived from user intent")

    def decide(self, user_text: str, *,

               user_id: Optional[int], has_history: bool,
               catalog_bounds: tuple[Optional[int], Optional[int]]) -> dict:
        if not getattr(self.llm, "has_client", False):
            return {}

        profile = {"user_id": user_id, "has_history": bool(has_history)}
        dialogue_snippets: list[str] = []
        recent_items: list[str] = []

        intent = self.extract_intent(
            user_text,
            user_profile=profile,
            dialogue_snippets=dialogue_snippets,
            recent_items=recent_items,
            catalog_bounds=catalog_bounds
        )
        cons, why = self._intent_to_constraints(intent, catalog_bounds)

        def _heaviness(c: dict) -> int:
            score = 0
            if c.get("year.min") is not None or c.get("year.max") is not None: score += 1
            if c.get("runtime.max") is not None: score += 1
            if c.get("genres.include"): score += 1
            if c.get("genres.exclude"): score += 1
            if c.get("genres.any"): score += 1
            if c.get("keywords"): score += 1
            return score

        sim_asked = bool(cons.get("_similar_to")) or ("similar to" in user_text.lower()) or ("like " in user_text.lower())
        heavy = _heaviness(cons)

        if has_history:
            route = "embedding" if (sim_asked or heavy >= 2) else "lightfm"
        else:
            route = "embedding"

        return {
            "exit": False,
            "instruction_augmented": "",
            "constraints": cons,
            "route": route,
            "why": why or ("similarity-driven" if sim_asked else "derived from user intent"),
        }

# ============================================================
# Dialogue state and router
# ============================================================
@dataclass
class DialogueState:
    user_id: Optional[int] = None
    explain_enabled: bool = True
    last_constraints: Optional[dict] = None
    last_route: Optional[str] = None
    last_why: Optional[str] = None
    last_candidates: Optional[List[int]] = None
    last_results: Optional[List[dict]] = None
    last_query: Optional[str] = None

class LLMRouter:
    def __init__(self, recsys: RecSysEngine, embed_engine: EmbeddingEngine, llm_client: LLMClient):
        self.recsys = recsys
        self.embed = embed_engine
        self.llm = llm_client
        self.front = LLMFront(llm_client=self.llm, model=self.llm.model)

    def _catalog_bounds(self) -> tuple[int | None, int | None]:
        try:
            ys = pd.to_numeric(self.recsys.items_df["year_int"], errors="coerce").dropna()
            if len(ys):
                return int(ys.min()), int(ys.max())
        except Exception:
            pass
        try:
            ys = pd.to_numeric(self.embed.movies_df["year_int"], errors="coerce").dropna()
            if len(ys):
                return int(ys.min()), int(ys.max())
        except Exception:
            pass
        return None, None

    @staticmethod
    def _clamp_years(cons: dict, bounds: tuple[Optional[int], Optional[int]]) -> dict:
        y_min_cat, y_max_cat = bounds
        c = dict(cons or {})
        if y_min_cat is not None and isinstance(c.get("year.min"), int):
            c["year.min"] = max(y_min_cat, c["year.min"])
        if y_max_cat is not None and isinstance(c.get("year.max"), int):
            c["year.max"] = min(y_max_cat, c["year.max"])
        if isinstance(c.get("year.min"), int) and isinstance(c.get("year.max"), int) and c["year.min"] > c["year.max"]:
            c["year.min"], c["year.max"] = c["year.max"], c["year.min"]
        return c

    def _merge_llm_and_local_constraints(
        self,
        user_text: str,
        cons_front: dict,
        bounds: tuple[Optional[int], Optional[int]],
    ) -> dict:
        """
        Hybrid: LLM intent + local regex extractor.
        - LLM خروجی اصلی را می‌دهد.
        - پارسر لوکال فقط جاهای خالی را پر می‌کند (year.min, year.max, runtime.max, و لیست‌ها).
        - در نهایت سال‌ها به بازهٔ کاتالوگ clamp می‌شوند.
        """
        # پایه: خروجی LLM (نرمال شده)
        base = normalize_constraints(cons_front or {})

        # استخراج محلی از خود متن کاربر
        try:
            local_raw = extract_constraints_from_instruction(user_text)
            local = normalize_constraints(expand_keywords(local_raw))
        except Exception:
            local = {}

        merged = dict(base)

        # اگر LLM برای این لیست‌ها چیزی نگفته، از لوکال پر کن
        list_keys = ["genres.include", "genres.exclude", "genres.any", "keywords", "keywords.not"]
        for key in list_keys:
            if not merged.get(key):
                val = local.get(key)
                if val:
                    merged[key] = val

        # اگر LLM سال یا runtime نداد، از لوکال پر کن
        scalar_keys = ["year.min", "year.max", "runtime.max"]
        for key in scalar_keys:
            if merged.get(key) is None and local.get(key) is not None:
                merged[key] = local[key]

        # نهایی: سال‌ها را نسبت به کاتالوگ clamp کن
        merged = self._clamp_years(merged, bounds)
        return merged

    def _decide_plan(self, user_text: str, state: DialogueState) -> dict:
        bounds = self._catalog_bounds()
        has_hist = self.recsys.has_user_history(state.user_id or -1) or self.embed.has_user_history(state.user_id or -1)

        # مسیر اصلی: وقتی LLMClient در دسترس است
        if self.llm.has_client:
            plan = self.front.decide(
                user_text,
                user_id=state.user_id,
                has_history=has_hist,
                catalog_bounds=bounds,
            )
            if plan:
                cons_front = plan.get("constraints") or {}
                # هیبرید LLM + پارسر لوکال
                cons_hybrid = self._merge_llm_and_local_constraints(user_text, cons_front, bounds)
                plan["constraints"] = cons_hybrid

                route = plan.get("route")
                if route not in ("lightfm", "embedding"):
                    plan["route"] = "lightfm" if has_hist else "embedding"
                return plan

        # مسیر fallback: وقتی LLMClient در دسترس نیست، فقط پارسر محلی
        cons_from_text = extract_constraints_from_instruction(user_text)
        cons_from_text = expand_keywords(cons_from_text)
        cons_from_text = self._clamp_years(cons_from_text, bounds)

        heavy = 0
        if cons_from_text.get("runtime.max"):
            heavy += 1
        if cons_from_text.get("year.min") or cons_from_text.get("year.max"):
            heavy += 1
        if cons_from_text.get("keywords"):
            heavy += 1
        if cons_from_text.get("genres.include") or cons_from_text.get("genres.exclude"):
            heavy += 1

        prefer_embedding = (
            "like" in user_text.lower()
            or "similar to" in user_text.lower()
            or heavy >= 2
        )
        route = "embedding" if prefer_embedding else ("lightfm" if has_hist else "embedding")
        return {
            "exit": False,
            "instruction_augmented": user_text,
            "constraints": normalize_constraints(cons_from_text),
            "route": route,
            "why": "Heuristic fallback plan.",
        }

    def _post_rerank_year_gate(self, rows: List[dict], cons: dict) -> List[dict]:
        y_min = cons.get("year.min")
        y_max = cons.get("year.max")
        if y_min is None and y_max is None:
            return rows
        keep = []
        for r in rows:
            y, has_y = _safe_year_from_row(r, return_flag=True)
            if not has_y:
                continue
            if y_min is not None and y is not None and y < int(y_min):
                continue
            if y_max is not None and y is not None and y > int(y_max):
                continue
            keep.append(r)
        return keep

    def _final_top_k(self, rows: List[dict], k: int, cons: dict) -> List[dict]:
        rows = self._post_rerank_year_gate(rows, cons)
        seen = set()
        deduped = []
        for r in rows:
            mid = r.get("item_id") or r.get("movie_id") or r.get("id")
            try:
                key = int(mid)
            except Exception:
                key = mid
            if key in seen:
                continue
            seen.add(key)
            deduped.append(r)
        return deduped[:k]

    @staticmethod
    def _similarity_bias(sim: str, row: dict) -> float:
        if not sim:
            return 0.0
        sim_norm = re.sub(r"\s+", " ", sim.strip().lower())
        title = str(row.get("title") or "").strip().lower()
        ov = str(row.get("overview") or "").strip().lower()
        name = re.sub(r"\s*\(\d{4}\)\s*$", "", sim_norm).strip()
        score = 0.0
        if name and name in title:
            score += 1.0
        if name and name in ov:
            score += 0.5
        return score

    @staticmethod
    def _genre_runtime_estimate(genres: List[str]) -> int:
        GEN_MED = {
            "Action": 125,
            "Adventure": 120,
            "Animation": 95,
            "Comedy": 100,
            "Crime": 115,
            "Documentary": 90,
            "Drama": 120,
            "Fantasy": 120,
            "Film-Noir": 100,
            "Horror": 100,
            "Musical": 110,
            "Mystery": 110,
            "Romance": 110,
            "Sci-Fi": 120,
            "Thriller": 115,
            "War": 130,
            "Western": 115,
            "Family": 100,
        }
        if not genres:
            return 115
        vals = []
        for g in genres:
            vals.append(GEN_MED.get(_titlecase_gen(g), 115))
        if not vals:
            return 115
        vals.sort()
        m = vals[len(vals) // 2]
        return int(m)

    def _runtime_over_minutes(self, row: dict, cons: dict) -> int:
        rmax = cons.get("runtime.max")
        try:
            rmax = int(rmax) if rmax is not None else None
        except Exception:
            rmax = None
        if not rmax:
            return 0
        rt = row.get("runtime")
        try:
            rt = int(float(rt)) if rt not in (None, "", "NaN") else None
        except Exception:
            rt = None
        if rt is None:
            rt = self._genre_runtime_estimate(row.get("genres") or [])
        over = max(0, int(rt) - int(rmax))
        return over

    def _build_explanation_payload(
        self,
        user_text: str,
        cons: dict,
        route: str,
        rows: list[dict],
        user_id: int | None,
    ) -> tuple[str, str]:
        """Build system/user messages for LLM-based explanation."""
        # Collect short user history for context
        history_titles: list[str] = []
        try:
            liked_ids: list[int] = []
            if user_id is not None:
                try:
                    if self.recsys is not None and self.recsys.has_user_history(user_id):
                        liked_ids.extend(self.recsys.liked_history(user_id, max_hist=3))
                except Exception:
                    pass
                try:
                    if self.embed is not None and self.embed.has_user_history(user_id):
                        liked_ids.extend(self.embed.liked_history(user_id, max_hist=3))
                except Exception:
                    pass

            liked_ids = _dedup_preserve_order(liked_ids)[:5]
            for mid in liked_ids:
                meta = None
                try:
                    meta = self.embed.item_meta(mid)
                except Exception:
                    try:
                        meta = self.recsys.item_meta(mid)
                    except Exception:
                        meta = None
                if not meta:
                    continue
                history_titles.append(_safe_display_title(meta))
        except Exception:
            history_titles = []

        movies_desc: list[dict] = []
        for r in rows:
            title = _safe_display_title(r)
            y, _has_y = _safe_year_from_row(r, return_flag=True)
            genres = ", ".join(_titlecase_gen(g) for g in (r.get("genres") or []))
            overview = _short(str(r.get("overview") or ""), 280)
            movies_desc.append(
                {
                    "title": title,
                    "year": int(y) if y is not None else None,
                    "genres": genres,
                    "overview": overview,
                }
            )

        user_profile = {
            "user_id": user_id,
            "history_titles": history_titles,
        }

        payload = {
            "user_request": user_text,
            "route": route,
            "constraints": cons,
            "user_profile": user_profile,
            "movies": movies_desc,
        }

        system_msg = (
            "You are an explanation module for a movie recommender system. "
            "You receive the user request, the applied constraints, the user's recent liked movies, "
            "and the final recommended movies with genres, years and short overviews. "
            "Explain in natural language why each recommended movie fits the request. "
            "Use at most two short sentences per movie. "
            "Do not invent facts that contradict the given genres, years or overviews."
        )

        user_msg = (
            "Use the following JSON to generate human-friendly explanations for the recommended movies:\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\nReturn markdown where you list the movies in order. "
              "For each movie, start with '* Title (Year): ' followed by your explanation."
        )
        return system_msg, user_msg


    def _maybe_explain(
        self,
        user_text: str,
        cons: dict,
        route: str,
        rows: list[dict],
        state: DialogueState | dict | None,
        *,
        explain_enabled: bool = True,
    ) -> tuple[str, str]:
        """
        Build Chat-REC style, structured explanations without long story-telling.
        Returns (plain_text_for_reply_tail, rich_markdown_block).
        """

        # If explanations are globally off, just bail out
        if not explain_enabled:
            return "", ""

        # ---- Core constraints extracted from cons ----
        gi = cons.get("genres.include") or []
        ge = cons.get("genres.exclude") or []
        y0 = cons.get("year.min")
        y1 = cons.get("year.max")
        rt = cons.get("runtime.max")
        kw = cons.get("keywords") or []
        nkw = cons.get("keywords.not") or []

        # ---- 1) High-level, one-line summary (for plain text) ----
        core_parts: list[str] = []

        if gi:
            core_parts.append("focus on " + ", ".join(gi))
        if ge:
            core_parts.append("excluding genres: " + ", ".join(ge))
        if y0 and y1:
            core_parts.append(f"soft preference for releases between {y0} and {y1}")
        elif y0:
            core_parts.append(f"soft preference for movies after {y0}")
        if rt:
            core_parts.append(f"runtime softly capped around {rt} minutes")
        if kw:
            core_parts.append("keywords like " + ", ".join(kw))
        if nkw:
            core_parts.append("avoiding elements such as " + ", ".join(nkw))

        # Route explanation
        if route == "lightfm":
            route_text = "based on your history and similar users"
        elif route == "embedding":
            route_text = "using semantic similarity over the catalog"
        else:
            route_text = "by combining collaborative and semantic signals"

        if route_text:
            core_parts.append(f"engine plan: {route_text}")

        if core_parts:
            plain = "Why these picks: " + "; ".join(core_parts) + "."
        else:
            plain = "Why these picks: matched to your taste profile and similar users."

        # ---- 2) Per-item short hints (Chat-REC style) ----
        def _genres_from_row(r: dict) -> list[str]:
            g = r.get("genres") or []
            if isinstance(g, str):
                g = [s.strip() for s in g.split(",") if s.strip()]
            return [str(x).strip() for x in g if str(x).strip()]

        def _safe_title(r: dict) -> str:
            try:
                return _safe_display_title(r)
            except Exception:
                t = str((r or {}).get("title") or "").strip()
                return t or "Untitled"

        def _safe_year(r: dict) -> int | None:
            try:
                return _safe_year_from_row(r)
            except Exception:
                return None

        def _describe_item(r: dict) -> str:
            title = _safe_title(r)
            genres = _genres_from_row(r)
            year = _safe_year(r)

            parts: list[str] = []

            # Match preferred genres
            if gi:
                overlap = [g for g in genres if g in gi]
                if overlap:
                    parts.append("matches your preferred genres: " + ", ".join(overlap))

            # Avoid banned genres
            if ge:
                banned_overlap = [g for g in genres if g in ge]
                if not banned_overlap:
                    parts.append("avoids your excluded genres")

            # Year softness
            if y0 is not None or y1 is not None:
                if year is not None:
                    inside = True
                    if y0 is not None and year < y0:
                        parts.append(f"released earlier than your requested window ({year})")
                        inside = False
                    if y1 is not None and year > y1:
                        parts.append(f"released later than your requested window ({year})")
                        inside = False
                    if inside:
                        parts.append(f"released inside your preferred window ({year})")
                else:
                    parts.append("year is unknown in the catalog")

            # Runtime softness (only as a gentle hint)
            if rt:
                parts.append("estimated to stay close to your runtime preference")

            # If nothing specific was found, give a generic but positive hint
            if not parts:
                parts.append("is a strong overall match for your taste profile")

            return f"{title}: " + "; ".join(parts) + "."

        top_explanations: list[str] = []
        for r in rows[: min(5, len(rows))]:
            try:
                top_explanations.append(_describe_item(r))
            except Exception:
                # Never let explanation building break the whole response
                continue

        # ---- 3) Rich markdown block (for UI) ----
        md_lines: list[str] = []

        md_lines.append("### Why these recommendations")

        if core_parts:
            md_lines.append("- " + "; ".join(core_parts) + ".")
        else:
            md_lines.append("- Matched to your overall taste and similar users.")

        if top_explanations:
            md_lines.append("")
            md_lines.append("### Per-movie hints")
            for exp in top_explanations:
                md_lines.append(f"* {exp}")

        explain_md = "\n".join(md_lines).strip()

        return plain, explain_md



    def answer(self, user_text: str, state: DialogueState, top_k: int = 5, top_m_candidates: int = 60) -> dict:
        plan = self._decide_plan(user_text, state)
        if plan.get("exit"):
            return {
                "reply": "Goodbye.",
                "route": None,
                "why": "Exit requested.",
                "constraints_applied": {},
            }

        # در این مرحله plan["constraints"] همان هیبرید LLM + لوکال است
        raw_cons = plan.get("constraints") or {}
        cons = normalize_constraints(expand_keywords(raw_cons))

        try:
            if (cons.get("year.min") is not None) or (cons.get("year.max") is not None):
                cons["_relax_year_unknown"] = False
            else:
                cons["_relax_year_unknown"] = True
        except Exception:
            pass

        route = plan.get("route") or "embedding"
        why = plan.get("why") or ""

        want = max(60, int(top_m_candidates or 60))

        if route == "lightfm" and self.recsys.has_user_history(state.user_id or -1):
            base_ids = self.recsys.base_candidates(state.user_id or -1, cand_k=max(want, 200))
            base_rows = self.recsys.get_items_rows_by_ids(base_ids)
        else:
            base_ids = self.embed.recommend_for_user(state.user_id or -1, topn=max(want, 200))
            base_rows = self.embed.get_items_rows_by_ids(base_ids)

        cons["_topk_need"] = want
        filt_rows = hard_filter_rows(base_rows, cons)

        if len(filt_rows) < want // 2:
            if route == "lightfm":
                alt_ids = self.embed.recommend_for_user(state.user_id or -1, topn=max(want, 200))
                alt_rows = self.embed.get_items_rows_by_ids(alt_ids)
            else:
                alt_ids = self.recsys.base_candidates(state.user_id or -1, cand_k=max(want, 200))
                alt_rows = self.recsys.get_items_rows_by_ids(alt_ids)
            merged = filt_rows + alt_rows
            seen = set()
            merged_d = []
            for r in merged:
                mid = r.get("item_id") or r.get("movie_id") or r.get("id")
                try:
                    key = int(mid)
                except Exception:
                    key = mid
                if key in seen:
                    continue
                seen.add(key)
                merged_d.append(r)
            filt_rows = hard_filter_rows(merged_d, cons)

        sim_hook = cons.get("_similar_to") or ""
        gany = set(cons.get("genres.any", []) or [])

        def _score(r):
            try:
                pop = float(r.get("popularity", 0.0) or 0.0)
            except Exception:
                pop = 0.0
            pop_s = math.log1p(max(pop, 0.0))

            y, has_y = _safe_year_from_row(r, return_flag=True)
            yv = (y if (has_y and y is not None) else -1)

            sim_b = self._similarity_bias(sim_hook, r)
            over = self._runtime_over_minutes(r, cons)
            gs = {_titlecase_gen(x) for x in (r.get("genres") or [])}
            any_hit = 1.0 if (gany and (gs & gany)) else 0.0

            score = (
                1.5 * sim_b
                + 0.75 * (yv / 2025.0)
                + 0.25 * pop_s
                + 0.3 * any_hit
                - 0.02 * over
            )
            return score

        reranked = sorted(
            filt_rows,
            key=lambda r: (-_score(r), str(r.get("title") or "")),
        )
        final_rows = self._final_top_k(reranked, top_k, cons)

        lines = []
        lines.append(f"You: {_short(user_text, 200)}")
        lines.append(f"[Agent Engine Selected]: {route}")

        if final_rows:
            lines.append("")
            lines.append("Recommended Movies:")
            for i, r in enumerate(final_rows, 1):
                title = _safe_display_title(r)
                lines.append(f"{i}. **{title}**")
        else:
            lines.append("")
            lines.append(
                "No results matched all your constraints. Try relaxing year range or keywords."
            )

        reply = "\n".join(lines)

        # LLM-based (or local) explanations, aligned with the paper
        explain_plain, explain_md = self._maybe_explain(
            user_text=user_text,
            cons=cons,
            route=route,
            rows=final_rows,
            state=state,
            explain_enabled=bool(getattr(state, "explain_enabled", True)),
        )

        if explain_plain:
            reply = reply + "\n\n" + explain_plain

        state.last_constraints = cons
        state.last_route = route
        state.last_why = why
        state.last_candidates = base_ids
        state.last_results = final_rows
        state.last_query = user_text

        return {
            "route": route,
            "why": why,
            "constraints_applied": cons,
            "top_count": len(final_rows),
            "reply": reply,
            "reply_explain_md": explain_md or "",
            "results": final_rows,
        }



# ============================================================
# Public helper functions
# ============================================================
def _fix_item_meta_row(r: dict) -> dict:
    out = dict(r or {})
    if "title" not in out or out["title"] is None:
        for k in ("movie_title","name"):
            if k in out and out[k]:
                out["title"] = out[k]; break
        else:
            out["title"] = ""
    if "item_id" not in out or out["item_id"] in (None, ""):
        mid = out.get("movie_id") or out.get("id")
        try:
            out["item_id"] = int(mid) if mid is not None else None
        except Exception:
            out["item_id"] = mid
    if "movie_id" not in out or out["movie_id"] in (None, ""):
        out["movie_id"] = out.get("item_id")
    if "genres" in out and not isinstance(out["genres"], list):
        out["genres"] = _parse_genres_value(out["genres"])
    if "year" not in out and "release_year" in out:
        out["year"] = out["release_year"]
    return out

def bootstrap_system(artifacts_dir="/content/artifacts_lfm",
                     emb_root="/content/drive/MyDrive/chat-rec/embeds_final",
                     explain_enabled=True,
                     user_id: int = 2) -> Tuple[RecSysEngine, EmbeddingEngine, DialogueState, LLMRouter]:
    rec = RecSysEngine(artifacts_dir=artifacts_dir)
    emb = EmbeddingEngine(emb_root)
    llm = LLMClient()
    state = DialogueState(user_id=user_id, explain_enabled=explain_enabled)
    router = LLMRouter(rec, emb, llm)
    return rec, emb, state, router

def chat_once(router: LLMRouter, state: DialogueState, message: str, top_k: int = 5, top_m_candidates: int = 60) -> dict:
    return router.answer(message, state, top_k=top_k, top_m_candidates=top_m_candidates)
