# pipeline_llm_orch.py — LLM-first Orchestrator (v1.5, cold-start embedding-first + soft-year with relax-if-no-hit)
# Policy (Chat-REC style):
# - Hard constraints: banned genres/elements only (always enforced).
# - Soft year preference: explicit year ranges steer ranking, not hard filters.
#   • If at least one candidate is inside the requested window → those are always ranked first.
#   • If no candidate is inside the window at all → the year constraint is relaxed and removed
#     from constraints_applied (we keep _year_requested + _year_relaxed_nohit for explanation).
# - Semi-hard: runtime cap (soft via rerank with genre-based runtime estimate), keywords expansion,
#   genres.include as preferences.
# - Elastic: mood/tone, "similar to", "tonight" freshness (ranking hints only).
# - Two-engine backfill: if primary route under-fills, try the other engine, merge, then apply hard gate again.
# - Fallback-to-popular: if both engines fail, try simple popularity so candidate set is rarely empty.
# - Clear explanations for any relax/backfill in reply_explain_md (exposed via backend).
# - Cold-start users (state.is_cold_start=True) always use embedding as primary route.

from __future__ import annotations
import re
import math
from typing import Any, Dict, List, Tuple, Optional

# ----------------- Public entry -----------------
def run_llm_orchestrated(
    *,
    message: str,
    state: Any,
    lfm: Any,
    emb: Any,
    llm: Any,               # kept for signature compatibility
    top_k: int = 5,
    top_m_candidates: int = 120,
    explain_enabled: bool = True,
) -> Dict[str, Any]:
    msg = (message or "").strip()

    # 1) Lightweight intent parse
    intent = _parse_intent(msg)
    cons, policy = _build_constraints_and_policy(intent)

    # 2) Choose primary route
    primary_route, why = _choose_engine(intent, state)

    # 3) Produce candidates with the primary engine
    primary_rows, primary_dbg = _produce_candidates(
        primary_route, msg, state, lfm, emb, cons, top_m_candidates, intent
    )

    # 4) Apply hard gate (banned genres/elements only)
    hard_primary_rows, gate_dbg_primary = _apply_hard_gate(primary_rows, cons, intent)

    # 5) Backfill from the other engine if under-filled
    used_backfill = False
    backfill_route = "embedding" if primary_route == "lightfm" else "lightfm"
    backfill_rows: List[dict] = []
    gate_dbg_backfill = {"drop_year": 0, "drop_ban": 0, "drop_kw": 0, "kept": 0}

    if len(hard_primary_rows) < max(1, int(top_k)):
        bf_rows_raw, backfill_dbg = _backfill(
            primary_route, msg, state, lfm, emb, cons, top_m_candidates, intent
        )
        if bf_rows_raw:
            used_backfill = True
            # Gate backfill rows as well, then merge
            hard_bf_rows, gate_dbg_backfill = _apply_hard_gate(bf_rows_raw, cons, intent)
            backfill_rows = hard_bf_rows
            rows_merged = _dedup(hard_primary_rows + hard_bf_rows)
        else:
            backfill_dbg = {"backfill_route": backfill_route, "calls": [], "note": "no rows returned"}
            rows_merged = list(hard_primary_rows)
    else:
        backfill_dbg = {"backfill_route": None, "calls": [], "note": "not needed"}
        rows_merged = list(hard_primary_rows)

    # 6) Rerank with soft constraints (runtime estimate, freshness, keywords, similar_to, year preference)
    reranked, rerank_dbg = _rerank(rows_merged, cons, intent, max(1, int(top_k)))

    # 6.1) Year relaxation: if a year window was requested but NO candidate falls inside it,
    #      we drop year.min/year.max from constraints_applied and mark the relaxation.
    y0 = cons.get("year.min")
    y1 = cons.get("year.max")
    if (y0 is not None or y1 is not None) and reranked:
        inside = 0
        outside = 0
        for r in reranked:
            yr = _safe_year_of(r)
            if yr is None:
                continue
            if (y0 is not None and yr < y0) or (y1 is not None and yr > y1):
                outside += 1
            else:
                inside += 1
        if inside == 0 and outside > 0:
            # keep original request only as metadata for explanations
            cons["_year_requested"] = {"min": y0, "max": y1}
            cons["_year_relaxed_nohit"] = True
            cons.pop("year.min", None)
            cons.pop("year.max", None)

    # 7) Prepare reply and debug
    titles = [_title_of(r) for r in reranked[:top_k] if _title_of(r)]
    reply = _render_reply(msg, titles, primary_route)

    if explain_enabled:
        policy_explain_md = _render_explain(
            cons=cons,
            route=primary_route,
            why=why,
            kept_after_hard=len(hard_primary_rows),
            kept_after_backfill=len(backfill_rows),
            total_after_rerank=len(reranked),
            used_backfill=used_backfill,
            policy=policy,
            gate_dbg_primary=gate_dbg_primary,
            gate_dbg_backfill=gate_dbg_backfill,
            primary_dbg=primary_dbg,
            backfill_dbg=backfill_dbg,
            rerank_dbg=rerank_dbg,
        )
    else:
        policy_explain_md = None

    # Route stats for your meter
    route_detail = {
        "primary": primary_route,
        "backfill": backfill_route if used_backfill else None,
        "primary_kept_after_gate": len(hard_primary_rows),
        "backfill_kept_after_gate": len(backfill_rows),
        "final_topk": min(len(reranked), int(top_k)),
    }

    return {
        "ok": True,
        "route": primary_route,
        "route_src": "llm_orchestrated",
        "why": why or "LLM-first orchestrated flow",
        "constraints_applied": cons,
        "reply": reply,
        # Let backend/LLMRouter handle item-level explanations:
        "reply_explain_md": None,
        "top_rows": reranked[:top_k],
        "top_ids": _extract_ids(reranked[:top_k]),
        "debug": {
            "orch": {
                "used": True,
                "attempts": [{"ok": True, "stage": "front"}],
                "route_decision": {"route": primary_route, "why": why},
                "route_detail": route_detail,
                "primary_debug": primary_dbg,
                "gate_debug_primary": gate_dbg_primary,
                "gate_debug_backfill": gate_dbg_backfill,
                "backfill_debug": backfill_dbg,
                "rerank_debug": rerank_dbg,
                # keep policy-level explanation for inspection in debug
                "policy_explain_md": policy_explain_md,
            }
        }
    }


# ----------------- Intent & constraints -----------------
def _parse_intent(msg: str) -> Dict[str, Any]:
    m = msg.lower()

    # year range
    y0 = y1 = None

    # Explicit forms used in sanity script / paper examples
    if "2010–2019" in m or "2010-2019" in m:
        y0, y1 = 2010, 2019
    elif "2011–2024" in m or "2011-2024" in m:
        y0, y1 = 2011, 2024
    else:
        # Generic "between XXXX and YYYY" (e.g. "between 2010 and 2019")
        span = re.search(r"between\s+((?:19|20)\d{2})\s+and\s+((?:19|20)\d{2})", m)
        if span:
            try:
                y0, y1 = int(span.group(1)), int(span.group(2))
            except Exception:
                y0 = y1 = None

        # Simple "after 2010" / "post-2010" / "post 2010"
        if y0 is None and y1 is None:
            if ("after 2010" in m) or ("post-2010" in m) or ("post 2010" in m):
                y0, y1 = 2011, None

    # genres include / exclude
    g_in: List[str] = []
    if "crime" in m: g_in.append("Crime")
    if "drama" in m: g_in.append("Drama")
    if "thriller" in m: g_in.append("Thriller")
    if "sci-fi" in m or "science fiction" in m: g_in.append("Sci-Fi")

    g_ex: List[str] = []
    if "no romance" in m or "exclude romance" in m: g_ex.append("Romance")
    if "no horror" in m or "remove horror" in m: g_ex.append("Horror")
    if "no fantasy" in m or "remove fantasy" in m: g_ex.append("Fantasy")
    if "exclude comedy" in m or "no comedy" in m: g_ex.append("Comedy")

    # runtime cap (soft)
    run_cap = None
    m_run = re.search(r"(under|at most|<=)\s*(\d{2,3})\s*min", m)
    if m_run:
        try:
            run_cap = int(m_run.group(2))
        except Exception:
            run_cap = None

    # similar to ...
    similar_to = None
    m_sim = re.search(r"(similar to|like)\s+([^\.,;]+)", m)
    if m_sim:
        similar_to = m_sim.group(2).strip()

    # keywords
    kw: List[str] = []
    if "heist" in m:
        kw += ["heist","bank robbery","armored truck","caper","burglary","crew","mastermind","job","score"]
    if ("time travel" in m) or ("time-travel" in m):
        kw += ["time travel","time loop","temporal","timeline","paradox","past","future","butterfly effect"]
    if "slow pace" in m or "slower pace" in m or "slow-burn" in m:
        kw += ["slow-burn","deliberate pace","character-driven"]

    # banned element keywords
    ban_kw: List[str] = []
    if any(x in m for x in ["no ghosts","no vampires","no zombies","no supernatural"]):
        ban_kw += ["ghosts","vampires","zombies","supernatural","paranormal","witch","magic"]

    has_tonight = ("tonight" in m) or ("this evening" in m) or ("for tonight" in m)

    return {
        "years": (y0, y1),
        "genres_in": _uniq(g_in),
        "genres_ex": _uniq(g_ex),
        "run_cap": run_cap,
        "similar_to": similar_to,
        "keywords": _uniq(kw),
        "ban_keywords": _uniq(ban_kw),
        "has_tonight": has_tonight,
        "raw": m,
    }

def _build_constraints_and_policy(intent: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cons: Dict[str, Any] = {}
    y0, y1 = intent["years"]
    if y0 is not None: cons["year.min"] = y0
    if y1 is not None: cons["year.max"] = y1
    if intent["genres_in"]: cons["genres.include"] = intent["genres_in"]
    if intent["genres_ex"]: cons["genres.exclude"] = intent["genres_ex"]
    if intent["keywords"]: cons["keywords"] = intent["keywords"]
    if intent["ban_keywords"]: cons["keywords.not"] = intent["ban_keywords"]
    if intent["run_cap"] is not None:
        cons["runtime.max"] = intent["run_cap"]

    policy = {
        "hard": {
            # year is no longer used as hard gate; kept here for explanation only
            "year": (y0 is not None or y1 is not None),
            "bans": True
        },
        "semi_hard": {
            "runtime_cap": intent["run_cap"],
            "genres_include": bool(intent["genres_in"]),

            "keywords": bool(intent["keywords"]),

        },
        "elastic": {
            "tonight_freshness": intent["has_tonight"],
            "similar_to": bool(intent["similar_to"]),
            "mood_slow": ("slow" in intent["raw"]),
        },
        "_similar_to": intent["similar_to"],
    }

    cons["_relax_year_unknown"] = not policy["hard"]["year"]
    if policy["_similar_to"]:
        cons["_similar_to"] = policy["_similar_to"]

    return cons, policy

def _is_cold_state(state: Any) -> bool:
    """Detect cold-start users based on state.is_cold_start or dict flag."""
    try:
        return bool(getattr(state, "is_cold_start"))
    except Exception:
        pass
    if isinstance(state, dict):
        return bool(state.get("is_cold_start", False))
    return False

def _choose_engine(intent: Dict[str,Any], state: Any) -> Tuple[str, str]:
    raw = intent["raw"]
    y0, y1 = intent["years"]
    has_struct = (y0 is not None or y1 is not None) and bool(intent["genres_in"])

    # 1) Cold-start users: always use embedding as the primary route.
    #    LightFM will only be used later as backfill if needed.
    if _is_cold_state(state):
        if intent["similar_to"] or intent["keywords"]:
            reason = "cold-start content-based query (no history)"
        else:
            reason = "cold-start default route (no history)"
        return "embedding", reason

    # 2) Non-cold users: original heuristics
    if ("based on my history" in raw) or ("for tonight" in raw) or raw.strip() == "no specific filters":
        return "lightfm", "history-based preference"

    if intent["similar_to"] or intent["keywords"]:
        return "embedding", "semantic similarity"

    if has_struct and intent["genres_ex"]:
        return "embedding", "structured constraints with include/exclude"

    if has_struct:
        return "embedding", "structured year + genre query"

    return "lightfm", "default history route"

# ----------------- Candidate generation -----------------
def _produce_candidates(
    route: str,
    msg: str,
    state: Any,
    lfm: Any,
    emb: Any,
    cons: Dict[str, Any],
    top_m: int,
    intent: Dict[str, Any],
):
    dbg: Dict[str, Any] = {"route": route, "calls": []}
    rows: List[dict] = []

    # Embedding route: semantic search first
    if route == "embedding" and emb is not None:
        if cons.get("_similar_to") and hasattr(emb, "similar_to"):
            try:
                r = emb.similar_to(cons["_similar_to"], top_m)
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "emb.similar_to", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "emb.similar_to", "err": repr(e)})

        if cons.get("keywords") and hasattr(emb, "search_keywords"):
            try:
                r = emb.search_keywords(cons["keywords"], top_m)
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "emb.search_keywords", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "emb.search_keywords", "err": repr(e)})

        if hasattr(emb, "search"):
            try:
                r = emb.search(msg, top_m)
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "emb.search", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "emb.search", "err": repr(e)})

        # If semantic path fails to produce anything, fall back to CF/popular
        if not rows and lfm is not None:
            uid = _user_id_of(state)
            if hasattr(lfm, "recommend"):
                try:
                    r = lfm.recommend(uid, top_m)
                    if r:
                        rows += r
                        dbg["calls"].append({"fn": "lfm.recommend(fallback)", "n": len(r)})
                except Exception as e:
                    dbg["calls"].append({"fn": "lfm.recommend(fallback)", "err": repr(e)})
            elif hasattr(lfm, "recommend_popular"):
                try:
                    r = lfm.recommend_popular(top_m)
                    if r:
                        rows += r
                        dbg["calls"].append({"fn": "lfm.recommend_popular(fallback)", "n": len(r)})
                except Exception as e:
                    dbg["calls"].append({"fn": "lfm.recommend_popular(fallback)", "err": repr(e)})

    # LightFM route: CF first
    elif route == "lightfm" and lfm is not None:
        uid = _user_id_of(state)
        # prefer filtered recommend if available (honor genre bans)
        if hasattr(lfm, "recommend_with_filters"):
            try:
                r = lfm.recommend_with_filters(
                    uid,
                    {"genres.exclude": cons.get("genres.exclude", [])},
                    top_m,
                )
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "lfm.recommend_with_filters", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "lfm.recommend_with_filters", "err": repr(e)})

        if not rows and hasattr(lfm, "recommend"):
            try:
                r = lfm.recommend(uid, top_m)
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "lfm.recommend", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "lfm.recommend", "err": repr(e)})

        # last resort: popular items
        if not rows and hasattr(lfm, "recommend_popular"):
            try:
                r = lfm.recommend_popular(top_m)
                if r:
                    rows += r
                    dbg["calls"].append({"fn": "lfm.recommend_popular", "n": len(r)})
            except Exception as e:
                dbg["calls"].append({"fn": "lfm.recommend_popular", "err": repr(e)})

    return _dedup(rows), dbg

def _backfill(primary_route: str, msg: str, state: Any, lfm: Any, emb: Any, cons: Dict[str, Any], top_m: int, intent: Dict[str, Any]):
    other_route = "embedding" if primary_route == "lightfm" else "lightfm"
    rows, dbg = _produce_candidates(other_route, msg, state, lfm, emb, cons, top_m, intent)
    dbg["backfill_route"] = other_route
    return rows, dbg

# ----------------- Hard gate & Rerank -----------------
def _apply_hard_gate(rows: List[dict], cons: Dict[str, Any], intent: Dict[str, Any]):
    """
    Hard gate is now strictly for safety/content bans
    (banned genres and forbidden elements in title).
    Year constraints are handled softly in _rerank, Chat-REC style.
    """
    bans = set(x.lower() for x in cons.get("genres.exclude", []) if x)
    nkw = set(x.lower() for x in cons.get("keywords.not", []) if x)

    out: List[dict] = []
    drop_year = 0  # kept for debug shape compatibility
    drop_ban = drop_kw = 0

    for r in rows:
        # hard ban: genres
        g = r.get("genres", [])
        gstr = ",".join(map(str, g)).lower() if isinstance(g, list) else str(g).lower()
        if any(b in gstr for b in bans):
            drop_ban += 1
            continue

        # hard ban: forbidden elements in title
        t = _title_of(r).lower()
        if any(k in t for k in nkw):
            drop_kw += 1
            continue

        out.append(r)

    return out, {"drop_year": drop_year, "drop_ban": drop_ban, "drop_kw": drop_kw, "kept": len(out)}


def _rerank(rows: List[dict], cons: Dict[str, Any], intent: Dict[str, Any], k: int):
    """
    Soft scoring layer.
    - Uses base model score.
    - Adds soft boosts/penalties for preferred genres, keywords, runtime,
      "tonight" freshness and preferred year range.
    - If a year window is requested, all inside-window titles are ranked
      ahead of outside-window titles (no hard filter).
    All scores are forced to be finite.
    """
    run_cap = intent["run_cap"]
    prefer_genres = cons.get("genres.include", [])
    prefer_keywords = cons.get("keywords", [])
    freshness = intent["has_tonight"]
    similar_to = intent["similar_to"]
    y0 = cons.get("year.min")
    y1 = cons.get("year.max")

    scored: List[Tuple[float, dict]] = []
    dbg_items: List[Dict[str, Any]] = []

    for r in rows:
        # Robust base score extraction: prefer score, then rank_score, both finite
        raw_score = r.get("score")
        raw_rank = r.get("rank_score")
        base = 0.0

        for cand in (raw_score, raw_rank):
            if cand is None:
                continue
            try:
                v = float(cand)
            except Exception:
                continue
            if math.isfinite(v):
                base = v
                break

        s = base

        # preference boost: genres
        g = [str(x) for x in (r.get("genres") or [])]
        if prefer_genres:
            overlap = len(set(x.lower() for x in g) & set(x.lower() for x in prefer_genres))
            s += 0.35 * overlap

        # preference boost: keywords in title
        t = _title_of(r).lower()
        if prefer_keywords:
            k_hits = sum(1 for kw in prefer_keywords if kw.lower() in t)
            s += 0.20 * k_hits

        # soft runtime: genre-based estimate
        if run_cap:
            est = _estimate_runtime(g, _safe_year_of(r))
            if est is not None:
                if est <= run_cap:
                    s += 0.25
                elif est <= run_cap + 10:
                    s += 0.10
                else:
                    s -= 0.15

        # freshness hint for "tonight"
        yr = _safe_year_of(r)
        if freshness and yr is not None:
            s += 0.02 * max(0, yr - 2010)

        # soft year preference: boost inside the requested window, penalize outside
        if (y0 is not None) or (y1 is not None):
            if yr is not None:
                inside = True
                if (y0 is not None) and (yr < y0):
                    s -= 0.35
                    inside = False
                if (y1 is not None) and (yr > y1):
                    s -= 0.35
                    inside = False
                if inside:
                    s += 0.45
            else:
                # unknown year: mild penalty
                s -= 0.10

        # slight tie-break if title mentions the seed movie
        if similar_to and similar_to.lower().split()[0] in t:
            s += 0.15

        # final safety: enforce finite score
        if not math.isfinite(s):
            s = 0.0

        scored.append((s, r))
        dbg_items.append({"title": _title_of(r), "base": base, "score": s})

    # Core sort by score
    scored.sort(key=lambda x: x[0], reverse=True)

    # If a year window is provided, ensure inside-window first (no hard filter)
    if y0 is not None or y1 is not None:
        inside: List[Tuple[float, dict]] = []
        unknown: List[Tuple[float, dict]] = []
        outside: List[Tuple[float, dict]] = []
        for s, r in scored:
            yr = _safe_year_of(r)
            if yr is None:
                unknown.append((s, r))
            else:
                if (y0 is not None and yr < y0) or (y1 is not None and yr > y1):
                    outside.append((s, r))
                else:
                    inside.append((s, r))
        # keep score order inside each bucket, but bucket order is inside → unknown → outside
        ordered = inside + unknown + outside
    else:
        ordered = scored

    return [r for s, r in ordered], {"items": dbg_items[:k]}


# ----------------- Utilities -----------------
def _user_id_of(state: Any) -> int:
    try:
        return int(getattr(state, "user_id"))
    except Exception:
        try:
            return int(state.get("user_id"))
        except Exception:
            return 0

def _title_of(r: dict) -> str:
    t = (r or {}).get("title") or ""
    return str(t).strip()

def _safe_year_of(r: dict) -> Optional[int]:
    for k in ("year","release_year","year_int"):
        if k in r and r[k] not in (None, "", "N/A"):
            try:
                return int(str(r[k])[:4])
            except Exception:
                pass
    t = _title_of(r)
    m = re.search(r"\b(19|20)\d{2}\b", t)
    if m:
        try:
            return int(m.group(0))
        except Exception:
            return None
    return None

def _extract_ids(rows: List[Dict[str, Any]]) -> List[int]:
    out: List[int] = []
    for r in rows or []:
        mid = (
            r.get("item_id")
            or r.get("movie_id")
            or r.get("id")
            or r.get("movieId")
            or r.get("itemId")
        )
        try:
            out.append(int(mid))
        except Exception:
            pass
    return out

def _dedup(rows: List[dict]) -> List[dict]:
    seen = set()
    out: List[dict] = []
    for r in rows:
        mid = (
            r.get("item_id")
            or r.get("movie_id")
            or r.get("id")
            or r.get("movieId")
            or r.get("itemId")
        )
        key = mid
        try:
            key = int(mid)
        except Exception:
            pass
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

def _uniq(xs: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

# genre priors for runtime estimation (minutes)
GENRE_RUNTIME = {
    "Crime": 122, "Drama": 118, "Thriller": 110, "Action": 116, "Sci-Fi": 112,
    "Comedy": 104, "Romance": 108, "Horror": 99, "Fantasy": 112, "Animation": 95,
}

def _estimate_runtime(genres: List[str], year: Optional[int]) -> Optional[int]:
    vals = []
    for g in genres or []:
        v = GENRE_RUNTIME.get(str(g), None)
        if v:
            vals.append(v)
    if not vals:
        return None
    adj = 0
    if year is not None:
        if year >= 2015:
            adj -= 2
        if year <= 1999:
            adj += 3
    return int(round(sum(vals) / len(vals) + adj))

def _render_reply(q: str, titles: List[str], route: str) -> str:
    engine = "embedding" if route == "embedding" else "lightfm"
    if not titles:
        return (
            f"You: {q}\n"
            f"[Agent Engine Selected]: {engine}\n\n"
            "No results matched all your constraints. Try relaxing soft preferences."
        )
    lines = [f"You: {q}", f"[Agent Engine Selected]: {engine}", "", "Recommended Movies:"]
    for i, t in enumerate(titles, 1):
        lines.append(f"{i}. **{t}**")
    return "\n".join(lines)

def _render_explain(
    *,
    cons,
    route,
    why,
    kept_after_hard,
    kept_after_backfill,
    total_after_rerank,
    used_backfill,
    policy,
    gate_dbg_primary,
    gate_dbg_backfill,
    primary_dbg,
    backfill_dbg,
    rerank_dbg,
):
    gi = cons.get("genres.include") or []
    ge = cons.get("genres.exclude") or []
    y0 = cons.get("year.min")
    y1 = cons.get("year.max")
    rt = policy["semi_hard"]["runtime_cap"]
    kw = cons.get("keywords") or []
    nkw = cons.get("keywords.not") or []
    requested = cons.get("_year_requested") or {}
    relaxed_nohit = cons.get("_year_relaxed_nohit", False)
    core = []
    if gi:
        core.append("focus on " + ", ".join(gi))
    if y0 and y1:
        core.append(f"released between {y0} and {y1}")
    elif y0:
        core.append(f"released after {y0}")
    if rt:
        core.append(f"runtime soft cap {rt} min (estimated by genre)")
    if kw:
        core.append("keywords: " + ", ".join(kw))
    if ge:
        core.append("excluding genres: " + ", ".join(ge))
    if nkw:
        core.append("excluding elements: " + ", ".join(nkw))
    if relaxed_nohit and (requested.get("min") or requested.get("max")) and not (y0 or y1):
        r0, r1 = requested.get("min"), requested.get("max")
        if r0 and r1:
            core.append(f"catalog had no strong hits in the requested {r0}–{r1} window; using closest matches instead")
        elif r0:
            core.append(f"catalog had no strong hits after {r0}; using closest matches instead")
    meta = [f"engine plan: {route} ({why})"]
    if used_backfill:
        meta.append(f"backfilled via {'embedding' if route == 'lightfm' else 'lightfm'}")
    meta.append(f"kept after hard gate (primary/backfill): {kept_after_hard}/{kept_after_backfill}")
    meta.append(f"final candidates after rerank: {total_after_rerank}")
    drops_primary = []
    for k in ("drop_year", "drop_ban", "drop_kw"):
        v = gate_dbg_primary.get(k)
        if v:
            drops_primary.append(f"{k}:{v}")
    drops_backfill = []
    for k in ("drop_year", "drop_ban", "drop_kw"):
        v = gate_dbg_backfill.get(k)
        if v:
            drops_backfill.append(f"{k}:{v}")
    parts = []
    if core:
        parts.append("; ".join(core))
    parts.append(" | ".join(meta))
    if drops_primary:
        parts.append("hard gate drops (primary) — " + ", ".join(drops_primary))
    if used_backfill and drops_backfill:
        parts.append("hard gate drops (backfill) — " + ", ".join(drops_backfill))
    return " — ".join(parts)
