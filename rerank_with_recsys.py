
# -*- coding: utf-8 -*-
"""
Rerank candidates using the internal reranker in recsys_unified.py.
Input JSONL lines:
{"user_id": int, "candidates": [ids], "liked": [ids], "positives": [ids]}

Output JSONL lines:
{
  "user_id": int,
  "route": "lightfm" | "embedding" | "auto",
  "base": [ids],
  "reranked": [ids],
  "liked": [ids],
  "positives": [ids],
  "explanations": {item_id: {...}},
  "explanations_validation": [{"item_id":..,"ev_ok":..,"genre_ok":..,"faithfulness":..}]
}
"""
import os, sys, json, argparse

def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            yield json.loads(s)

def _write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def _ensure_item_fields(rows):
    out = []
    for r in rows or []:
        r = dict(r)
        if "movie_id" not in r and "id" in r:
            r["movie_id"] = r["id"]
        r.setdefault("title", r.get("original_title", ""))
        y = r.get("release_year") or r.get("year") or r.get("release_date_year")
        if y is not None:
            r["year"] = y
        else:
            r.setdefault("year", None)
        g = r.get("genres")
        if isinstance(g, str):
            r["genres"] = [s.strip() for s in g.split(",") if s.strip()]
        elif not isinstance(g, (list, tuple)):
            r["genres"] = []
        r.setdefault("overview", "")
        r.setdefault("score", 1.0)
        out.append(r)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", type=str, default="lightfm", choices=["lightfm","embedding","auto"],
                    help="Which engine to use for base candidates (or auto via AgentRouter).")
    ap.add_argument("--artifacts_dir", type=str, default=os.environ.get("LFM_ART","/content/artifacts_lfm"))
    ap.add_argument("--emb_root", type=str, default=os.environ.get("EMB_ROOT","/content/emb_root"))
    ap.add_argument("--in_jsonl", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--instruction", type=str, default="")
    ap.add_argument("--constraints", type=str, default="")
    args = ap.parse_args()

    if "/content" not in sys.path:
        sys.path.insert(0, "/content")
    from recsys_unified import (
        RecSysEngine, EmbeddingEngine, LLMClient, LLMReranker,
        AgentRouter, _fix_item_meta_row, build_explanations_for_topk_en, _pin_constraints_to_instruction,
        build_user_profile_summary, build_constraints_line
    )

    llm = LLMClient()
    lfm = RecSysEngine(artifacts_dir=args.artifacts_dir)
    emb = None
    if args.route in ("embedding","auto"):
        try:
            emb = EmbeddingEngine(args.emb_root)
        except Exception:
            emb = None

    reranker = LLMReranker(llm,
                           model="llama-3.3-70b-versatile",
                           temperatures=(0.0, 0.4),
                           n_samples=2,
                           alpha=0.45, w_top=1.6, w_mid=1.1, w_tail=1.0,
                           strategy=("blend" if llm.has_client else "none"))

    router = AgentRouter(lfm=lfm, emb=(emb or lfm), llm=llm)

    cons = None
    if args.constraints.strip():
        try:
            cons = json.loads(args.constraints)
        except Exception:
            cons = None
    instr_aug = _pin_constraints_to_instruction(args.instruction or "", cons or {})

    out_rows=[]
    for row in _read_jsonl(args.in_jsonl):
        uid = int(row.get("user_id"))
        cands_in = [int(x) for x in (row.get("candidates") or [])]
        liked = [int(x) for x in (row.get("liked") or [])]
        positives = [int(x) for x in (row.get("positives") or [])]

        if not cands_in:
            continue

        use_route = args.route
        if use_route == "auto":
            decided = router.choose_route(user_id=uid, instruction=instr_aug, top_m_candidates=len(cands_in))
            use_route = decided["route"]

        engine_obj = lfm if use_route=="lightfm" else (emb or lfm)
        selected_engine_str = "lightfm" if use_route=="lightfm" else "embedding"

        cand_rows = engine_obj.get_items_rows_by_ids(cands_in)
        liked_rows = engine_obj.get_items_rows_by_ids(liked) if liked else engine_obj.get_items_rows_by_ids(lfm.liked_history(uid, max_hist=5))
        user_row = engine_obj.get_user_row(uid) if hasattr(engine_obj,"get_user_row") else {"user_id": uid}

        reranked = reranker.rerank(llm,
                                   candidate_rows=cand_rows,
                                   liked_rows=liked_rows,
                                   top_n=min(len(cand_rows), int(args.topk)*2),
                                   user_row=user_row,
                                   instruction=instr_aug)

        base = cands_in[:int(args.topk)]
        reranked_top = [int(x) for x in reranked[:int(args.topk)]]

        explanations, validation = {}, []
        try:
            top_rows = engine_obj.get_items_rows_by_ids(reranked_top)
            top_rows = _ensure_item_fields(top_rows)

            profile_line = build_user_profile_summary({
                "top_genres": (user_row.get("top_genres", []) if isinstance(user_row, dict) else []),
                "recent_likes": liked_rows
            })
            constraints_line = build_constraints_line(cons or {})

            exp_res = build_explanations_for_topk_en(
                llm_client=llm,
                liked_rows=liked_rows[-3:],
                top_rows=top_rows,
                engine=selected_engine_str,
                instruction_en=instr_aug,
                model=None,
                temperature=0.2,
                max_tokens=900,
                profile_line=profile_line,
                constraints_line=constraints_line
            )
            explanations = exp_res.get("explanations") or {}
            validation   = exp_res.get("validation") or []
        except Exception:
            explanations, validation = {}, []

        out_rows.append({
            "user_id": uid,
            "route": use_route,
            "base": base,
            "reranked": reranked_top,
            "liked": liked,
            "positives": positives,
            "explanations": explanations,
            "explanations_validation": validation
        })

    _write_jsonl(out_rows, args.out_jsonl)
    print(f"[OK] wrote {len(out_rows)} lines to {args.out_jsonl}")

if __name__ == "__main__":
    main()


