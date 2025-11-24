# -*- coding: utf-8 -*-
"""
Dump candidates JSONL for the LightFM route.
If LightFM artifacts/engine are unavailable, fallback to Most-Popular@train.

Output JSONL lines:
{"user_id": int, "candidates": [ids], "liked": [ids], "positives": [ids]}
"""
import os, json, argparse
import pandas as pd

def _unique_keep_order(seq):
    seen=set(); out=[]
    for x in seq:
        if x not in seen:
            out.append(x); seen.add(x)
    return out

def _load_pickle(p):
    import pickle
    try:
        return pickle.load(open(p, "rb"))
    except Exception:
        return pickle.load(open(p, "rb"), encoding="latin1")

def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "item_id" in df.columns and "movie_id" not in df.columns:
        df.rename(columns={"item_id":"movie_id"}, inplace=True)
    if "y" not in df.columns:
        if "rating" in df.columns:
            df["y"] = (df["rating"] >= 4).astype(int)
        else:
            df["y"] = 1
    df["movie_id"] = df["movie_id"].astype(int)
    return df

def _take_recent_positives(df: pd.DataFrame, user_id: int, max_n: int):
    cols = ["movie_id"] + (["timestamp"] if "timestamp" in df.columns else [])
    g = df[(df["user_id"]==user_id) & (df["y"]==1)][cols].copy()
    if "timestamp" in g.columns:
        g = g.sort_values("timestamp", ascending=False)
    return g["movie_id"].astype(int).head(max_n).tolist()

def _fallback_popular_candidates(train_df: pd.DataFrame, user_id: int, k: int):
    seen = set(train_df[train_df["user_id"]==user_id]["movie_id"].astype(int).tolist())
    pop = (
        train_df[train_df["y"]==1]
        .groupby("movie_id")["user_id"].nunique()
        .sort_values(ascending=False)
        .index.astype(int)
        .tolist()
    )
    out = [mid for mid in pop if mid not in seen]
    return out[:k]

def main():
    ap = argparse.ArgumentParser()
    # پیش‌فرض‌ها از ENV یا مسیرهای امن
    ap.add_argument("--artifacts_dir", type=str,
                    default=os.environ.get("LFM_ART", "/content/artifacts_lfm"))
    ap.add_argument("--out_jsonl", type=str,
                    default=os.environ.get("OUT_JSONL", "/content/cands_lightfm.jsonl"))
    ap.add_argument("--cand_k", type=int, default=20)
    ap.add_argument("--max_user_history", type=int, default=5)
    ap.add_argument("--users_subset", type=str, default="")
    ap.add_argument("--min_positives", type=int, default=1)
    args = ap.parse_args()

    # اعتبارسنجی دوستانه
    if not args.artifacts_dir:
        raise SystemExit("ERROR: --artifacts_dir لازم است (یا ENV=LFM_ART را ست کنید).")
    split_pkl = os.path.join(args.artifacts_dir, "lightfm_split.pkl")
    if not os.path.exists(split_pkl):
        raise SystemExit(f"ERROR: split not found: {split_pkl}")

    if not args.out_jsonl:
        raise SystemExit("ERROR: --out_jsonl لازم است (یا ENV=OUT_JSONL را ست کنید).")

    sp = _load_pickle(split_pkl)
    train_df = sp.get("train_df", None)
    test_df  = sp.get("test_df", None) or sp.get("test", None)
    if train_df is None or test_df is None:
        raise SystemExit("ERROR: split pickle must contain train_df and test_df/test")

    train_df = _norm(train_df)
    test_df  = _norm(test_df)

    eng = None
    try:
        import sys
        if "/content" not in sys.path:
            sys.path.insert(0, "/content")
        from recsys_unified import RecSysEngine
        eng = RecSysEngine(artifacts_dir=args.artifacts_dir)
    except Exception as e:
        print("[warn] RecSysEngine unavailable -> fallback to Most-Popular. err=", repr(e))
        eng = None

    if args.users_subset.strip():
        ulist = [int(u.strip()) for u in args.users_subset.split(",") if u.strip().isdigit()]
        users = sorted(set(ulist))
    else:
        users = sorted(set(test_df["user_id"].astype(int).tolist()))

    n = 0
    with open(args.out_jsonl, "w", encoding="utf-8") as out_fh:
        for u in users:
            positives = test_df[(test_df["user_id"]==u) & (test_df["y"]==1)]["movie_id"].astype(int).tolist()
            positives = _unique_keep_order(positives)
            if len(positives) < int(args.min_positives):
                continue

            liked = _take_recent_positives(train_df, u, args.max_user_history)
            liked = _unique_keep_order(liked)[:args.max_user_history]

            if eng is not None:
                try:
                    # اگر متد recommend_by_lightfm در RecSysEngine نداری، از base_candidates استفاده کن:
                    try:
                        recs = eng.recommend_by_lightfm(u, top_n=int(args.cand_k))
                    except AttributeError:
                        recs = eng.base_candidates(u, cand_k=int(args.cand_k))
                    cands = []
                    for r in recs:
                        if isinstance(r, dict) and "movie_id" in r:
                            cands.append(int(r["movie_id"]))
                        else:
                            cands.append(int(r))
                except Exception as e:
                    print(f"[warn] LightFM recommend failed for user {u} -> fallback. err=", repr(e))
                    cands = _fallback_popular_candidates(train_df, u, int(args.cand_k))
            else:
                cands = _fallback_popular_candidates(train_df, u, int(args.cand_k))

            seen = set(train_df[train_df["user_id"]==u]["movie_id"].astype(int).tolist())
            cands = [mid for mid in cands if mid not in seen]
            cands = _unique_keep_order(cands)[:args.cand_k]
            if not cands:
                continue

            out_fh.write(json.dumps({
                "user_id": int(u),
                "candidates": cands,
                "liked": liked,
                "positives": positives
            }, ensure_ascii=False) + "\n")
            n += 1

    print(f"[OK] wrote {n} lines to {args.out_jsonl}")

if __name__ == "__main__":
    main()
