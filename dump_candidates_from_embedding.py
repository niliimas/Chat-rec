# -*- coding: utf-8 -*-
"""
Build a candidates dump JSONL for the Embedding route:
Each line: {"user_id": int, "candidates": [ids], "liked": [ids], "positives": [ids]}
"""
import os, json, argparse
import pandas as pd

# ------------------ utils ------------------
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
            df["y"] = (df["rating"]>=4).astype(int)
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

# ------------------ main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_root", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--cand_k", type=int, default=20)
    ap.add_argument("--max_user_history", type=int, default=5)
    ap.add_argument("--users_subset", type=str, default="")
    ap.add_argument("--min_positives", type=int, default=1)
    args = ap.parse_args()

    meta_path = os.path.join(args.emb_root, "dense_cooc_knn_final_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta not found: {meta_path}")
    meta = json.load(open(meta_path, "r", encoding="utf-8"))

    split_path = meta.get("split_path")
    if not split_path or not os.path.exists(split_path):
        raise FileNotFoundError(f"split not found: {split_path}")
    sp = _load_pickle(split_path)

    train_df = sp.get("train_df", None)
    test_df  = sp.get("test_df", None) or sp.get("test", None)
    if train_df is None or test_df is None:
        raise RuntimeError("split pickle must contain train_df and test_df/test")

    train_df = _norm(train_df)
    test_df  = _norm(test_df)

    import sys
    if args.emb_root not in sys.path:
        sys.path.insert(0, args.emb_root)
    from dense_knn_cooc_infer import DenseKNNCoocRecommender
    rec = DenseKNNCoocRecommender(args.emb_root)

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

            cands = rec.recommend_for_user(int(u), topn=int(args.cand_k))
            cands = [int(x) for x in cands]

            # remove seen + dedup + trim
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
