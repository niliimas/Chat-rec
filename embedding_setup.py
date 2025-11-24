# -*- coding: utf-8 -*-
"""
embedding_setup.py — Embedding route setup for recsys_unified

What it does:
- Verifies required embedding artifacts under emb_root (meta/module/CSV/split).
- Safely (re)writes dense_knn_cooc_infer.py with a version aligned to recsys_unified.
- Repairs/completes meta with required keys + defaults.
- Smoke test import + optional quick-eval (P@5/R@5/NDCG@5/HR@20/MRR@20).
- Preview recommendations for a few sample users.

Note: This is not a chat/serve script; it's a setup/validation utility.
"""

import os, sys, re, json, glob, pickle, argparse, textwrap
import numpy as np
import pandas as pd

# --------------------------------------------------------------------
#  Utils
# --------------------------------------------------------------------
def _exists(p): return p and os.path.exists(p)
def _add_sp(path):
    if path not in sys.path: sys.path.insert(0, path)

def _write_module(root: str):
    """Write/overwrite dense_knn_cooc_infer.py with a version aligned to recsys_unified.EmbeddingEngine"""
    code = r'''
import os, json, pickle, numpy as np, pandas as pd, ast
from collections import defaultdict, Counter

def _l2v(v):
    v = np.asarray(v, dtype="float32")
    n = np.linalg.norm(v) + 1e-8
    return (v / n).astype("float32")

def _l2m(X):
    X = np.asarray(X, dtype="float32")
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n==0] = 1.0
    return (X / n).astype("float32")

class DenseKNNCoocRecommender:
    def __init__(self, root):
        self.root = root
        meta_path = os.path.join(root, "dense_cooc_knn_final_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta file not found: {meta_path}")
        with open(meta_path) as f:
            self.meta = json.load(f)

        # ---------- fused items (robust loader: dict or ndarray) ----------
                # --- fused items: accept multiple formats ---
        with open(self.meta["fused_items_path"], "rb") as f:
            ip = pickle.load(f)

        mids = None
        I = None

        # Case A: {'emb_norm': {mid: vec}, 'movie_ids': [...]}
        if isinstance(ip, dict) and "emb_norm" in ip:
            mids = ip.get("movie_ids") or list(ip["emb_norm"].keys())
            I = np.vstack([ip["emb_norm"][m] for m in mids]).astype("float32")

        # Case B: flat mapping {mid: vec}  ← همین فرمت فعلی شما
        elif isinstance(ip, dict) and all(isinstance(k, (str, int)) for k in ip.keys()):
            order = sorted(ip.keys(), key=lambda x: int(x))
            mids = [str(k) for k in order]
            I = np.vstack([ip[k] for k in order]).astype("float32")

        # Case C: array-like + explicit movie_ids in meta
        elif isinstance(ip, (list, tuple, np.ndarray)) and self.meta.get("movie_ids"):
            mids = [str(x) for x in self.meta["movie_ids"]]
            I = np.vstack(ip).astype("float32")

        else:
            raise ValueError("Unsupported fused_items format; expected {'emb_norm':{id:vec}} or flat {id:vec}.")

        self.mids = [str(m) for m in mids]
        self.mid2idx = {m: i for i, m in enumerate(self.mids)}
        self.I = _l2m(I)


        # ---------- users (robust: dict or (user_ids, emb)) ----------
        with open(self.meta["user_vec_path"], "rb") as f:
            up = pickle.load(f)

        self.user_vec = {}
        if isinstance(up, dict) and isinstance(up.get("emb"), dict):
            for u, v in up["emb"].items():
                self.user_vec[int(u)] = _l2v(v)
        elif isinstance(up, dict) and isinstance(up.get("emb"), (np.ndarray, list)):
            U = np.asarray(up["emb"], dtype="float32")
            ids = up.get("user_ids") or list(range(len(U)))
            for u, v in zip(ids, U):
                self.user_vec[int(u)] = _l2v(v)
        else:
            raise ValueError("Unsupported user_vec format; expected dict{emb: dict or array} (+ user_ids).")

        # ---------- split ----------
        with open(self.meta["split_path"], "rb") as f:
            sp = pickle.load(f)
        tr = sp["train_df"].copy()
        if "movie_id" not in tr.columns and "item_id" in tr.columns:
            tr.rename(columns={"item_id":"movie_id"}, inplace=True)
        tr["movie_id"] = tr["movie_id"].astype(int).astype(str)
        if "y" not in tr.columns:
            tr["y"] = (tr["rating"]>=4).astype(int)
        self.train = tr

        # positives for IDF + simple co-occur
        pos = tr[tr["y"]==1][["user_id","movie_id","timestamp"]].copy()
        self.df_map = pos.groupby("movie_id")["user_id"].nunique().to_dict()
        self.Nu = int(pos["user_id"].nunique())

        self.cooc = defaultdict(lambda: Counter())
        for u, g in pos.groupby("user_id"):
            items = g["movie_id"].tolist()
            for i in range(len(items)):
                ai = items[i]
                for j in range(i+1, len(items)):
                    aj = items[j]
                    self.cooc[ai][aj] += 1
                    self.cooc[aj][ai] += 1

        # movies (title/year/genres/overview for downstream)
        movies_csv = self.meta.get("movies_csv", os.path.join(self.root, "movies_full_final.csv"))
        dfm = pd.read_csv(movies_csv)
        dfm["movie_id"] = dfm["movie_id"].astype(int).astype(str)

        def _glist(x):
            if isinstance(x, list): return [str(t).strip() for t in x if str(t).strip()]
            if x is None or (isinstance(x, float) and pd.isna(x)): return []
            s = str(x)
            try:
                v = ast.literal_eval(s)
                if isinstance(v, list): return [str(t).strip() for t in v if str(t).strip()]
            except: pass
            return [t.strip() for t in s.replace("|", ",").split(",") if t.strip()]

        getcol = lambda name, default="": (dfm[name] if name in dfm.columns else pd.Series([default]*len(dfm)))
        if "genres" in dfm.columns:
            dfm["__genres__"] = dfm["genres"].apply(_glist)
        else:
            dfm["__genres__"] = [[] for _ in range(len(dfm))]
        dfm["__year__"] = (getcol("release_year").fillna(getcol("year"))).astype(str)
        dfm["__title__"] = getcol("title").astype(str)
        dfm["__overview__"] = getcol("overview").astype(str)

        self.mid2genres   = dict(zip(dfm["movie_id"], dfm["__genres__"]))
        self.mid2year     = dict(zip(dfm["movie_id"], dfm["__year__"]))
        self.mid2title    = dict(zip(dfm["movie_id"], dfm["__title__"]))
        self.mid2overview = dict(zip(dfm["movie_id"], dfm["__overview__"]))

        th = self.meta.get("segment_thresholds", {"cold_max":3, "medium_max":10})
        self.cold_max   = int(th.get("cold_max", 3))
        self.medium_max = int(th.get("medium_max",10))

    def _segment(self, u):
        npos = int(self.train[(self.train["user_id"]==u) & (self.train["y"]==1)].shape[0])
        if npos <= self.cold_max: return "cold"
        if npos <= self.medium_max: return "medium"
        return "heavy"

    def _params(self, seg):
        def g(key, default=None):
            return self.meta.get(f"{key}_{seg}", self.meta.get(key, default))
        return dict(
            gamma_dense = float(g("gamma_dense", 0.004)),
            gamma_cooc  = float(g("gamma_cooc", 0.10)),
            min_cnt     = int(g("min_cnt", 4)),
            hl_days     = float(g("half_life_days", 28.0)),
            top_r_anchors = int(g("top_r_anchors", 50)),
            top_dense_cands = int(g("top_dense_cands", 200)),
            mmr_pool    = int(g("mmr_pool", 0)),      # 0 => skip MMR
            mmr_lambda  = float(g("mmr_lambda", 1.0)),# 1.0 => skip MMR
            genre_penalty = float(self.meta.get("genre_penalty", 0.0)),
        )

    def _recent_positives(self, u, hl_days, top_r_anchors):
        g = self.train[(self.train["user_id"]==u) & (self.train["y"]==1)][["movie_id","timestamp"]].copy()
        if g.empty: return []
        g = g.sort_values("timestamp", ascending=False)
        t0 = g["timestamp"].max()
        out=[]
        for mid, ts in g.itertuples(index=False):
            j = self.mid2idx.get(str(mid))
            if j is None: continue
            w = 0.5 ** (max(0.0, (t0-ts)/(60*60*24.0))/hl_days) if hl_days>0 else 1.0
            out.append((str(mid), j, float(w)))
            if len(out) >= top_r_anchors: break
        return out

    # ------- NEW: scored API (recommended for downstream pipelines) -------
    def recommend_for_user_scored(self, user_id, topn=20, **overrides):
        u = int(user_id)
        if u not in self.user_vec: return []
        seg = self._segment(u)
        p = self._params(seg)
        for k,v in overrides.items():
            if k in p: p[k]=v

        uv = self.user_vec[u]
        s_dense = self.I @ uv

        # filter seen
        seen = set(self.train[self.train["user_id"]==u]["movie_id"].astype(str).tolist())
        for mid in seen:
            j = self.mid2idx.get(mid)
            if j is not None: s_dense[j] = -1e9

        # dense candidate pool
        if p["mmr_pool"]<=0 or p["mmr_lambda"]>=0.999:
            cand_idx = list(np.argsort(-s_dense)[:p["top_dense_cands"]])
        else:
            pool = np.argsort(-s_dense)[:p["mmr_pool"]]
            cand_idx = list(pool[:p["top_dense_cands"]])

        cand_mids = [self.mids[j] for j in cand_idx]
        score = {m: float(s_dense[self.mid2idx[m]]) for m in cand_mids}

        anchors = self._recent_positives(u, p["hl_days"], p["top_r_anchors"])

        def _idf(mid):
            df = float(self.df_map.get(mid, 0.0))
            return np.log(self.Nu / (1.0 + df)) if self.Nu>0 else 0.0

        # dense + cooc signals
        for a_mid, a_idx, w in anchors:
            if w <= 0: continue
            v = self.I[a_idx]
            sims = self.I[cand_idx] @ v  # cosine (L2-normalized)
            for pos_idx, m in enumerate(cand_mids):
                score[m] += p["gamma_dense"] * w * float(sims[pos_idx])
            co = self.cooc.get(a_mid, None)
            if co:
                for m in cand_mids:
                    cij = float(co.get(m, 0.0))
                    if cij >= p["min_cnt"]:
                        score[m] += p["gamma_cooc"] * w * cij * _idf(m)

        # --- OPTIONAL: genre penalty (no overlap with anchor genres) ---
        if p["genre_penalty"] > 0:
            anchor_gen = set()
            for a_mid, _, _ in anchors:
                anchor_gen |= set(self.mid2genres.get(a_mid, []))
            if anchor_gen:
                for m in cand_mids:
                    g = set(self.mid2genres.get(m, []))
                    if not (g & anchor_gen):
                        score[m] -= float(p["genre_penalty"])

        ranked = sorted(cand_mids, key=lambda m: score[m], reverse=True)[:topn]
        return [{"movie_id": m, "score": float(score[m])} for m in ranked]

    # Backward-compatible: IDs only
    def recommend_for_user(self, user_id, topn=20, **overrides):
        rows = self.recommend_for_user_scored(user_id=user_id, topn=topn, **overrides)
        return [r["movie_id"] for r in rows]

    # Convenience: fetch consolidated metadata for a movie_id
    def item_meta(self, movie_id: str):
        mid = str(movie_id)
        return {
            "movie_id": mid,
            "title": self.mid2title.get(mid, ""),
            "year": self.mid2year.get(mid, ""),
            "genres": self.mid2genres.get(mid, []),
            "overview": self.mid2overview.get(mid, "")
        }
'''
    out = os.path.join(root, "dense_knn_cooc_infer.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(code))
    print(f"[OK] wrote module: {out}")

def _newest(patterns):
    cand=[]
    for p in patterns:
        cand += glob.glob(p)
    cand.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cand[0] if cand else None

def _ensure_meta(root: str, auto_fix: bool=True):
    meta_path = os.path.join(root, "dense_cooc_knn_final_meta.json")
    meta = {}
    if _exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f: meta=json.load(f)

    # required defaults
    defaults = {
        "split_path":       os.path.join(root, "lightfm_split.pkl"),
        "movies_csv":       os.path.join(root, "movies_full_final.csv"),
        "gamma_dense":      0.004,
        "gamma_cooc":       0.10,
        "min_cnt":          4,
        "top_dense_cands":  200,
        "top_r_anchors":    50,
        "half_life_days":   28.0,
        "genre_penalty":    0.0,
        "segment_thresholds": {"cold_max":3, "medium_max":10},

        # segments (off by default)
        "mmr_pool_cold":    0, "mmr_lambda_cold":  1.0,
        "mmr_pool_medium":  0, "mmr_lambda_medium":1.0,
        "mmr_pool_heavy":   0, "mmr_lambda_heavy": 1.0,
    }

    # fused_items_path / user_vec_path: best-effort guess if missing
    if not meta.get("fused_items_path"):
        cand = _newest([os.path.join(root,"movie_embeddings_*_fused_*.pkl"),
                        os.path.join(root,"movie_embeddings_*_fused*.pkl"),
                        os.path.join(root,"movie_embeddings_*_info.pkl")])
        if cand: meta["fused_items_path"]=cand
    if not meta.get("user_vec_path"):
        cand = _newest([os.path.join(root,"user_embeddings_*_hist_rocchio.pkl"),
                        os.path.join(root,"user_embeddings_*_hist.pkl")])
        if cand: meta["user_vec_path"]=cand

    for k,v in defaults.items():
        meta.setdefault(k, v)

    required = {
        "split_path": "lightfm_split.pkl",
        "movies_csv": "movies_full_final.csv",
        "fused_items_path": "fused item embeddings (*.pkl)",
        "user_vec_path": "user vectors (*.pkl)",
    }
    missing=[]
    for k,desc in required.items():
        if not _exists(meta.get(k)):
            missing.append(f"{k} -> {desc}")

    if missing:
        print(" Missing required artifacts in emb_root:")
        for x in missing: print("   -", x)
        raise SystemExit(1)

    # Quick quality check for overview coverage (helps LLM explanations)
    try:
        dfm = pd.read_csv(meta["movies_csv"])
        if "overview" not in dfm.columns:
            print("⚠️ movies_csv has no 'overview' column — LLM explanations may be vague.")
        else:
            txt = dfm["overview"].astype(str).str.strip().str.lower()
            empty = txt.eq("") | txt.isin(["nan","none","null"])
            cov = 1.0 - empty.mean()
            if cov < 0.60:
                print(f" overview coverage is low ({cov:.0%}). Consider improving metadata for better explanations.")
    except Exception as e:
        print("[warn] overview coverage check failed:", repr(e))

    if auto_fix:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"[OK] meta is valid and saved → {meta_path}")
    return meta_path, meta

# --------------------------------------------------------------------
#  Quick eval + previews (EmbeddingEngine from recsys_unified)
# --------------------------------------------------------------------
def quick_eval(emb_root: str, k:int=5, cand_k:int=20):
    if "/content" not in sys.path:
        sys.path.insert(0, "/content")
    try:
        from recsys_unified import EmbeddingEngine
    except Exception as e:
        print(" Cannot import recsys_unified. Make sure /content/recsys_unified.py exists.", repr(e))
        raise

    eng = EmbeddingEngine(root=emb_root)
    # If the engine lacks evaluate_base_on_test in your local build, guard it.
    if hasattr(eng, "evaluate_base_on_test"):
        eng.evaluate_base_on_test(k=k, cand_k=cand_k)  # prints metrics
    else:
        print("[warn] EmbeddingEngine.evaluate_base_on_test not found in this build.")

def preview_users(emb_root: str, users: list, topn:int=8, with_scores: bool = True):
    _add_sp(emb_root)
    from dense_knn_cooc_infer import DenseKNNCoocRecommender

    movies_csv = os.path.join(emb_root, "movies_full_final.csv")
    mid2title = {}
    if _exists(movies_csv):
        df = pd.read_csv(movies_csv)
        df["movie_id"]=df["movie_id"].astype(int).astype(str)
        mid2title = df.set_index("movie_id")["title"].to_dict()

    rec = DenseKNNCoocRecommender(emb_root)
    for u in users:
        if with_scores:
            rows = rec.recommend_for_user_scored(int(u), topn=topn)
            pretty = [f"{mid2title.get(r['movie_id'],'unknown')} ({r['movie_id']}) — {r['score']:.4f}" for r in rows]
        else:
            ranked = rec.recommend_for_user(int(u), topn=topn)
            pretty = [f"{mid2title.get(m,'unknown')} ({m})" for m in ranked]
        print(f"U={u} → {pretty}")

# --------------------------------------------------------------------
#  CLI
# --------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_root", type=str, required=True,
                    help="Directory containing embedding artifacts (meta/module/CSV/split)")
    ap.add_argument("--rebuild_module", action="store_true",
                    help="Rewrite dense_knn_cooc_infer.py with aligned version")
    ap.add_argument("--fix_meta", action="store_true",
                    help="Repair/complete meta and save dense_cooc_knn_final_meta.json")
    ap.add_argument("--quick_eval", action="store_true",
                    help="Run base evaluation (P@5/R@5/NDCG@5/HR@20/MRR@20)")
    ap.add_argument("--peek_users", type=str, default="",
                    help="Preview recommendations for sample users, e.g., 196,2,3")
    ap.add_argument("--topn", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cand_k", type=int, default=20)
    args = ap.parse_args()

    root = args.emb_root
    if not os.path.isdir(root):
        print(f"[ERROR] emb_root not found: {root}")
        raise SystemExit(1)

    if args.rebuild_module:
        _write_module(root)

    meta_path, meta = _ensure_meta(root, auto_fix=args.fix_meta or True)

    # smoke import
    try:
        _add_sp(root)
        from dense_knn_cooc_infer import DenseKNNCoocRecommender  # noqa
        print("[OK] dense_knn_cooc_infer import ✓")
    except Exception as e:
        print("❌ import failed:", repr(e))
        raise

    if args.quick_eval:
        quick_eval(root, k=args.k, cand_k=args.cand_k)

    if args.peek_users.strip():
        users = [int(u.strip()) for u in args.peek_users.split(",") if u.strip().isdigit()]
        if users:
            preview_users(root, users, topn=args.topn)

    print("\n[READY] Embedding route is validated and ready to run (chat/agent).")

if __name__ == "__main__":
    main()
