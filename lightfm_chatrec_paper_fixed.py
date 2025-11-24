from __future__ import annotations
# lightfm_chatrec_paper_fixed.py
# -*- coding: utf-8 -*-

import os, re, ast, random
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd

# ---- Lazy LightFM/Dataset helpers ----
def _get_LightFM():
    try:
        import importlib
        return importlib.import_module("lightfm").LightFM
    except Exception as e:
        raise ImportError(f"LightFM unavailable: {e!r}")

def _get_Dataset():
    try:
        from lightfm.data import Dataset
        return Dataset
    except Exception as e:
        raise ImportError(f"lightfm.data.Dataset unavailable: {e!r}")

# -------------------- Global --------------------
SEED = 42
np.random.seed(SEED); random.seed(SEED)
NUM_THREADS = max(1, min(8, (os.cpu_count() or 4)))

# -------------------- PATHS --------------------
ML100K_BASE      = "/content/drive/MyDrive/chat-rec/ml-100k"
RATINGS_PATH     = f"{ML100K_BASE}/u.data"
USERS_PATH       = f"{ML100K_BASE}/u.user"
TMDB_ITEMS_PATH  = "/content/drive/MyDrive/chat-rec/movies_full_final.csv"

# -------------------- Config --------------------
FEATURE_PRESET = 'id_only'   # 'id_only' یا 'rich'
INCLUDE_DIRECTOR = (FEATURE_PRESET == 'rich')
INCLUDE_CAST     = (FEATURE_PRESET == 'rich')
INCLUDE_KEYWORDS = (FEATURE_PRESET == 'rich')
INCLUDE_POPVOTE_BUCKETS = (FEATURE_PRESET == 'rich')
OVERVIEW_MODE = ('tfidf' if FEATURE_PRESET == 'rich' else 'off')  # "tfidf" | "off"
TFIDF_MAX_FEATS    = 20000
TFIDF_NGRAM_RANGE  = (1,2)
TFIDF_TOP_TERMS_PER_ITEM = 8
CAST_MAX = 5
KW_MAX   = 5

POS_THRESHOLD    = 4
ACTIVE_USERS     = 200
SPLIT_RATIOS     = (0.8, 0.1, 0.1)
ENSURE_POS_IN_TEST = True
ENSURE_POS_IN_VAL  = False

CAND_K      = 20
K_TEST_LIST = (5,)

FIXED_LOSS         = "warp"
FIXED_COMPONENTS   = 192
FIXED_LR           = 0.05
FIXED_USER_ALPHA   = 1e-5
FIXED_ITEM_ALPHA   = 1e-4
FIXED_MAX_SAMPLED  = 100
FINAL_EPOCHS       = 150

MAKE_DUMP          = True
DUMP_PATH          = "/content/cand_dump.jsonl"
DUMP_MAX_HIST      = 5

# ======================= Helpers =======================
GENRE_COLUMNS = [
    "unknown","Action","Adventure","Animation","Children's","Comedy","Crime","Documentary",
    "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller",
    "War","Western"
]

def make_age_bin(age):
    try: a = int(age)
    except Exception: return None
    if   a < 18: return "u18"
    elif a < 25: return "18_24"
    elif a < 35: return "25_34"
    elif a < 45: return "35_44"
    elif a < 50: return "45_49"
    elif a < 56: return "50_55"
    else:        return "56_plus"

def make_year_bin(y):
    try: y = int(y)
    except Exception: return None
    if   y < 1980: return "pre80"
    elif y < 1990: return "80s"
    elif y < 2000: return "90s"
    elif y < 2010: return "00s"
    elif y < 2020: return "10s"
    else:          return "20s"

def make_zip_bucket(z):
    if z is None: return None
    s = str(z).strip()
    if len(s) >= 3 and s[:3].isdigit(): return f"zip3={s[:3]}"
    if len(s) >= 2 and s[:2].isdigit(): return f"zip2={s[:2]}"
    return None

def dcg_at_k(rels):
    rels = np.asarray(rels, dtype=float)
    denom = np.log2(np.arange(2, len(rels)+2))
    return float(np.sum(rels / denom))

def ndcg_at_k(sorted_items, positives_set, k):
    topk = sorted_items[:k]
    rels = [1.0 if it in positives_set else 0.0 for it in topk]
    dcg = dcg_at_k(rels)
    ideal = dcg_at_k([1.0]*min(k, len(positives_set)))
    return 0.0 if ideal == 0 else dcg / ideal

# ======================= Data loading =======================
def _safe_list(x):
    if isinstance(x, list): return [str(t).strip() for t in x if str(t).strip()]
    if isinstance(x, str):
        xs = x.strip()
        try:
            v = ast.literal_eval(xs)
            if isinstance(v, list): return [str(t).strip() for t in v if str(t).strip()]
        except Exception: pass
        parts = re.split(r"[|,;/]", xs)
        return [p.strip() for p in parts if p.strip()]
    return []

def extract_genres_from_binaries(row) -> List[str]:
    out = []
    for g in GENRE_COLUMNS:
        if g in row.index:
            try: v = int(row[g])
            except Exception:
                v = 1 if str(row[g]).strip() in ("1","True","true") else 0
            if v == 1: out.append(g)
    return out

def _year_from_title(t: Optional[str]) -> Optional[int]:
    if not isinstance(t, str): return None
    m = re.search(r"\((\d{4})\)\s*$", t)
    return int(m.group(1)) if m else None

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(RATINGS_PATH, sep="\t", header=None,
                          names=["user_id","item_id","rating","timestamp"])
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["item_id"] = ratings["item_id"].astype(int)

    users = pd.read_csv(USERS_PATH, sep="|", header=None, encoding="latin-1",
                        names=["user_id","age","gender","occ","zip"])[["user_id","age","gender","occ","zip"]]
    users["user_id"] = users["user_id"].astype(int)

    items_raw = pd.read_csv(TMDB_ITEMS_PATH)
    assert "movie_id" in items_raw.columns, "movie_id column not found in items CSV."

    items = pd.DataFrame()
    items["item_id"] = items_raw["movie_id"].astype(int)
    items["title"] = items_raw["title"] if "title" in items_raw.columns else None

    if "release_year" in items_raw.columns:
        items["year"] = items_raw["release_year"]
    else:
        y1 = items["title"].apply(_year_from_title)
        if "release_date" in items_raw.columns:
            y2 = pd.to_datetime(items_raw["release_date"], errors="coerce").dt.year
            items["year"] = y1.fillna(y2)
        else:
            items["year"] = y1

    for g in GENRE_COLUMNS:
        if g not in items_raw.columns: items_raw[g] = 0
    items["genres"] = items_raw.apply(extract_genres_from_binaries, axis=1)

    if "lang" in items_raw.columns: items["lang"] = items_raw["lang"]
    elif "original_language" in items_raw.columns: items["lang"] = items_raw["original_language"]
    else: items["lang"] = None

    items["director"] = items_raw["director"].fillna("").astype(str).replace({"nan":""}) if "director" in items_raw.columns else None
    items["cast"] = items_raw["cast"].apply(_safe_list) if "cast" in items_raw.columns else [[] for _ in range(len(items))]
    items["keywords"] = items_raw["keywords"].apply(_safe_list) if "keywords" in items_raw.columns else [[] for _ in range(len(items))]

    if INCLUDE_POPVOTE_BUCKETS:
        items["vote_avg_bin"] = pd.qcut(items_raw.get("vote_average", pd.Series([0]*len(items_raw))).fillna(0), 5, labels=False, duplicates='drop')
        items["pop_bin"]      = pd.qcut(items_raw.get("popularity", pd.Series([0]*len(items_raw))).fillna(0), 5, labels=False, duplicates='drop')
    else:
        items["vote_avg_bin"] = None
        items["pop_bin"]      = None

    items["overview"] = items_raw["overview"] if "overview" in items_raw.columns else None
    items = items[["item_id","title","year","genres","cast","director","keywords","lang","vote_avg_bin","pop_bin","overview"]]
    return ratings, items, users

# ======================= Overview TF-IDF =======================
def build_overview_tfidf_features(items_df: pd.DataFrame,
                                  max_features=TFIDF_MAX_FEATS,
                                  ngram_range=TFIDF_NGRAM_RANGE,
                                  top_terms=TFIDF_TOP_TERMS_PER_ITEM) -> Dict[int, List[str]]:
    if OVERVIEW_MODE != "tfidf":
        return {int(r.item_id): [] for _,r in items_df.iterrows()}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:
        return {int(r.item_id): [] for _,r in items_df.iterrows()}
    texts = items_df["overview"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                                 stop_words="english", strip_accents="unicode",
                                 min_df=3, max_df=0.7)
    X = vectorizer.fit_transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())
    out = {}
    for idx, item_id in enumerate(items_df["item_id"].tolist()):
        row = X.getrow(idx)
        if row.nnz == 0:
            out[int(item_id)] = []
            continue
        data, cols = row.data, row.indices
        top_idx = np.argsort(-data)[:top_terms]
        terms = [f"ov={vocab[cols[j]]}" for j in top_idx]
        out[int(item_id)] = terms
    return out

# ======================= Feature builders =======================
def build_item_feats(row, ov_terms_map):
    feats = ["bias_i"]
    for g in row.get("genres", []) or []:
        feats.append(f"genre={str(g)}")
    yb = make_year_bin(row.get("year"))
    if yb:
        feats.append(f"year_bin={yb}")
    if pd.notnull(row.get("lang")) and str(row.get("lang")).strip():
        feats.append(f"lang={str(row['lang']).strip()}")
    if INCLUDE_DIRECTOR and pd.notnull(row.get("director")) and str(row.get("director")).strip():
        feats.append(f"dir={str(row['director']).strip()}")
    if INCLUDE_CAST:
        for c in (row.get("cast") or [])[:CAST_MAX]:
            feats.append(f"cast={str(c)}")
    if INCLUDE_KEYWORDS:
        for kw in (row.get("keywords") or [])[:KW_MAX]:
            feats.append(f"kw={str(kw)}")
    vb = row.get("vote_avg_bin"); pb = row.get("pop_bin")
    if INCLUDE_POPVOTE_BUCKETS and (vb is not None) and (not pd.isna(vb)):
        feats.append(f"vote_bin={int(vb)}")
    if INCLUDE_POPVOTE_BUCKETS and (pb is not None) and (not pd.isna(pb)):
        feats.append(f"pop_bin={int(pb)}")
    feats.extend(ov_terms_map.get(int(row["item_id"]), []))
    return list(dict.fromkeys(feats))

def build_user_feats(row):
    feats = ["bias_u"]
    if pd.notnull(row.get("gender")): feats.append(f"gender={str(row['gender'])}")
    if pd.notnull(row.get("occ")):    feats.append(f"occ={str(row['occ'])}")
    ab = make_age_bin(row.get("age"))
    if ab: feats.append(f"age_bin={ab}")
    zb = make_zip_bucket(row.get("zip"))
    if zb: feats.append(zb)
    return list(dict.fromkeys(feats))

# ======================= Splits & eval =======================
def binarize(ratings: pd.DataFrame, pos_threshold=4) -> pd.DataFrame:
    out = ratings.copy()
    out["y"] = (out["rating"] >= pos_threshold).astype(int)
    return out

def per_user_random_split(df, ratios=(0.8,0.1,0.1)):
    a,b,c = ratios
    out = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(out); i1 = int(a*n); i2 = int((a+b)*n)
    out["split"] = ["train"]*i1 + ["val"]*(i2-i1) + ["test"]*(n-i2)
    return out

def per_user_random_split_min_test_pos(df, ratios=(0.8,0.1,0.1),
                                       ensure_test_pos=True, ensure_val_pos=False):
    out = per_user_random_split(df, ratios)
    if not (ensure_test_pos or ensure_val_pos):
        return out
    idx = np.arange(len(out))
    is_pos = (out["y"].values == 1)
    if ensure_test_pos:
        test_mask = (out["split"] == "test").values
        if (is_pos & test_mask).sum() == 0 and is_pos.sum() > 0:
            src_mask = (out["split"].isin(["train","val"]).values) & is_pos
            src_idx = idx[src_mask]
            if len(src_idx) > 0:
                j = src_idx[0]
                out.loc[j, "split"] = "test"
                neg_in_test = idx[test_mask & (~is_pos)]
                if len(neg_in_test) > 0:
                    out.loc[neg_in_test[0], "split"] = "train"
    if ensure_val_pos:
        val_mask = (out["split"] == "val").values
        if (is_pos & val_mask).sum() == 0 and is_pos.sum() > 1:
            src_mask = (out["split"] == "train").values & is_pos
            src_idx = idx[src_mask]
            if len(src_idx) > 0:
                j = src_idx[0]
                out.loc[j, "split"] = "val"
                neg_in_val = idx[val_mask & (~is_pos)]
                if len(neg_in_val) > 0:
                    out.loc[neg_in_val[0], "split"] = "train"
    return out

def get_pos_triples(df):
    for u,i,y in df[["user_id","item_id","y"]].itertuples(index=False):
        if y == 1:
            yield (int(u), int(i), 1.0)

def triples_by_user(triples):
    d = {}
    for u,i,_ in triples: d.setdefault(u, set()).add(i)
    return d

def make_mappings(ds) -> Tuple[dict, dict, dict, dict]:
    u2id, uf2id, i2id, if2id = ds.mapping()
    id2u = {v:k for k,v in u2id.items()}
    id2i = {v:k for k,v in i2id.items()}
    return u2id, i2id, id2u, id2i

def score_all_items_for_user(model, uid_internal, n_items, user_features, item_features):
    return model.predict(uid_internal, np.arange(n_items),
                         user_features=user_features, item_features=item_features, num_threads=NUM_THREADS)

def eval_candidate_mode(model, ds, train_df, test_df, user_features, item_features,
                        cand_k=20, k_list=(5,)) -> Dict[str, float]:
    u2id, i2id, id2u, id2i = make_mappings(ds)
    n_items = len(i2id)
    train_by_u = triples_by_user(list(get_pos_triples(train_df)))
    test_by_u  = triples_by_user(list(get_pos_triples(test_df)))

    users_eval = sorted(test_by_u.keys())
    mets = {f"P@{k}":0.0 for k in k_list} | {f"R@{k}":0.0 for k in k_list} | {f"NDCG@{k}":0.0 for k in k_list}
    cnt = 0

    hit_cnt = 0
    mrr_sum = 0.0
    first_rank_sum = 0
    first_hit_users = 0

    for uext in users_eval:
        uid = u2id.get(uext)
        positives = test_by_u.get(uext, set())
        if uid is None or not positives:
            continue
        excl = train_by_u.get(uext, set())

        scores = score_all_items_for_user(model, uid, n_items, user_features, item_features)
        ranked_internal = np.argsort(-scores)
        ranked_external = [id2i[iid] for iid in ranked_internal if id2i[iid] not in excl]
        cands = ranked_external[:cand_k]

        first_hit_rank = None
        for r, iid in enumerate(cands, start=1):
            if iid in positives:
                first_hit_rank = r
                break
        if first_hit_rank is not None:
            hit_cnt += 1
            mrr_sum += 1.0 / first_hit_rank
            first_rank_sum += first_hit_rank
            first_hit_users += 1

        for k in k_list:
            topk = cands[:k]
            hits = sum(1 for it in topk if it in positives)
            mets[f"P@{k}"]    += hits/float(k)
            mets[f"R@{k}"]    += hits/float(len(positives))
            mets[f"NDCG@{k}"] += ndcg_at_k(cands, positives, k)

        cnt += 1

    if cnt == 0:
        return {m:0.0 for m in mets} | {"users": 0,
                                        f"HitRate@{cand_k}": 0.0,
                                        f"MRR@{cand_k}": 0.0,
                                        f"MeanFirstHitRank@{cand_k}": None}

    for m in mets: mets[m] /= cnt
    hr = hit_cnt/float(cnt)
    mrr = mrr_sum/float(cnt)
    mean_first = (first_rank_sum/float(first_hit_users)) if first_hit_users>0 else None

    return mets | {"users": cnt,
                   f"HitRate@{cand_k}": hr,
                   f"MRR@{cand_k}": mrr,
                   f"MeanFirstHitRank@{cand_k}": mean_first}

# -------- JSONL dump --------
def _triples_by_user_df(df: pd.DataFrame) -> Dict[int, set]:
    d: Dict[int,set] = {}
    for u,i in df[["user_id","item_id"]].itertuples(index=False):
        d.setdefault(int(u), set()).add(int(i))
    return d

def dump_cands_from_model(ds, model, users_df, items_df,
                          train_df, test_df,
                          user_features, item_features,
                          out_path="/content/cand_dump.jsonl",
                          cand_k=20, max_hist=5, num_threads=NUM_THREADS):
    import json
    u2id, uf2id, i2id, if2id = ds.mapping()
    id2i = {v:k for k,v in i2id.items()}
    n_items = len(i2id)

    train_pos = _triples_by_user_df(train_df[train_df["y"]==1])
    test_pos  = _triples_by_user_df(test_df[test_df["y"]==1])

    with open(out_path, "w", encoding="utf-8") as f:
        for uext in sorted(test_pos.keys()):
            uid = u2id.get(uext)
            if uid is None:
                continue
            positives = sorted(test_pos.get(uext, set()))
            if not positives:
                continue
            excl = train_pos.get(uext, set())

            scores = model.predict(uid, np.arange(n_items),
                                   user_features=user_features, item_features=item_features,
                                   num_threads=num_threads)
            ranked_internal = np.argsort(-scores)
            ranked_external = [id2i[iid] for iid in ranked_internal if id2i[iid] not in excl]
            cands = list(map(int, ranked_external[:cand_k]))

            hist = (train_df[(train_df["user_id"]==uext) & (train_df["y"]==1)]
                    .sort_values("timestamp", ascending=False)["item_id"]
                    .tolist())
            liked_hist = list(map(int, hist[:max_hist]))

            f.write(json.dumps({
                "user_id": int(uext),
                "candidates": cands,
                "liked": liked_hist,
                "positives": list(map(int, positives))
            }) + "\n")
    print(f"[OK] wrote dump: {out_path}")

# ======================= Dataset & features =======================
def build_features_and_dataset(users_df, items_df, train_df, val_df, test_df) -> Tuple[object, Any, Any, Any, Any, Any]:
    if OVERVIEW_MODE == "tfidf":
        ov_terms_map = build_overview_tfidf_features(items_df)
    else:
        ov_terms_map = {}

    items_feat = items_df[["item_id"]].copy()
    items_feat["features"] = items_df.apply(lambda row: build_item_feats(row, ov_terms_map), axis=1)

    users_feat = users_df[["user_id"]].copy()
    users_feat["features"] = users_df.apply(build_user_feats, axis=1)

    Dataset = _get_Dataset()
    ds = Dataset()
    ds.fit(
        users=users_feat["user_id"].tolist(),
        items=items_feat["item_id"].tolist(),
        user_features=set(f for fs in users_feat["features"] for f in fs),
        item_features=set(f for fs in items_feat["features"] for f in fs),
    )
    inter_tr, _ = ds.build_interactions(get_pos_triples(train_df))
    inter_vl, _ = ds.build_interactions(get_pos_triples(val_df))
    inter_te, _ = ds.build_interactions(get_pos_triples(test_df))

    u_feats = ds.build_user_features(((row["user_id"], row["features"]) for _,row in users_feat.iterrows()))
    i_feats = ds.build_item_features(((row["item_id"], row["features"]) for _,row in items_feat.iterrows()))
    return ds, inter_tr, inter_vl, inter_te, u_feats, i_feats

# ======================= Main =======================
def run_fixed():
    ratings, items, users = load_data()
    ratings = binarize(ratings, pos_threshold=POS_THRESHOLD).sort_values(["user_id","timestamp"])

    uc = ratings["user_id"].value_counts()
    eligible = uc[uc >= 3].index.tolist()

    rng = np.random.default_rng(SEED)
    sampled_users = list(rng.choice(eligible, size=min(ACTIVE_USERS, len(eligible)), replace=False))

    ratings = ratings[ratings["user_id"].isin(sampled_users)].copy()
    users_sub = users[users["user_id"].isin(sampled_users)].copy()

    cols = ["user_id","item_id","rating","timestamp","y"]
    ratings = (ratings
               .groupby("user_id", group_keys=False)[cols]
               .apply(lambda df: per_user_random_split_min_test_pos(
                   df, ratios=SPLIT_RATIOS,
                   ensure_test_pos=ENSURE_POS_IN_TEST,
                   ensure_val_pos=ENSURE_POS_IN_VAL
               )))

    train_df = ratings[ratings["split"]=="train"].copy()
    val_df   = ratings[ratings["split"]=="val"].copy()
    test_df  = ratings[ratings["split"]=="test"].copy()

    ds, inter_tr, inter_vl, inter_te, u_feats, i_feats = build_features_and_dataset(users_sub, items, train_df, val_df, test_df)

    LightFM = _get_LightFM()
    model = LightFM(loss=FIXED_LOSS, no_components=FIXED_COMPONENTS, learning_rate=FIXED_LR,
                    user_alpha=FIXED_USER_ALPHA, item_alpha=FIXED_ITEM_ALPHA,
                    random_state=SEED, max_sampled=FIXED_MAX_SAMPLED)
    model.fit(inter_tr, user_features=u_feats, item_features=i_feats,
              epochs=FINAL_EPOCHS, num_threads=NUM_THREADS)

    test_mets = eval_candidate_mode(model, ds, train_df, test_df, u_feats, i_feats,
                                    cand_k=CAND_K, k_list=K_TEST_LIST)

    print("\n================ PAPER-ALIGNED FIXED (cand=20, top-5) ================")
    print(f"Preset: {FEATURE_PRESET} | Overview={OVERVIEW_MODE} | Dir={INCLUDE_DIRECTOR} | Cast={INCLUDE_CAST} | Buckets={INCLUDE_POPVOTE_BUCKETS}")
    print("Fixed params:", dict(loss=FIXED_LOSS, no_components=FIXED_COMPONENTS, lr=FIXED_LR,
                               user_alpha=FIXED_USER_ALPHA, item_alpha=FIXED_ITEM_ALPHA,
                               max_sampled=FIXED_MAX_SAMPLED, epochs=FINAL_EPOCHS,
                               threads=NUM_THREADS, cand_k=CAND_K, k_select=5))
    print(f"P@5: {test_mets.get('P@5',0):.6f}   R@5: {test_mets.get('R@5',0):.6f}   NDCG@5: {test_mets.get('NDCG@5',0):.6f}   users_eval: {int(test_mets.get('users',0))}")
    print(f"HitRate@{CAND_K}: {test_mets.get(f'HitRate@{CAND_K}',0):.6f}   MRR@{CAND_K}: {test_mets.get(f'MRR@{CAND_K}',0):.6f}   MeanFirstHitRank@{CAND_K}: {test_mets.get(f'MeanFirstHitRank@{CAND_K}',None)}")
    print("======================================================================\n")

    if MAKE_DUMP:
        dump_cands_from_model(ds, model, users_sub, items, train_df, test_df,
                              user_features=u_feats, item_features=i_feats,
                              out_path=DUMP_PATH, cand_k=CAND_K, max_hist=DUMP_MAX_HIST,
                              num_threads=NUM_THREADS)
    return model, ds, (u_feats, i_feats), (users_sub, items, train_df, test_df)

if __name__ == "__main__":
    run_fixed()
