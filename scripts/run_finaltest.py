"""CP4: one-shot evaluation of the four frozen models on FinalTest (warm).

Nothing is tuned here. Models, hyperparameters and seed come from the W12 freeze
(configs/final.yaml, tag v1-freeze). Protocol is identical to validation: fit on
interactions_train.csv only, rank all 22,753 warm candidates, exclude each user's
training items, relevant = rating >= 4 in interactions_test_warm.csv.

Writes to results/final/ :
  dataset_stats.json, leakage_checks.json
  predictions_<model>.csv      user_id,item_id,score,rank   (Top-50 per user)
  per_user_<model>.csv         per-user metrics at K = 5, 10, 20 (+ activity group)
  metrics_all_k.csv / metrics_by_group.csv / extra_metrics.json
  bootstrap_final.json         paired bootstrap (1,000 resamples, seed 42, 95% CI)
  run_log.json                 seed, git commit, timings, config hashes

Usage:  python scripts/run_finaltest.py --data_dir D:/sisrek_data
        (expects  <data_dir>/MAIN DATA  and  <data_dir>/Data FinalTest/Data FinalTest)
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bootstrap import paired_bootstrap                                   # noqa: E402
from src.eval_protocol import (build_activity_groups, build_relevant_items,   # noqa: E402
                               build_seen_items, get_evaluable_users,
                               validate_recommendations)
from src.metrics import catalog_coverage, hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from src.run import create_model                                              # noqa: E402

SEED = 42
KS = (5, 10, 20)
K_MAX = 50                       # lists are stored at 50; K = 5/10/20 are prefixes
FROZEN = {                       # model name -> (experiment id, frozen config)
    "popularity": ("E1", "configs/e1_popularity.yaml"),
    "als": ("E2-07", "configs/e2_grid/e2_07_f64_r0.01_a10.yaml"),
    "tfidf": ("E3-B", "configs/e3b_tfidf_20000.yaml"),
    "embedding": ("E4-B", "configs/e4b_embedding_256.yaml"),
}
LABEL = {"popularity": "Popularity", "als": "ALS", "tfidf": "TF-IDF", "embedding": "Embedding"}
PAIRS = [("als", "popularity"), ("als", "tfidf"), ("als", "embedding"),
         ("tfidf", "popularity"), ("embedding", "popularity"), ("embedding", "tfidf")]


def precision_at_k(recs, rel, k):
    return len(set(recs[:k]) & rel) / k


def ap_at_k(recs, rel, k):
    hits, total = 0, 0.0
    for i, it in enumerate(recs[:k]):
        if it in rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(rel), k)


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
    except Exception:
        return None


def item_scores(model_name, model, user, items):
    """Score of `items` for `user`, reproducing each frozen model's own scoring rule."""
    if model_name == "popularity":
        return [float(model.scores[i]) for i in items]
    if model_name == "als":
        x = model.X[model.user_index[user]] if user in model.user_index else np.zeros(model.factors)
        return [float(x @ model.Y[model.item_index[i]]) for i in items]
    p = model.P[model.user_index[user]]
    cols = [model.item_index[i] for i in items]
    sub = model.V[cols]
    s = sub @ p.T
    return [float(v) for v in (s.toarray().ravel() if hasattr(s, "toarray") else np.asarray(s).ravel())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="results/final")
    a = ap.parse_args()
    data_dir = Path(a.data_dir)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    main_dir = data_dir / "MAIN DATA"
    ft = data_dir / "Data FinalTest" / "Data FinalTest"
    train = pd.read_csv(main_dir / "interactions_train.csv")
    val = pd.read_csv(main_dir / "interactions_validation.csv")
    items = pd.read_csv(main_dir / "items.csv")
    cand_train_side = pd.read_csv(main_dir / "candidate_items_warm.csv")["item_id"].tolist()
    cand_ft = pd.read_csv(ft / "candidate_items_warm.csv")["item_id"].tolist()
    test_all = pd.read_csv(ft / "interactions_test.csv")
    test_warm = pd.read_csv(ft / "interactions_test_warm.csv")
    test_cold = pd.read_csv(ft / "interactions_test_cold_item.csv")
    eval_users_file = pd.read_csv(ft / "evaluable_users_test_warm.csv")["user_id"].tolist()
    candidates = cand_train_side

    # ---- 1. leakage checks and dataset statistics -------------------------------------
    pairs = lambda d: set(zip(d.user_id, d.item_id))                              # noqa: E731
    checks = {
        "candidate_set_identical_to_validation_protocol": set(cand_ft) == set(cand_train_side),
        "test_first_timestamp_after_last_validation_timestamp": bool(test_all.timestamp.min() > val.timestamp.max()),
        "user_item_pairs_overlap_test_vs_train": len(pairs(test_all) & pairs(train)),
        "user_item_pairs_overlap_test_vs_validation": len(pairs(test_all) & pairs(val)),
        "evaluable_users_missing_from_train": int(len(set(eval_users_file) - set(train.user_id))),
        "test_warm_items_outside_candidates": int((~test_warm.item_id.isin(set(candidates))).sum()),
    }
    assert checks["user_item_pairs_overlap_test_vs_train"] == 0
    assert checks["candidate_set_identical_to_validation_protocol"]
    (out / "leakage_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    seen = build_seen_items(train)
    users = get_evaluable_users(train, test_warm, eval_users_file)
    assert len(users) == 7950, len(users)
    relevant = build_relevant_items(test_warm, users)
    groups = build_activity_groups(train, users)
    n_pos_test = int(sum(len(v) for v in relevant.values()))

    stat = lambda d: {"rows": len(d), "users": int(d.user_id.nunique()), "items": int(d.item_id.nunique())}  # noqa: E731
    n_u, n_i = train.user_id.nunique(), train.item_id.nunique()
    stats = {
        "train": {**stat(train), "sparsity": 1 - len(train) / (n_u * n_i)},
        "validation": stat(val),
        "test_all": stat(test_all),
        "test_warm": {**stat(test_warm), "positive_rows": int((test_warm.rating >= 4).sum())},
        "test_cold_item": stat(test_cold),
        "candidates_warm": len(candidates),
        "evaluable_users": len(users),
        "relevant_items_total": n_pos_test,
        "relevant_per_user_mean": n_pos_test / len(users),
        "relevant_per_user_median": float(np.median([len(v) for v in relevant.values()])),
        "activity_group_counts": groups.value_counts().sort_index().to_dict(),
        "evaluable_users_with_validation_history": int(pd.Series(users).isin(set(val.user_id)).sum()),
        "relevant_items_share_in_train_positives": None,
    }
    train_pos_count = train[train.rating >= 4].groupby("item_id").size()
    rel_flat = [i for v in relevant.values() for i in v]
    stats["relevant_items_share_in_train_positives"] = float(np.mean([i in train_pos_count.index for i in rel_flat]))
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print("Evaluable users:", len(users), "| relevant items:", n_pos_test)

    # ---- 2. fit frozen models, recommend, score -----------------------------------------
    data = {"train": train, "candidates": candidates, "items": items}
    pop_prob = (train_pos_count.reindex(candidates, fill_value=0) + 1)
    pop_prob = pop_prob / pop_prob.sum()
    top100_pop = set(train_pos_count.reindex(candidates, fill_value=0).sort_values(ascending=False).index[:100])

    recs, timing, cfg_hash, models = {}, {}, {}, {}
    for name, (eid, cfg_path) in FROZEN.items():
        cfg = yaml.safe_load(open(ROOT / cfg_path, encoding="utf-8"))
        assert cfg["evaluation"]["seed"] == SEED
        cfg_hash[eid] = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        t0 = time.perf_counter()
        model = create_model(name, cfg, data)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        if name == "popularity":
            r = {u: model.recommend(u, seen.get(u, set()), K_MAX) for u in users}
        else:
            r = model.recommend_many(users, seen, k=K_MAX)
        t_rec = time.perf_counter() - t0
        validate_recommendations(r, candidates, seen, K_MAX)
        recs[name], models[name] = r, model
        timing[name] = {"fit_seconds": round(t_fit, 2), "recommend_seconds_total": round(t_rec, 3),
                        "latency_ms_per_user": round(1000 * t_rec / len(users), 4)}
        print(f"{name}: fit {t_fit:.1f}s, rec {t_rec:.2f}s")

        rows = []
        for u in users:
            lst = r[u]
            for rank, (it, sc) in enumerate(zip(lst, item_scores(name, model, u, lst)), 1):
                rows.append((u, it, sc, rank))
        pd.DataFrame(rows, columns=["user_id", "item_id", "score", "rank"]).to_csv(
            out / f"predictions_{name}.csv", index=False)

    # ---- 3. metrics ------------------------------------------------------------------------
    per_user = {}
    for name in FROZEN:
        rows = []
        for u in users:
            rel, lst = relevant[u], recs[name][u]
            row = {"user_id": u, "activity_group": groups[u], "n_relevant": len(rel)}
            for k in KS:
                row.update({
                    f"Precision@{k}": precision_at_k(lst, rel, k),
                    f"Recall@{k}": recall_at_k(lst, rel, k),
                    f"NDCG@{k}": ndcg_at_k(lst, rel, k),
                    f"MAP@{k}": ap_at_k(lst, rel, k),
                    f"HitRate@{k}": hit_rate_at_k(lst, rel, k),
                    f"MRR@{k}": mrr_at_k(lst, rel, k),
                })
            rows.append(row)
        df = pd.DataFrame(rows).set_index("user_id")
        df.to_csv(out / f"per_user_{name}.csv")
        per_user[name] = df

    metric_cols = [c for c in per_user["als"].columns if "@" in c]
    rows = []
    for name in FROZEN:
        row = {"model": LABEL[name], "experiment": FROZEN[name][0], "n_users": len(users)}
        row.update(per_user[name][metric_cols].mean().to_dict())
        for k in KS:
            row[f"Coverage@{k}"] = catalog_coverage(recs[name], candidates, k)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "metrics_all_k.csv", index=False)

    grp_rows = []
    for name in FROZEN:
        g = per_user[name].groupby("activity_group")[metric_cols].mean()
        g["n_users"] = per_user[name].groupby("activity_group").size()
        g.insert(0, "model", LABEL[name])
        grp_rows.append(g.reset_index())
    pd.concat(grp_rows).to_csv(out / "metrics_by_group.csv", index=False)

    # ---- 4. extra metrics: novelty, diversity, popularity bias, overlap, latency -------------
    Vemb = models["embedding"].V                      # MiniLM item vectors (L2-normalised)
    idx = models["embedding"].item_index
    rng = np.random.default_rng(SEED)
    sample = list(rng.choice(users, size=2000, replace=False))
    extra = {"timing": timing}
    for name in FROZEN:
        nov, ild, share100, mean_pop = [], [], [], []
        for u in users:
            lst = recs[name][u][:10]
            nov.append(float(np.mean([-np.log2(pop_prob[i]) for i in lst])))
            share100.append(float(np.mean([i in top100_pop for i in lst])))
            mean_pop.append(float(np.mean([train_pos_count.get(i, 0) for i in lst])))
        for u in sample:
            M = Vemb[[idx[i] for i in recs[name][u][:10]]]
            sim = M @ M.T
            ild.append(float(1 - (sim.sum() - np.trace(sim)) / (10 * 9)))
        extra[name] = {"Novelty@10_bits": float(np.mean(nov)),
                       "ILD@10_embedding_space_(2000 users)": float(np.mean(ild)),
                       "share_top100_popular@10": float(np.mean(share100)),
                       "mean_train_popularity_of_recs@10": float(np.mean(mean_pop))}
    jac = {}
    for a_, b_ in [("tfidf", "embedding"), ("als", "tfidf"), ("als", "embedding"), ("popularity", "tfidf")]:
        v = [len(set(recs[a_][u][:10]) & set(recs[b_][u][:10])) / len(set(recs[a_][u][:10]) | set(recs[b_][u][:10]))
             for u in users]
        jac[f"{a_}_vs_{b_}"] = float(np.mean(v))
    extra["Jaccard@10"] = jac
    (out / "extra_metrics.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")

    # ---- 5. paired bootstrap ---------------------------------------------------------------------
    boot = {"n_resamples": 1000, "seed": SEED, "confidence_level": 0.95, "comparisons": {}}
    for x, y in PAIRS:
        A, B = per_user[x], per_user[y].loc[per_user[x].index]
        block = {}
        for g in ["all"] + sorted(A.activity_group.unique()):
            mask = A.activity_group == g if g != "all" else pd.Series(True, index=A.index)
            for m in ["NDCG@10", "Recall@10"]:
                r = paired_bootstrap(A.loc[mask, m].values, B.loc[mask, m].values, 1000, 0.95, SEED)
                block[f"{g}|{m}"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()
                                     if k in ("mean_difference", "ci_lower", "ci_upper", "n_users", "significant")}
        boot["comparisons"][f"{LABEL[x]} minus {LABEL[y]}"] = block
    (out / "bootstrap_final.json").write_text(json.dumps(boot, indent=2), encoding="utf-8")

    log = {"seed": SEED, "k_values": list(KS), "list_length_stored": K_MAX,
           "git_commit": git("rev-parse", "HEAD"), "git_tag_freeze": git("rev-parse", "v1-freeze^{}"),
           "git_dirty_src_configs": bool(git("status", "--porcelain", "--untracked-files=no", "--", "src", "configs")),
           "config_hash": cfg_hash, "timing": timing, "leakage_checks": checks,
           "run_utc": pd.Timestamp.now("UTC").isoformat(), "n_users": len(users)}
    (out / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    m10 = pd.read_csv(out / "metrics_all_k.csv").set_index("model")
    print(m10[["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "HitRate@10", "MRR@10", "Coverage@10"]].round(4))


if __name__ == "__main__":
    main()
