"""CP4: failure analysis, tables and figures from the saved FinalTest outputs.

Reads results/final/ (written by scripts/run_finaltest.py) and the item metadata; trains and tunes
nothing. Writes results/final/tables/*.csv|tex, results/final/figures/*.png|pdf and
results/final/failure_examples.md.

Usage:  python scripts/analyze_final.py --data_dir D:/sisrek_data
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "results" / "final"
TAB, FIG = FINAL / "tables", FINAL / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
MODELS = ["popularity", "als", "tfidf", "embedding"]
LABEL = {"popularity": "Popularity", "als": "ALS", "tfidf": "TF-IDF", "embedding": "Embedding"}
COLOR = {"popularity": "#7f7f7f", "als": "#0072B2", "tfidf": "#E69F00", "embedding": "#009E73"}
GROUPS = ["low (1-4)", "medium (5-9)", "high (>=10)"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def subcat(cat_json):
    try:
        c = json.loads(cat_json)
    except Exception:
        return "unknown"
    return c[1] if len(c) > 1 else (c[0] if c else "unknown")


def trunc(s, n=58):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    a = ap.parse_args()
    D = Path(a.data_dir)
    train = pd.read_csv(D / "MAIN DATA" / "interactions_train.csv")
    items = pd.read_csv(D / "MAIN DATA" / "items.csv", usecols=["item_id", "title", "categories"])
    test_warm = pd.read_csv(D / "Data FinalTest" / "Data FinalTest" / "interactions_test_warm.csv")
    title = dict(zip(items.item_id, items.title))
    sub = dict(zip(items.item_id, items.categories.map(subcat)))
    pos = train[train.rating >= 4]
    pop_cnt = pos.groupby("item_id").size()
    hist_pos = pos.sort_values("timestamp").groupby("user_id")["item_id"].agg(list).to_dict()
    hist_sub = {u: {sub.get(i) for i in v} for u, v in hist_pos.items()}
    rel = test_warm[test_warm.rating >= 4].groupby("user_id")["item_id"].agg(set).to_dict()

    pred, per_user = {}, {}
    for m in MODELS:
        p = pd.read_csv(FINAL / f"predictions_{m}.csv")
        pred[m] = p.sort_values(["user_id", "rank"]).groupby("user_id")["item_id"].agg(list).to_dict()
        per_user[m] = pd.read_csv(FINAL / f"per_user_{m}.csv").set_index("user_id")
    users = list(per_user["als"].index)
    grp = per_user["als"]["activity_group"]

    # ---------------- failure analysis (users with no hit at K = 10) ----------------
    CATS = ["Near-miss (relevant item at rank 11-50)",
            "Sub-category shift (no relevant item in a sub-category from the user's history)",
            "Long-tail target (all relevant items have <= 2 positive training interactions)",
            "Sparse history (<= 4 training interactions, none of the above)",
            "Other (same sub-category, not long-tail: ranked below top-50)"]

    def categorise(m, u):
        lst, r = pred[m][u], rel[u]
        if any(i in r for i in lst[10:50]):
            return CATS[0]
        if all(sub.get(i) not in hist_sub.get(u, set()) for i in r):
            return CATS[1]
        if all(pop_cnt.get(i, 0) <= 2 for i in r):
            return CATS[2]
        if grp[u].startswith("low"):
            return CATS[3]
        return CATS[4]

    fail = {m: {u: categorise(m, u) for u in users if per_user[m].loc[u, "HitRate@10"] == 0} for m in MODELS}
    rows = []
    for m in MODELS:
        n_fail = len(fail[m])
        vc = pd.Series(fail[m]).value_counts()
        for c in CATS:
            rows.append({"model": LABEL[m], "category": c, "n_users": int(vc.get(c, 0)),
                         "share_of_failures": vc.get(c, 0) / n_fail, "share_of_all_users": vc.get(c, 0) / len(users)})
        rows.append({"model": LABEL[m], "category": "TOTAL no-hit users", "n_users": n_fail,
                     "share_of_failures": 1.0, "share_of_all_users": n_fail / len(users)})
    fa = pd.DataFrame(rows)
    fa.to_csv(TAB / "table4_failure_analysis.csv", index=False)

    # diagnostics that feed the root-cause text
    diag = {}
    for m in MODELS:
        h = per_user[m]["HitRate@10"]
        diag[LABEL[m]] = {
            "hit_users": int(h.sum()), "no_hit_users": int((h == 0).sum()),
            "same_subcat_as_history_share_of_top10": float(np.mean([sub.get(i) in hist_sub.get(u, set())
                                                                    for u in users for i in pred[m][u][:10]])),
            "hit_rate_by_relevant_popularity": {},
        }
    bins = [(0, 2, "<=2 train positives"), (3, 20, "3-20"), (21, 10**9, ">20")]
    for m in MODELS:
        for lo, hi, name in bins:
            tot, hit = 0, 0
            for u in users:
                for i in rel[u]:
                    c = pop_cnt.get(i, 0)
                    if lo <= c <= hi:
                        tot += 1
                        hit += i in pred[m][u][:10]
            diag[LABEL[m]]["hit_rate_by_relevant_popularity"][name] = {"relevant_items": tot, "recall@10": hit / tot if tot else None}
    # relevant-item popularity profile
    allrel = [pop_cnt.get(i, 0) for u in users for i in rel[u]]
    diag["relevant_item_train_popularity"] = {"share_le2": float(np.mean(np.array(allrel) <= 2)),
                                             "share_gt20": float(np.mean(np.array(allrel) > 20)),
                                             "median": float(np.median(allrel))}
    (FINAL / "failure_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    # ---------------- tables ----------------
    m_all = pd.read_csv(FINAL / "metrics_all_k.csv")
    t1 = m_all[["model", "Precision@5", "Recall@5", "NDCG@5", "Precision@10", "Recall@10", "NDCG@10",
                "Precision@20", "Recall@20", "NDCG@20"]]
    t1.to_csv(TAB / "table1_main_results.csv", index=False)
    m_all[["model", "MAP@10", "HitRate@10", "MRR@10", "Coverage@10", "MAP@20", "HitRate@20", "Coverage@20"]].to_csv(
        TAB / "table1b_secondary_metrics.csv", index=False)
    stats = json.loads((FINAL / "dataset_stats.json").read_text())
    tr = stats["train"]
    ds = pd.DataFrame([
        ["Train", tr["rows"], tr["users"], tr["items"], f"{tr['sparsity']:.4%}"],
        ["Validation (all)", stats["validation"]["rows"], stats["validation"]["users"], stats["validation"]["items"], ""],
        ["FinalTest (all)", stats["test_all"]["rows"], stats["test_all"]["users"], stats["test_all"]["items"], ""],
        ["FinalTest warm", stats["test_warm"]["rows"], stats["test_warm"]["users"], stats["test_warm"]["items"], ""],
        ["FinalTest cold-item (not evaluated)", stats["test_cold_item"]["rows"], stats["test_cold_item"]["users"],
         stats["test_cold_item"]["items"], ""],
        ["Evaluated users (warm, >= 1 relevant)", stats["test_warm"]["positive_rows"], stats["evaluable_users"],
         stats["candidates_warm"], ""]],
        columns=["split", "interactions", "users", "items", "sparsity"])
    ds.to_csv(TAB / "table3_dataset_stats.csv", index=False)
    g = pd.read_csv(FINAL / "metrics_by_group.csv")
    g.to_csv(TAB / "table5_by_activity_group.csv", index=False)
    val = pd.DataFrame({"model": ["Popularity", "ALS", "TF-IDF", "Embedding"],
                        "val_NDCG@10": [0.0092, 0.0124, 0.0075, 0.0052], "val_Recall@10": [0.0135, 0.0200, 0.0127, 0.0087]})
    val = val.merge(m_all[["model", "NDCG@10", "Recall@10"]].rename(
        columns={"NDCG@10": "test_NDCG@10", "Recall@10": "test_Recall@10"}), on="model")
    val.to_csv(TAB / "table6_validation_vs_finaltest.csv", index=False)

    # tex: Table 1 and Table 4
    def tex_row(cells):
        return " & ".join(cells) + r" \\"
    L = [r"\begin{tabular}{lrrrrrrrrr}", r"\hline",
         "Model & P@5 & R@5 & N@5 & P@10 & R@10 & N@10 & P@20 & R@20 & N@20 \\\\", r"\hline"]
    for _, r in t1.iterrows():
        L.append(tex_row([r["model"]] + [f"{r[c]:.4f}".replace(".", ",") for c in t1.columns[1:]]))
    L += [r"\hline", r"\end{tabular}"]
    (TAB / "table1_main_results.tex").write_text("\n".join(L), encoding="utf-8")

    # ---------------- Figure 1: architecture ----------------
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)

    def box(x, y, w, h, text, fc="#eef3f8", ec="#34495e"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#34495e", lw=1.2))

    box(1, 14, 15, 9, "Item metadata\n(content_text_basic:\ntitle, category, store,\nfeatures, description)")
    box(22, 22, 17, 8, "Lexical\nTF-IDF (20,000 terms,\nunigram, sublinear)", fc="#fdf2dc")
    box(22, 6, 17, 8, "Semantic\nMiniLM-L6-v2 (384-d,\nmax 256 tokens)", fc="#dcf3ea")
    box(45, 14, 17, 9, "User profile =\nmean of positive items\n(rating >= 4, train only)")
    box(68, 14, 14, 9, "Cosine similarity\nto 22,753 warm\ncandidates")
    box(87, 14, 12, 9, "Top-K list\n(seen items\nremoved)")
    arrow(16, 20, 22, 25); arrow(16, 17, 22, 11)
    arrow(39, 26, 45, 20); arrow(39, 10, 45, 17)
    arrow(62, 18.5, 68, 18.5); arrow(82, 18.5, 87, 18.5)
    box(1, 1, 15, 6, "Train interactions\n(427,957 rows)", fc="#f4f4f4")
    ax.plot([16, 53.5], [4, 4], color="#34495e", lw=1.2); arrow(53.5, 4, 53.5, 13.6)
    box(68, 1, 31, 6, "Baselines (same candidates, same filter):\nPopularity  |  ALS (64 factors, reg 0.01, alpha 10)", fc="#f4f4f4")
    arrow(83, 7, 90, 14)
    ax.text(50, 34, "Only the item representation differs between the lexical and semantic pipelines", ha="center",
            fontsize=10, weight="bold")
    save(fig, "fig1_architecture")

    # ---------------- Figure 2: performance comparison ----------------
    rng = np.random.default_rng(42)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, metric in zip(axs, ["Recall", "NDCG", "Precision"]):
        w = 0.2
        for j, m in enumerate(MODELS):
            vals, errs = [], []
            for k in (5, 10, 20):
                x = per_user[m][f"{metric}@{k}"].values
                vals.append(x.mean())
                errs.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
            ax.bar(np.arange(3) + (j - 1.5) * w, vals, w, yerr=errs, color=COLOR[m], label=LABEL[m],
                   capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(range(3)); ax.set_xticklabels(["K=5", "K=10", "K=20"])
        ax.set_title(f"{metric}@K")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("FinalTest (7,950 users): mean and 95% normal-approximation interval", y=1.02, fontsize=10)
    save(fig, "fig2_performance_comparison")

    # ---------------- Figure 5: by activity group ----------------
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, m in enumerate(MODELS):
        v = [g[(g.model == LABEL[m]) & (g.activity_group == gr)]["NDCG@10"].iloc[0] for gr in GROUPS]
        ax.bar(np.arange(3) + (j - 1.5) * 0.2, v, 0.2, color=COLOR[m], label=LABEL[m])
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{gr}\n(n={int((grp == gr).sum())})" for gr in GROUPS])
    ax.set_ylabel("NDCG@10"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("FinalTest NDCG@10 by user activity (training interactions)")
    save(fig, "fig5_activity_groups")

    # ---------------- Figure 4: failure categories ----------------
    short = ["Near-miss\n(rank 11-50)", "Sub-category\nshift", "Long-tail\ntarget", "Sparse\nhistory", "Other"]
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, m in enumerate(["als", "tfidf", "embedding"]):
        s = fa[(fa.model == LABEL[m]) & (fa.category != "TOTAL no-hit users")]["share_of_failures"].values * 100
        ax.bar(np.arange(5) + (j - 1) * 0.27, s, 0.27, color=COLOR[m], label=f"{LABEL[m]} ({len(fail[m]):,} no-hit users)")
    ax.set_xticks(range(5)); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("% of users with no hit @10"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Failure categories (mutually exclusive, assigned in the order shown)")
    save(fig, "fig4_failure_categories")

    # ---------------- Figure 3 + failure examples ----------------
    def show(m, u):
        lst, r = pred[m][u][:5], rel[u]
        return ([trunc(title.get(i)) for i in hist_pos.get(u, [])[-3:]],
                [(trunc(title.get(i)), i in r) for i in lst],
                [trunc(title.get(i)) for i in list(r)[:2]])

    emb = per_user["embedding"]
    ok = [u for u in users if emb.loc[u, "HitRate@5"] == 1 and len(hist_pos.get(u, [])) >= 3]
    rng2 = np.random.default_rng(42)
    ex_ok = list(rng2.choice(ok, size=min(2, len(ok)), replace=False))
    by_cat = {c: [u for u, cc in fail["embedding"].items() if cc == c and len(hist_pos.get(u, [])) >= 3] for c in CATS}
    ex_fail = [list(rng2.choice(by_cat[c], size=1))[0] for c in (CATS[1], CATS[2], CATS[4]) if by_cat[c]]
    ex_near = [list(rng2.choice(by_cat[CATS[0]], size=1))[0]] if by_cat[CATS[0]] else []

    def panel(examples, name, heading):
        fig, axs = plt.subplots(len(examples), 1, figsize=(11, 1.9 * len(examples)))
        axs = np.atleast_1d(axs)
        md = [f"# {heading}\n"]
        for ax, (u, tag) in zip(axs, examples):
            h, rec, rl = show("embedding", u)
            ax.axis("off")
            lines = [f"{tag} | user {u[:8]}… | {len(hist_pos.get(u, []))} positive training items | activity group {grp[u]}",
                     "Recent liked items: " + " ; ".join(h), "Top-5 (Embedding):"]
            lines += [f"   {i + 1}. [{'HIT' if ok_ else ' - '}] {t}" for i, (t, ok_) in enumerate(rec)]
            lines += ["Held-out relevant item(s): " + " ; ".join(rl)]
            ax.text(0, 1, "\n".join(lines), va="top", fontsize=8, family="monospace")
            md += [f"## {tag} — user `{u}` ({grp[u]})", "- Recent liked: " + " ; ".join(h)]
            md += [f"- Top-5 #{i + 1}: {'HIT ' if ok_ else ''}{t}" for i, (t, ok_) in enumerate(rec)]
            md += ["- Relevant held-out: " + " ; ".join(show('embedding', u)[2]), ""]
        fig.tight_layout()
        save(fig, name)
        return "\n".join(md)

    md3 = panel([(u, "SUCCESS") for u in ex_ok] + [(u, "FAILURE") for u in ex_fail[:1]], "fig3_recommendation_examples",
                "Recommendation examples (Embedding, FinalTest)")
    fails = [(u, t) for u, t in zip(ex_near + ex_fail, ["NEAR-MISS", "SUB-CATEGORY SHIFT", "LONG-TAIL TARGET", "OTHER"])]
    md4 = panel(fails, "fig4b_failure_cases", "Failure cases (Embedding, FinalTest)")
    (FINAL / "failure_examples.md").write_text(md3 + "\n\n" + md4, encoding="utf-8")

    print(fa.round(3).to_string())
    print(json.dumps(diag, indent=1)[:3500])


if __name__ == "__main__":
    main()
