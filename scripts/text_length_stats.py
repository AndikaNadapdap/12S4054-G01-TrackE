"""Evidence for the TF-IDF and embedding search spaces (item text only, no interactions).

Reports, for the 22,753 warm candidate items and the field `content_text_basic`:
  1. Length in words and in MiniLM tokens, plus the share of
     items that are cut at 128 / 256 / 384 / 512 tokens (why E4 tries 128/256/512).
  2. TF-IDF vocabulary size after min_df=2, max_df=0.5 and English stop words, for
     unigrams and for uni+bigrams, and the share of all term occurrences kept by the
     5,000 and 20,000 most frequent terms (why E3 tries 5,000 vs 20,000 and (1,1) vs (1,2)).
  3. How many vocabulary terms look like model numbers / codes (contain a digit).

Only items.csv and candidate_items_warm.csv are read, so there is no leakage.
Tokenizers are downloaded from Hugging Face on first use (no model weights).

Usage:  python scripts/text_length_stats.py [--data_dir .] [--out results/text_length_stats.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

TEXT_FIELD = "content_text_basic"
TOKENIZERS = {"all-MiniLM-L6-v2 (E4)": "sentence-transformers/all-MiniLM-L6-v2"}
CUTS = [128, 256, 384, 512]

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=".")
p.add_argument("--out", default="results/text_length_stats.json")
p.add_argument("--skip_tokenizers", action="store_true")
a = p.parse_args()

root = Path(a.data_dir)
cands = pd.read_csv(root / "MAIN DATA" / "candidate_items_warm.csv")["item_id"].tolist()
items = pd.read_csv(root / "MAIN DATA" / "items.csv").set_index("item_id")
text = items[TEXT_FIELD].reindex(cands).fillna("").astype(str).tolist()
out = {"n_items": len(text)}

words = np.array([len(t.split()) for t in text])
out["words"] = {"mean": round(float(words.mean()), 1), "median": float(np.median(words)),
                "p90": float(np.percentile(words, 90)),
                **{f"share_over_{c}_words": round(float((words > c).mean()), 4) for c in CUTS}}

if not a.skip_tokenizers:
    from transformers import AutoTokenizer
    out["tokens"] = {}
    for label, name in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(name)
        n = np.array([len(ids) for ids in tok(text, add_special_tokens=True, truncation=False)["input_ids"]])
        out["tokens"][label] = {"median": float(np.median(n)), "p90": float(np.percentile(n, 90)),
                                "tokens_per_word": round(float(n.sum() / max(words.sum(), 1)), 2),
                                **{f"share_cut_at_{c}": round(float((n > c).mean()), 4) for c in CUTS}}

out["tfidf_vocab"] = {}
for label, ngram in {"unigram": (1, 1), "uni+bigram": (1, 2)}.items():
    cv = CountVectorizer(ngram_range=ngram, min_df=2, max_df=0.5, stop_words="english", lowercase=True)
    X = cv.fit_transform(text)
    freq = np.asarray(X.sum(axis=0)).ravel()
    order = np.sort(freq)[::-1]
    vocab = cv.get_feature_names_out()
    out["tfidf_vocab"][label] = {
        "vocab_size": int(len(vocab)),
        "share_of_occurrences_top5000": round(float(order[:5000].sum() / order.sum()), 4),
        "share_of_occurrences_top20000": round(float(order[:20000].sum() / order.sum()), 4),
        "share_terms_with_digit": round(float(np.mean([any(ch.isdigit() for ch in v) for v in vocab])), 4),
    }

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
