#!/usr/bin/env python
# coding: utf-8

# In[2]:


pip install praw


# In[6]:


# ============================================================
# REDDIT (NO CREDENTIALS) END-TO-END DISSERTATION NOTEBOOK
# Uses Reddit public JSON endpoints:
#   - https://www.reddit.com/r/{sub}/search.json
#   - https://www.reddit.com/comments/{post_id}.json  (optional comments)
#
# Outputs to: "final dissertation folder/reddit/"
#   - reddit_raw_posts.csv
#   - reddit_raw_comments.csv (optional)
#   - reddit_dove_pantene_with_sentiment_topics.csv
#   - tables (.csv), figures (.png), stats_report_reddit.txt
# ============================================================

import os, re, math, time, random, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import requests

# Sentiment + topics
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline, AutoTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ---------------------------
# 0) SETTINGS (EDIT THESE)
# ---------------------------
USERNAME = "Alternative-Ant174"
USER_AGENT = f"MScDissertationBot/0.1 by u/{USERNAME}"
HEADERS = {"User-Agent": USER_AGENT}

SUBREDDITS = [
    "beauty", "HaircareScience", "SkincareAddiction", "MakeupAddiction",
    "FemaleHairAdvice", "CurlyHair", "AsianBeauty", "DrugstoreMUA"
]

QUERIES = [
    'Dove "real beauty"',
    "Dove self esteem",
    "Dove body confidence",
    'Pantene "strong is beautiful"',
    "Pantene hair strength",
    "Pantene confidence",
    "Dove",
    "Pantene",
]

MAX_PAGES_PER_QUERY = 5          # each page asks for up to 100
SLEEP_SEC = 2.0                  # be polite; avoid 429
MAX_POSTS_TOTAL = 5000           # hard safety cap

# Comments (optional)
FETCH_COMMENTS = False
MAX_COMMENTS_PER_POST = 200

# LDA topics
N_TOPICS = 10
MIN_DF = 5
MAX_DF = 0.90

# Output folder
BASE_OUT = "final dissertation folder"
OUT_DIR = os.path.join(BASE_OUT, "reddit")
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams["figure.dpi"] = 160

# ---------------------------
# 1) HELPERS
# ---------------------------
def safe_name(name: str) -> str:
    name = str(name)
    name = re.sub(r"[^\w\.\-]+", "_", name)
    name = re.sub(r"__+", "_", name).strip("_")
    return name

def save_table(x, name):
    x.to_csv(os.path.join(OUT_DIR, safe_name(name) + ".csv"), index=True)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, safe_name(name) + ".png"), bbox_inches="tight")
    plt.close()

def clean_text(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_brand_from_text(text):
    t = (text or "").lower()
    if "dove" in t:
        return "Dove"
    if "pantene" in t:
        return "Pantene"
    return None

def robust_get(url, params=None, max_retries=6):
    """GET with backoff for 429/5xx."""
    backoff = 2.0
    for attempt in range(max_retries):
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(backoff)
            backoff = min(backoff * 1.8, 30)
            continue
        # other errors: stop
        return r
    return r

# ---------------------------
# 2) EXTRACT POSTS via /search.json
# ---------------------------
def search_subreddit_json(subreddit, query, max_pages=5, sleep_sec=2):
    all_posts = []
    after = None

    for page in range(max_pages):
        base_url = f"https://www.reddit.com/r/{subreddit}/search.json"
        params = {
            "q": query,
            "restrict_sr": 1,
            "limit": 100,
            "sort": "new",
            "t": "all",
        }
        if after:
            params["after"] = after

        print(f"[{subreddit}] Page {page+1}/{max_pages} | query='{query}'")
        resp = robust_get(base_url, params=params)
        if resp.status_code != 200:
            print(f"  -> Stop. Status code: {resp.status_code}")
            break

        data = resp.json()
        children = data.get("data", {}).get("children", [])
        if not children:
            print("  -> No more posts.")
            break

        for child in children:
            all_posts.append(child.get("data", {}))

        after = data.get("data", {}).get("after")
        if not after:
            print("  -> Reached last page.")
            break

        time.sleep(sleep_sec)

    return all_posts

posts = []
seen_post_ids = set()

print("Starting extraction (posts)...")
for sub in SUBREDDITS:
    for q in QUERIES:
        batch = search_subreddit_json(sub, q, max_pages=MAX_PAGES_PER_QUERY, sleep_sec=SLEEP_SEC)
        for p in batch:
            pid = p.get("id")
            if not pid or pid in seen_post_ids:
                continue
            seen_post_ids.add(pid)

            title = clean_text(p.get("title", ""))
            selftext = clean_text(p.get("selftext", ""))
            combined = (title + " " + selftext).strip()

            brand = normalize_brand_from_text(combined)
            if brand is None:
                continue

            posts.append({
                "platform": "reddit",
                "doc_type": "submission",
                "id": pid,
                "subreddit": clean_text(p.get("subreddit", sub)),
                "query": q,
                "brand": brand,
                "created_utc": p.get("created_utc", np.nan),
                "title": title,
                "text": combined,
                "score": p.get("score", np.nan),
                "num_comments": p.get("num_comments", np.nan),
                "url": clean_text(p.get("url", "")),
            })

            if len(posts) >= MAX_POSTS_TOTAL:
                break
        if len(posts) >= MAX_POSTS_TOTAL:
            break
    if len(posts) >= MAX_POSTS_TOTAL:
        break

posts_df = pd.DataFrame(posts)
posts_path = os.path.join(OUT_DIR, "reddit_raw_posts.csv")
posts_df.to_csv(posts_path, index=False)
print("Saved:", posts_path, "| rows:", posts_df.shape[0])

# ---------------------------
# 3) (OPTIONAL) EXTRACT COMMENTS via /comments/{id}.json
# ---------------------------
comments_records = []
if FETCH_COMMENTS and len(posts_df) > 0:
    print("Starting extraction (comments)...")
    for i, row in posts_df.iterrows():
        pid = row["id"]
        url = f"https://www.reddit.com/comments/{pid}.json"
        resp = robust_get(url, params={"limit": 500, "sort": "new"})
        if resp.status_code != 200:
            time.sleep(SLEEP_SEC)
            continue

        try:
            data = resp.json()
            # structure: [post_listing, comments_listing]
            if not isinstance(data, list) or len(data) < 2:
                time.sleep(SLEEP_SEC)
                continue

            comments_listing = data[1]
            children = comments_listing.get("data", {}).get("children", [])

            # Flatten comments (some are "more" objects; ignore those)
            flat = []
            for c in children:
                if c.get("kind") != "t1":
                    continue
                cd = c.get("data", {})
                body = clean_text(cd.get("body", ""))
                if body:
                    flat.append(cd)

            # cap comments per post
            if len(flat) > MAX_COMMENTS_PER_POST:
                random.shuffle(flat)
                flat = flat[:MAX_COMMENTS_PER_POST]

            for cd in flat:
                body = clean_text(cd.get("body", ""))
                if not body:
                    continue

                brand_c = normalize_brand_from_text(body) or row["brand"]

                comments_records.append({
                    "platform": "reddit",
                    "doc_type": "comment",
                    "id": cd.get("id"),
                    "subreddit": row["subreddit"],
                    "query": row["query"],
                    "brand": brand_c,
                    "created_utc": cd.get("created_utc", row["created_utc"]),
                    "title": row["title"],
                    "text": body,
                    "score": cd.get("score", np.nan),
                    "num_comments": np.nan,
                    "url": row["url"],
                    "link_id": pid,
                    "parent_id": cd.get("parent_id"),
                })

        except Exception:
            pass

        time.sleep(SLEEP_SEC)

comments_df = pd.DataFrame(comments_records)
comments_path = os.path.join(OUT_DIR, "reddit_raw_comments.csv")
comments_df.to_csv(comments_path, index=False)
print("Saved:", comments_path, "| rows:", comments_df.shape[0])

# ---------------------------
# 4) BUILD ONE DATASET (posts + comments)
# ---------------------------
if len(comments_df) > 0:
    raw_all = pd.concat([posts_df, comments_df], ignore_index=True)
else:
    raw_all = posts_df.copy()

print("Combined rows:", raw_all.shape)

# Keep only Dove/Pantene; drop empty text
df = raw_all.copy()
df["text"] = df["text"].fillna("").map(clean_text)
df = df[df["brand"].isin(["Dove", "Pantene"]) & (df["text"].str.len() > 0)].copy()

# basic fields
df["created_utc"] = pd.to_numeric(df["created_utc"], errors="coerce")
df = df.dropna(subset=["created_utc"]).copy()
df["doc_len_words"] = df["text"].str.split().str.len()

# Phase: Early/Late within each brand by median created_utc
df["phase"] = "Late"
for b in ["Dove", "Pantene"]:
    med = df.loc[df["brand"] == b, "created_utc"].median()
    df.loc[(df["brand"] == b) & (df["created_utc"] <= med), "phase"] = "Early"

# For consistency with Amazon schema
df["product_family"] = "NA"

# ---------------------------
# 5) SENTIMENT: VADER + BERT (signed score)
# ---------------------------
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()
df["vader_compound"] = df["text"].map(lambda t: sia.polarity_scores(t)["compound"])

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
bert = pipeline("sentiment-analysis", model=MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def bert_sentiment_chunked(text: str, *, max_tokens: int = 256, overlap: int = 50, neutral_band: float = 0.10):
    """Chunk long texts for BERT sentiment.

    Why: SST-2 models are trained on short sequences; truncating long Reddit posts can bias predictions.
    Approach: tokenize -> sliding windows -> score each chunk -> length-weighted mean signed score.
    Returns: (label, confidence_proxy, signed_score)
    """
    text = clean_text(text)
    if not text:
        return None, np.nan, np.nan

    # Tokenize without adding special tokens to make chunking easier
    ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False, return_tensors=None)["input_ids"]
    if len(ids) <= max_tokens:
        out = bert(text, truncation=True, max_length=512)[0]
        lab = out["label"]
        sc = float(out["score"])
        signed = sc if lab == "POSITIVE" else -sc
        if abs(signed) < neutral_band:
            return "NEUTRAL", abs(signed), signed
        return lab, abs(signed), signed

    # Sliding windows with overlap
    step = max(1, max_tokens - overlap)
    signed_scores = []
    weights = []
    for start in range(0, len(ids), step):
        chunk_ids = ids[start:start + max_tokens]
        if not chunk_ids:
            break
        chunk_text = tokenizer.decode(chunk_ids)
        out = bert(chunk_text, truncation=True, max_length=512)[0]
        lab = out["label"]
        sc = float(out["score"])
        signed = sc if lab == "POSITIVE" else -sc
        signed_scores.append(signed)
        weights.append(len(chunk_ids))
        if start + max_tokens >= len(ids):
            break

    # Length-weighted aggregation
    agg = float(np.average(signed_scores, weights=weights)) if signed_scores else np.nan
    if np.isnan(agg):
        return None, np.nan, np.nan
    if abs(agg) < neutral_band:
        return "NEUTRAL", abs(agg), agg
    return ("POSITIVE" if agg > 0 else "NEGATIVE"), abs(agg), agg

bert_labels, bert_conf, bert_signed = [], [], []
for t in df["text"].tolist():
    try:
        lab, conf, signed = bert_sentiment_chunked(t)
    except Exception:
        lab, conf, signed = None, np.nan, np.nan
    bert_labels.append(lab)
    bert_conf.append(conf)
    bert_signed.append(signed)

df["bert_label"] = bert_labels
df["bert_confidence"] = pd.to_numeric(bert_conf, errors="coerce")
df["bert_score"] = pd.to_numeric(bert_signed, errors="coerce")

# ---------------------------
# 6) TOPICS: LDA
# ---------------------------
vectorizer = CountVectorizer(stop_words="english", max_df=MAX_DF, min_df=MIN_DF)
X = vectorizer.fit_transform(df["text"])

lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, learning_method="batch")
topic_dist = lda.fit_transform(X)
df["topic_id"] = topic_dist.argmax(axis=1)

# Topic dictionary (top words)
words = np.array(vectorizer.get_feature_names_out())
topic_rows = []
TOP_WORDS = 12
for k in range(N_TOPICS):
    top_idx = np.argsort(lda.components_[k])[::-1][:TOP_WORDS]
    topic_rows.append({"topic_id": k, "top_words": ", ".join(words[top_idx])})
topic_dict = pd.DataFrame(topic_rows)
save_table(topic_dict.set_index("topic_id"), "Table_TopicDictionary_reddit")

# ---------------------------
# 7) SAVE FINAL REDDIT DATASET
# ---------------------------
final_cols = [
    "platform","doc_type","id","subreddit","query","brand","phase","product_family",
    "created_utc","title","text","doc_len_words","score","num_comments",
    "vader_compound","bert_label","bert_confidence","bert_score","topic_id","url"
]
final_cols = [c for c in final_cols if c in df.columns]
final_path = os.path.join(OUT_DIR, "reddit_dove_pantene_with_sentiment_topics.csv")
df[final_cols].to_csv(final_path, index=False)
print("Saved final:", final_path, "| rows:", df.shape[0])

# ============================================================
# 8) ANALYSIS + TABLES + FIGURES (aligned with your Amazon structure)
# ============================================================
def cohen_d(x, y):
    x = np.array(x, dtype=float); y = np.array(y, dtype=float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = math.sqrt(((nx-1)*vx + (ny-1)*vy) / (nx+ny-2))
    return (np.mean(x) - np.mean(y)) / sp if sp > 0 else np.nan

def cramers_v(tab):
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.to_numpy().sum()
    r, k = tab.shape
    return math.sqrt(chi2 / (n * (min(r-1, k-1)))) if n > 0 and min(r-1, k-1) > 0 else np.nan

def vader_pol(x, pos=0.05, neg=-0.05):
    if pd.isna(x): return np.nan
    if x >= pos: return "pos"
    if x <= neg: return "neg"
    return "neu"

report = []
report.append(f"User-Agent: {USER_AGENT}")
report.append(f"Posts extracted: {len(posts_df)}")
report.append(f"Comments extracted: {len(comments_df)}")
report.append(f"Final rows: {len(df)}")
report.append(f"Brand counts: {df['brand'].value_counts().to_dict()}")
report.append(f"Phase counts: {df['phase'].value_counts().to_dict()}")
report.append(f"Doc types: {df['doc_type'].value_counts().to_dict()}")
report.append(f"Top subreddits: {df['subreddit'].value_counts().head(10).to_dict()}")

# Table 1 + Figure 1: volume by brand x phase
tbl1 = pd.crosstab(df["brand"], df["phase"])
save_table(tbl1, "Table1_counts_brand_by_phase_reddit")

plt.figure()
tbl1.plot(kind="bar")
plt.title("Figure1 (Reddit): Volume by Brand × Phase")
plt.xlabel("Brand")
plt.ylabel("Number of documents")
plt.legend(title="Phase")
save_fig("Figure1_volume_brand_by_phase_reddit")

# VADER plots + tests
dove_v = df[df["brand"]=="Dove"]["vader_compound"].dropna()
pan_v  = df[df["brand"]=="Pantene"]["vader_compound"].dropna()

plt.figure()
plt.boxplot([dove_v, pan_v], labels=["Dove","Pantene"], showfliers=False)
plt.title("Figure2 (Reddit): VADER by brand")
plt.ylabel("VADER compound")
save_fig("Figure2_vader_by_brand_reddit")

groups, labs = [], []
for b in ["Dove","Pantene"]:
    for p in ["Early","Late"]:
        s = df[(df["brand"]==b) & (df["phase"]==p)]["vader_compound"].dropna()
        if len(s) > 0:
            groups.append(s); labs.append(f"{b}\n{p}")

plt.figure()
plt.boxplot(groups, labels=labs, showfliers=False)
plt.title("Figure3 (Reddit): VADER by Brand × Phase")
plt.ylabel("VADER compound")
save_fig("Figure3_vader_brand_by_phase_reddit")

if len(dove_v) > 10 and len(pan_v) > 10:
    u = stats.mannwhitneyu(dove_v, pan_v, alternative="two-sided")
    d = cohen_d(dove_v, pan_v)
    report.append(f"\n[VADER] Dove vs Pantene: U={u.statistic:.2f}, p={u.pvalue:.6f}, d={d:.3f}")

for b in ["Dove","Pantene"]:
    e = df[(df["brand"]==b) & (df["phase"]=="Early")]["vader_compound"].dropna()
    l = df[(df["brand"]==b) & (df["phase"]=="Late")]["vader_compound"].dropna()
    if len(e) > 10 and len(l) > 10:
        u = stats.mannwhitneyu(e, l, alternative="two-sided")
        d = cohen_d(e, l)
        report.append(f"[VADER] {b} Early vs Late: U={u.statistic:.2f}, p={u.pvalue:.6f}, d={d:.3f}")

# BERT signed-score plots + correlation
dove_b = df[df["brand"]=="Dove"]["bert_score"].dropna()
pan_b  = df[df["brand"]=="Pantene"]["bert_score"].dropna()

plt.figure()
plt.boxplot([dove_b, pan_b], labels=["Dove","Pantene"], showfliers=False)
plt.title("Figure4 (Reddit): BERT signed score by brand")
plt.ylabel("BERT signed score")
save_fig("Figure4_bert_by_brand_reddit")

tmp = df[["vader_compound","bert_score"]].dropna()
if len(tmp) > 30:
    plt.figure()
    plt.scatter(tmp["vader_compound"], tmp["bert_score"], s=10, alpha=0.4)
    plt.title("Figure5 (Reddit): VADER vs BERT (signed score)")
    plt.xlabel("VADER compound")
    plt.ylabel("BERT signed score")
    save_fig("Figure5_vader_vs_bert_scatter_reddit")

    r, p = stats.pearsonr(tmp["vader_compound"], tmp["bert_score"])
    rho, pp = stats.spearmanr(tmp["vader_compound"], tmp["bert_score"])
    report.append(f"\n[Robustness] Pearson r={r:.3f}, p={p:.6f}")
    report.append(f"[Robustness] Spearman rho={rho:.3f}, p={pp:.6f}")

# Topics: prevalence + tests
tab_topic_brand = pd.crosstab(df["topic_id"], df["brand"])
tab_topic_brand_pct = (tab_topic_brand / tab_topic_brand.sum(axis=0) * 100).round(2)
save_table(tab_topic_brand, "Table_topic_counts_by_brand_reddit")
save_table(tab_topic_brand_pct, "Table_topic_percent_by_brand_reddit")

plt.figure()
tab_topic_brand_pct.plot(kind="bar")
plt.title("Figure6 (Reddit): Topic prevalence by brand (% of documents)")
plt.xlabel("Topic ID")
plt.ylabel("% of documents")
plt.legend(title="Brand")
save_fig("Figure6_topic_prevalence_by_brand_reddit")

chi2, p, dof, _ = stats.chi2_contingency(tab_topic_brand)
v = cramers_v(tab_topic_brand)
report.append(f"\n[Topics] Topic × Brand: chi2={chi2:.2f}, dof={dof}, p={p:.6f}, Cramers_V={v:.3f}")

# Topic shift stacked early vs late per brand
for b in ["Dove","Pantene"]:
    sub = df[df["brand"]==b]
    tab = pd.crosstab(sub["topic_id"], sub["phase"])
    for c in ["Early","Late"]:
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[["Early","Late"]]
    tab_pct = (tab / tab.sum(axis=0) * 100).fillna(0)

    plt.figure()
    bottom = np.zeros(2)
    for t in sorted(tab_pct.index):
        vals = tab_pct.loc[t, ["Early","Late"]].to_numpy()
        plt.bar(["Early","Late"], vals, bottom=bottom, label=str(t))
        bottom += vals
    plt.title(f"Figure7 (Reddit): Topic shift for {b} (Early vs Late, %)")
    plt.xlabel("Phase")
    plt.ylabel("% of documents")
    plt.legend(title="Topic ID", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_fig(f"Figure7_topic_shift_{b}_reddit")

# Topic ↔ sentiment tables + figures
t_vader = df.groupby(["topic_id","brand","phase"])["vader_compound"].agg(["count","mean","median","std"]).round(4)
save_table(t_vader, "Table_topic_sentiment_vader_reddit")

mean_v = df.groupby(["topic_id","brand"])["vader_compound"].mean().unstack().sort_index()
plt.figure()
mean_v.plot(kind="bar")
plt.title("Figure8 (Reddit): Mean VADER by topic (brand comparison)")
plt.xlabel("Topic ID")
plt.ylabel("Mean VADER compound")
plt.legend(title="Brand")
save_fig("Figure8_mean_vader_by_topic_brand_reddit")

t_bert = df.groupby(["topic_id","brand","phase"])["bert_score"].agg(["count","mean","median","std"]).round(4)
save_table(t_bert, "Table_topic_sentiment_bert_reddit")

mean_b = df.groupby(["topic_id","brand"])["bert_score"].mean().unstack().sort_index()
plt.figure()
mean_b.plot(kind="bar")
plt.title("Figure9 (Reddit): Mean BERT signed score by topic (brand comparison)")
plt.xlabel("Topic ID")
plt.ylabel("Mean BERT signed score")
plt.legend(title="Brand")
save_fig("Figure9_mean_bert_by_topic_brand_reddit")

# Agreement heatmap: VADER polarity vs BERT polarity
tmp2 = df.dropna(subset=["vader_compound","bert_label"]).copy()
tmp2["vader_pol"] = tmp2["vader_compound"].apply(vader_pol)
tmp2["bert_pol"] = tmp2["bert_label"].map({"POSITIVE":"pos","NEGATIVE":"neg","NEUTRAL":"neu"}).fillna("neu")
cm = pd.crosstab(tmp2["vader_pol"], tmp2["bert_pol"])
save_table(cm, "Table_vader_vs_bert_confusion_reddit")

cm2 = cm.reindex(index=["neg","neu","pos"], columns=["neg","neu","pos"], fill_value=0)
plt.figure()
arr = cm2.to_numpy()
plt.imshow(arr, aspect="auto")
plt.title("Figure10 (Reddit): VADER polarity vs BERT polarity (counts)")
plt.xlabel("BERT polarity")
plt.ylabel("VADER polarity")
plt.xticks([0,1,2], ["neg","neu","pos"])
plt.yticks([0,1,2], ["neg","neu","pos"])
plt.colorbar(label="Count")
for (i,j), val in np.ndenumerate(arr):
    plt.text(j, i, str(int(val)), ha="center", va="center")
save_fig("Figure10_vader_vs_bert_confusion_heatmap_reddit")

# Save stats report
report_path = os.path.join(OUT_DIR, "stats_report_reddit.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\nDONE ✅ Reddit pipeline complete (no credentials).")
print("Outputs in:", OUT_DIR)
print("Key files:")
print(" - reddit_raw_posts.csv")
print(" - reddit_raw_comments.csv (if enabled)")
print(" - reddit_dove_pantene_with_sentiment_topics.csv")
print(" - stats_report_reddit.txt")
print(" - Figures (*.png) + Tables (*.csv)")


# In[ ]:




