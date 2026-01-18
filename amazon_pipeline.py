#!/usr/bin/env python
# coding: utf-8

# In[7]:


pip install pandas numpy nltk transformers torch scikit-learn tqdm requests


# In[9]:


# ==========================
# IMPORTS
# ==========================
import os
import gzip
import json
import requests
import pandas as pd
import numpy as np

from datetime import timedelta

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from tqdm import tqdm

nltk.download('vader_lexicon', quiet=True)
tqdm.pandas()

# ==========================
# PATHS
# ==========================
# assume notebook is in Dissertation_Business_Analytics_Harini/03_code
ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
RAW_FOLDER = os.path.join(ROOT, "02_data", "raw")
PROCESSED_FOLDER = os.path.join(ROOT, "02_data", "processed")
os.makedirs(RAW_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

print("ROOT:", ROOT)
print("RAW_FOLDER:", RAW_FOLDER)
print("PROCESSED_FOLDER:", PROCESSED_FOLDER)

# ==========================
# UCSD DATASET URLs (NO KAGGLE)
# ==========================
REVIEW_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/All_Beauty.json.gz"
META_URL   = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_All_Beauty.json.gz"

review_gz_path = os.path.join(RAW_FOLDER, "All_Beauty.json.gz")
meta_gz_path   = os.path.join(RAW_FOLDER, "meta_All_Beauty.json.gz")

# ==========================
# DOWNLOAD FILES (ONLY IF NOT ALREADY THERE)
# ==========================
def download_if_needed(url, path):
    if os.path.exists(path):
        print(f"File already exists, skipping download: {path}")
        return
    print(f"Downloading from {url}")
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    with open(path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"Saved to {path}")

download_if_needed(REVIEW_URL, review_gz_path)
download_if_needed(META_URL, meta_gz_path)

# ==========================
# PARSE JSON.GZ TO DATAFRAME
# ==========================
def parse_json_gz_to_df(path, max_rows=None):
    """
    Reads a .json.gz file where each line is a JSON object,
    returns a pandas DataFrame.
    """
    records = []
    with gzip.open(path, "rb") as f:
        for i, line in enumerate(f):
            records.append(json.loads(line))
            if max_rows is not None and (i + 1) >= max_rows:
                break
    return pd.DataFrame(records)

print("Reading All_Beauty reviews (this may take a bit)...")
reviews_df = parse_json_gz_to_df(review_gz_path)
print("Reviews shape:", reviews_df.shape)
print("Review columns:", reviews_df.columns.tolist())

print("Reading All_Beauty metadata...")
meta_df = parse_json_gz_to_df(meta_gz_path)
print("Metadata shape:", meta_df.shape)
print("Metadata columns:", meta_df.columns.tolist())

# ==========================
# BUILD STANDARD REVIEW TABLE
# ==========================
# Reviews: use asin, reviewText, summary, overall, unixReviewTime
reviews = reviews_df[["asin", "reviewText", "summary", "overall", "unixReviewTime"]].copy()

# Metadata: use asin, title, brand BUT RENAME brand -> brand_meta to avoid duplicate 'brand'
meta = meta_df[["asin", "title", "brand"]].copy()
meta = meta.rename(columns={"brand": "brand_meta"})

# Merge on product ID (asin)
df = reviews.merge(meta, on="asin", how="left")
print("Merged shape (reviews + meta):", df.shape)

# Clean / standardise column names
df["product_title"]   = df["title"].fillna("").astype(str)
df["review_text"]     = df["reviewText"].fillna("").astype(str)
df["review_summary"]  = df["summary"].fillna("").astype(str)
df["star_rating"]     = df["overall"]

# Combine summary + full text
df["full_text"] = (df["product_title"] + " " + df["review_summary"] + " " + df["review_text"]).str.strip()

# Convert unixReviewTime (seconds) to datetime
df["review_date"] = pd.to_datetime(df["unixReviewTime"], unit="s", errors="coerce")
df = df.dropna(subset=["review_date", "full_text"])
print("After cleaning:", df.shape)

# Lowercase helper columns
df["product_title_lower"] = df["product_title"].str.lower()
df["brand_meta_lower"]    = df["brand_meta"].fillna("").astype(str).str.lower()

# ==========================
# FILTER TO DOVE & PANTENE (using title OR brand_meta)
# ==========================
is_dove = (
    df["product_title_lower"].str.contains("dove", na=False)
    | df["brand_meta_lower"].str.contains("dove", na=False)
)

is_pantene = (
    df["product_title_lower"].str.contains("pantene", na=False)
    | df["brand_meta_lower"].str.contains("pantene", na=False)
)

df["brand_clean"] = np.select(
    [is_dove, is_pantene],
    ["Dove", "Pantene"],
    default=None
)

df_brands = df[df["brand_clean"].notna()].copy()

# IMPORTANT: create ONE clean 'brand' column for grouping; no duplicates now
df_brands["brand"] = df_brands["brand_clean"]
df_brands = df_brands.drop(columns=["brand_clean"])

print("Dove + Pantene rows:", df_brands.shape[0])
print(df_brands["brand"].value_counts())

# ==========================
# PRODUCT FAMILY CLASSIFICATION
# ==========================
def classify_product_family(row):
    title = row["product_title_lower"]
    brand = row["brand"]

    if brand == "Dove":
        if "body wash" in title or "bodywash" in title or "shower" in title:
            return "Body Wash"
        elif "soap" in title or "beauty bar" in title or "bar soap" in title:
            return "Soap"
        elif "deo" in title or "deodorant" in title or "antiperspirant" in title:
            return "Deodorant"
        else:
            return "Other Dove"

    if brand == "Pantene":
        if "shampoo" in title:
            return "Shampoo"
        elif "conditioner" in title:
            return "Conditioner"
        elif "mask" in title or "treatment" in title or "oil" in title:
            return "Treatment"
        else:
            return "Other Pantene"

    return "Other"

df_brands["product_family"] = df_brands.apply(classify_product_family, axis=1)
print(df_brands["product_family"].value_counts())

# ==========================
# EARLY vs LATE PHASE (per brand × family)
# ==========================
def label_phase(group, months_early=6):
    group = group.copy()
    first_date = group["review_date"].min()
    cutoff = first_date + pd.DateOffset(months=months_early)
    group["phase"] = np.where(group["review_date"] <= cutoff, "early", "late")
    return group

df_phased = (
    df_brands
    .groupby(["brand", "product_family"], group_keys=False)
    .apply(label_phase, months_early=6)
)

print("Phase counts:", df_phased["phase"].value_counts())

# ==========================
# OPTIONAL: DOWNSAMPLE (to keep BERT/LDA manageable)
# ==========================
N = 3000  # max per (brand, phase). Increase if your machine is strong.

def sample_group(group, n=N):
    if len(group) > n:
        return group.sample(n, random_state=42)
    return group

df_work = (
    df_phased
    .groupby(["brand", "phase"], group_keys=False)
    .apply(sample_group, n=N)
).copy()

print("After sampling:", df_work.shape)
print(df_work["brand"].value_counts())
print(df_work["phase"].value_counts())

# ==========================
# VADER SENTIMENT
# ==========================
print("Running VADER sentiment...")
vader = SentimentIntensityAnalyzer()

def get_vader_compound(text):
    return vader.polarity_scores(str(text))["compound"]

df_work["vader_compound"] = df_work["full_text"].progress_apply(get_vader_compound)

def label_vader(c):
    if c >= 0.05:
        return "Positive"
    elif c <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df_work["vader_label"] = df_work["vader_compound"].apply(label_vader)
print("VADER label counts:")
print(df_work["vader_label"].value_counts())

# ==========================
# BERT SENTIMENT (DistilBERT)
# ==========================
print("Loading BERT sentiment model (distilbert-base-uncased-finetuned-sst-2-english)...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def get_bert_label(text):
    text = str(text)
    if not text:
        return "Neutral"
    try:
        result = sentiment_pipeline(text[:512])[0]
        if result["label"] == "POSITIVE":
            return "Positive"
        elif result["label"] == "NEGATIVE":
            return "Negative"
        else:
            return "Neutral"
    except Exception:
        return "Error"

print("Running BERT sentiment (this may take a while)...")
df_work["bert_label"] = df_work["full_text"].progress_apply(get_bert_label)
print("BERT label counts:")
print(df_work["bert_label"].value_counts())

# ==========================
# TOPIC MODELLING (LDA)
# ==========================
print("Preparing text for LDA...")
texts = df_work["full_text"].fillna("").astype(str)

cv = CountVectorizer(
    max_df=0.9,
    min_df=10,          # adjust if dataset is small/large
    stop_words="english"
)
dtm = cv.fit_transform(texts)
print("DTM shape:", dtm.shape)

n_topics = 6  # you can change this later

print(f"Fitting LDA with {n_topics} topics...")
lda_model = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    learning_method="batch"
)
lda_model.fit(dtm)

feature_names = cv.get_feature_names_out()

def print_topics(model, feature_names, n_top_words=10):
    for topic_idx, topic in enumerate(model.components_):
        top_indices = topic.argsort()[-n_top_words:]
        top_terms = [feature_names[i] for i in top_indices]
        print(f"\nTopic {topic_idx}:")
        print(", ".join(top_terms))

print_topics(lda_model, feature_names, n_top_words=10)

print("Assigning topic IDs...")
topic_proportions = lda_model.transform(dtm)
df_work["topic_id"] = topic_proportions.argmax(axis=1)
print("Topic counts:")
print(df_work["topic_id"].value_counts())

# ==========================
# SAVE FINAL CSV
# ==========================
output_path = os.path.join(PROCESSED_FOLDER, "amazon_dove_pantene_ucsd_with_sentiment_topics.csv")
df_work.to_csv(output_path, index=False)

print("\n✅ DONE!")
print("Saved final dataset to:", output_path)
print("Final shape:", df_work.shape)
df_work.head()


# In[11]:


pip install matplotlib


# In[16]:


# ============================================================
# ONE-SHOT DISSERTATION ANALYSIS SCRIPT (Amazon UCSD: Dove vs Pantene)
# - Loads: amazon_dove_pantene_ucsd_with_sentiment_topics.csv (same folder OR /mnt/data)
# - Outputs: ALL tables (CSV), ALL figures (PNG), and stats_report.txt
# - Saves everything into a NEW folder: "final dissertation folder"
# - Uses correct BERT visuals for label-based BERT (counts + %positive + jitter + agreement)
# ============================================================

import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ---------------------------
# 0) SETTINGS
# ---------------------------
FILENAME = "amazon_dove_pantene_ucsd_with_sentiment_topics.csv"
OUT_DIR = "final dissertation folder"
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams["figure.dpi"] = 160

# ---------------------------
# 1) LOAD DATA (robust path)
# ---------------------------
if os.path.exists(FILENAME):
    CSV_PATH = FILENAME
elif os.path.exists(os.path.join("/mnt/data", FILENAME)):
    CSV_PATH = os.path.join("/mnt/data", FILENAME)
else:
    raise FileNotFoundError(
        f"Could not find '{FILENAME}' in current folder or /mnt/data.\n"
        f"Current folder: {os.getcwd()}\n"
        f"Files here (first 50): {os.listdir('.')[:50]}"
    )

df = pd.read_csv(CSV_PATH)
print("Loaded:", df.shape)
print("Columns:", list(df.columns))

# ---------------------------
# 2) REQUIRED COLUMNS (your dataset)
# ---------------------------
REQUIRED = ["brand", "phase", "topic_id", "vader_compound", "bert_label"]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

brand_col = "brand"
phase_col = "phase"
topic_col = "topic_id"
vader_col = "vader_compound"
bert_label_col = "bert_label"

family_col = "product_family" if "product_family" in df.columns else None
rating_col = "star_rating" if "star_rating" in df.columns else ("overall" if "overall" in df.columns else None)
text_col = "full_text" if "full_text" in df.columns else ("reviewText" if "reviewText" in df.columns else None)

# ---------------------------
# 3) CLEAN + STANDARDISE
# ---------------------------
df2 = df.copy()

df2[brand_col] = df2[brand_col].astype(str).str.strip()
df2["brand_std"] = df2[brand_col].str.lower().map(
    lambda x: "Dove" if "dove" in x else ("Pantene" if "pantene" in x else x)
)

df2[phase_col] = df2[phase_col].astype(str).str.strip()
df2["phase_std"] = df2[phase_col].str.lower().map(
    lambda x: "Early" if "early" in x else ("Late" if "late" in x else x)
)

df2[vader_col] = pd.to_numeric(df2[vader_col], errors="coerce")
df2[topic_col] = pd.to_numeric(df2[topic_col], errors="coerce")

if rating_col is not None:
    df2[rating_col] = pd.to_numeric(df2[rating_col], errors="coerce")

if text_col is not None:
    df2["review_len_words"] = df2[text_col].astype(str).str.split().str.len()
else:
    df2["review_len_words"] = np.nan

# Convert bert_label -> numeric score: Positive=+1, Negative=-1, Neutral=0 (if present)
def bert_to_score(x):
    if pd.isna(x):
        return np.nan
    xl = str(x).strip().lower()
    if "pos" in xl:
        return 1.0
    if "neg" in xl:
        return -1.0
    if "neu" in xl:
        return 0.0
    return np.nan

df2["bert_score"] = df2[bert_label_col].apply(bert_to_score)

# Core analysis dataset (needs brand, phase, sentiments, topic)
df_core = df2.dropna(subset=["brand_std", "phase_std", vader_col, "bert_score", topic_col]).copy()

# ---------------------------
# 4) OUTPUT HELPERS (safe filenames)
# ---------------------------
def safe_name(name: str) -> str:
    name = str(name)
    name = re.sub(r"[^\w\.\-]+", "_", name)     # remove / and other unsafe chars
    name = re.sub(r"__+", "_", name).strip("_") # collapse underscores
    return name

def save_table(x, name):
    path = os.path.join(OUT_DIR, safe_name(name) + ".csv")
    x.to_csv(path, index=True)

def save_fig(name):
    path = os.path.join(OUT_DIR, safe_name(name) + ".png")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()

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
    if pd.isna(x):
        return np.nan
    if x >= pos:
        return "pos"
    if x <= neg:
        return "neg"
    return "neu"

report = []
report.append(f"CSV_PATH: {CSV_PATH}")
report.append(f"Raw shape: {df2.shape}")
report.append(f"Core shape (non-missing essentials): {df_core.shape}")
report.append(f"Brand counts (core): {df_core['brand_std'].value_counts().to_dict()}")
report.append(f"Phase counts (core): {df_core['phase_std'].value_counts().to_dict()}")
report.append(f"BERT label counts (raw): {df2[bert_label_col].value_counts(dropna=False).to_dict()}")

# ============================================================
# A) DESCRIPTIVES (Tables + Figures)
# ============================================================

# Table A1: counts by brand x phase
tbl_counts = pd.crosstab(df2["brand_std"], df2["phase_std"])
save_table(tbl_counts, "Table_A1_counts_brand_by_phase")

# Figure A1: volume by brand x phase
plt.figure()
tbl_counts.plot(kind="bar")
plt.title("Figure A1: Review volume by Brand × Phase")
plt.xlabel("Brand")
plt.ylabel("Number of reviews")
plt.legend(title="Phase")
save_fig("Figure_A1_volume_brand_by_phase")

# Table A2: review characteristics
rows = []
for (b, p), sub in df2.groupby(["brand_std", "phase_std"]):
    r = {"brand": b, "phase": p, "n_reviews": len(sub)}
    if rating_col is not None:
        r["rating_mean"] = sub[rating_col].mean()
        r["rating_median"] = sub[rating_col].median()
    if text_col is not None:
        r["len_words_mean"] = sub["review_len_words"].mean()
        r["len_words_median"] = sub["review_len_words"].median()
    if family_col is not None:
        r["n_product_families"] = sub[family_col].nunique(dropna=True)
    rows.append(r)

tbl_chars = pd.DataFrame(rows).sort_values(["brand", "phase"])
save_table(tbl_chars, "Table_A2_review_characteristics")

# Figure A2: rating distribution by brand (if available)
if rating_col is not None:
    plt.figure()
    for b in ["Dove", "Pantene"]:
        s = df2[df2["brand_std"] == b][rating_col].dropna()
        if len(s) > 0:
            plt.hist(s, bins=np.arange(0.5, 6.6, 1.0), alpha=0.5, label=b)
    plt.title("Figure A2: Rating distribution by brand")
    plt.xlabel("Star rating")
    plt.ylabel("Count")
    plt.legend()
    save_fig("Figure_A2_rating_distribution_by_brand")

# ============================================================
# B) VADER SENTIMENT (continuous) — plots + stats
# ============================================================

# Figure B1: VADER by brand (boxplot)
dove_v = df_core[df_core["brand_std"] == "Dove"][vader_col].dropna()
pan_v  = df_core[df_core["brand_std"] == "Pantene"][vader_col].dropna()

plt.figure()
plt.boxplot([dove_v, pan_v], labels=["Dove", "Pantene"], showfliers=False)
plt.title("Figure B1: VADER sentiment by brand")
plt.ylabel("VADER compound")
save_fig("Figure_B1_vader_by_brand_boxplot")

# Figure B2: VADER by brand x phase (boxplot)
groups, labs = [], []
for b in ["Dove", "Pantene"]:
    for p in ["Early", "Late"]:
        s = df_core[(df_core["brand_std"] == b) & (df_core["phase_std"] == p)][vader_col].dropna()
        if len(s) > 0:
            groups.append(s); labs.append(f"{b}\n{p}")

plt.figure()
plt.boxplot(groups, labels=labs, showfliers=False)
plt.title("Figure B2: VADER sentiment by Brand × Phase")
plt.ylabel("VADER compound")
save_fig("Figure_B2_vader_brand_by_phase_boxplot")

# VADER stats
if len(dove_v) > 5 and len(pan_v) > 5:
    u = stats.mannwhitneyu(dove_v, pan_v, alternative="two-sided")
    d = cohen_d(dove_v, pan_v)
    report.append("\n[VADER] Dove vs Pantene (Mann–Whitney):")
    report.append(f"U={u.statistic:.2f}, p={u.pvalue:.6f}, Cohen_d={d:.3f}")

for b in ["Dove", "Pantene"]:
    e = df_core[(df_core["brand_std"] == b) & (df_core["phase_std"] == "Early")][vader_col].dropna()
    l = df_core[(df_core["brand_std"] == b) & (df_core["phase_std"] == "Late")][vader_col].dropna()
    if len(e) > 5 and len(l) > 5:
        u = stats.mannwhitneyu(e, l, alternative="two-sided")
        d = cohen_d(e, l)
        report.append(f"[VADER] {b} Early vs Late (Mann–Whitney): U={u.statistic:.2f}, p={u.pvalue:.6f}, Cohen_d={d:.3f}")

# ============================================================
# C) BERT (label-based) — correct plots + stats
# ============================================================

bert_df = df2.dropna(subset=["brand_std", "phase_std", "bert_score"]).copy()
bert_df["bert_pos"] = (bert_df["bert_score"] == 1.0).astype(int)

# Figure C1: BERT counts by brand (bar)
counts_brand = pd.crosstab(bert_df["brand_std"], bert_df["bert_score"])
for col in [-1.0, 0.0, 1.0]:
    if col not in counts_brand.columns:
        counts_brand[col] = 0
counts_brand = counts_brand[[-1.0, 0.0, 1.0]]
save_table(counts_brand, "Table_C1_bert_counts_by_brand")

plt.figure()
counts_brand.plot(kind="bar")
plt.title("Figure C1: BERT counts by brand (Neg=-1, Neu=0, Pos=+1)")
plt.xlabel("Brand")
plt.ylabel("Number of reviews")
plt.legend(title="BERT score")
save_fig("Figure_C1_bert_counts_by_brand")

# Table/ Figure C2: % Positive by brand x phase (with SE)
grp = (
    bert_df.groupby(["brand_std", "phase_std"])["bert_pos"]
    .agg(["count", "mean"])
    .rename(columns={"count": "n", "mean": "pos_rate"})
    .reset_index()
)
grp["se"] = np.sqrt(grp["pos_rate"] * (1 - grp["pos_rate"]) / grp["n"])
save_table(grp, "Table_C2_bert_positive_rate_by_brand_phase")

brands = ["Dove", "Pantene"]
x = np.arange(len(brands))
w = 0.35

def pick(b, ph):
    r = grp[(grp["brand_std"] == b) & (grp["phase_std"] == ph)]
    if len(r) == 0:
        return np.nan, np.nan
    return float(r["pos_rate"].iloc[0]), float(r["se"].iloc[0])

posE, seE, posL, seL = [], [], [], []
for b in brands:
    p, s = pick(b, "Early"); posE.append(p); seE.append(s)
    p, s = pick(b, "Late");  posL.append(p); seL.append(s)

plt.figure()
plt.bar(x - w/2, posE, width=w, yerr=seE, capsize=4, label="Early")
plt.bar(x + w/2, posL, width=w, yerr=seL, capsize=4, label="Late")
plt.xticks(x, brands)
plt.ylim(0, 1)
plt.title("Figure C2: BERT % Positive by Brand × Phase")
plt.xlabel("Brand")
plt.ylabel("Proportion Positive")
plt.legend(title="Phase")
save_fig("Figure_C2_bert_positive_rate_brand_by_phase")

# Figure C3: jitter plot (visibility)
plt.figure()
for i, b in enumerate(brands):
    sub = bert_df[bert_df["brand_std"] == b]["bert_score"].dropna().to_numpy()
    if len(sub) == 0:
        continue
    xj = np.random.normal(loc=i, scale=0.04, size=len(sub))
    yj = sub + np.random.normal(loc=0, scale=0.03, size=len(sub))
    plt.scatter(xj, yj, s=8, alpha=0.25)

plt.xticks(range(len(brands)), brands)
plt.yticks([-1, 0, 1], ["Negative (-1)", "Neutral (0)", "Positive (+1)"])
plt.title("Figure C3: BERT score by brand (jittered)")
plt.xlabel("Brand")
plt.ylabel("BERT score")
save_fig("Figure_C3_bert_jitter_by_brand")

# BERT stats (brand difference using 2x2 on Positive vs Non-Positive)
bert_df["bert_nonneg"] = (bert_df["bert_score"] == 1.0).astype(int)  # positive indicator
tab_pos_brand = pd.crosstab(bert_df["brand_std"], bert_df["bert_nonneg"])
# ensure columns [0,1]
for col in [0, 1]:
    if col not in tab_pos_brand.columns:
        tab_pos_brand[col] = 0
tab_pos_brand = tab_pos_brand[[0, 1]]
save_table(tab_pos_brand, "Table_C3_bert_positive_vs_not_by_brand")

chi2, p, dof, _ = stats.chi2_contingency(tab_pos_brand)
v = cramers_v(tab_pos_brand)
report.append("\n[BERT] Positive vs Not-Positive by Brand (Chi-square):")
report.append(f"chi2={chi2:.2f}, dof={dof}, p={p:.6f}, Cramers_V={v:.3f}")

# ============================================================
# D) TOPICS — prevalence + shifts + tests
# ============================================================

# Table D1: topic counts + % by brand
tab_topic_brand = pd.crosstab(df_core[topic_col], df_core["brand_std"])
tab_topic_brand_pct = (tab_topic_brand / tab_topic_brand.sum(axis=0) * 100).round(2)
save_table(tab_topic_brand, "Table_D1_topic_counts_by_brand")
save_table(tab_topic_brand_pct, "Table_D2_topic_percent_by_brand")

# Figure D1: topic % by brand
plt.figure()
tab_topic_brand_pct.plot(kind="bar")
plt.title("Figure D1: Topic prevalence by brand (% of reviews)")
plt.xlabel("Topic ID")
plt.ylabel("% of reviews")
plt.legend(title="Brand")
save_fig("Figure_D1_topic_prevalence_by_brand")

chi2, p, dof, _ = stats.chi2_contingency(tab_topic_brand)
v = cramers_v(tab_topic_brand)
report.append("\n[Topics] Topic × Brand (Chi-square):")
report.append(f"chi2={chi2:.2f}, dof={dof}, p={p:.6f}, Cramers_V={v:.3f}")

# Table D3: topic counts by brand x phase
tab_topic_brand_phase = pd.crosstab(df_core[topic_col], [df_core["brand_std"], df_core["phase_std"]])
save_table(tab_topic_brand_phase, "Table_D3_topic_counts_by_brand_by_phase")

# Figure D2/D3: topic shift stacked (Early vs Late) per brand + chi-square within brand
for b in ["Dove", "Pantene"]:
    sub = df_core[df_core["brand_std"] == b]
    tab = pd.crosstab(sub[topic_col], sub["phase_std"])
    for c in ["Early", "Late"]:
        if c not in tab.columns:
            tab[c] = 0
    tab = tab[["Early", "Late"]]
    tab_pct = (tab / tab.sum(axis=0) * 100).fillna(0)

    plt.figure()
    bottom = np.zeros(2)
    for t in sorted(tab_pct.index):
        vals = tab_pct.loc[t, ["Early", "Late"]].to_numpy()
        plt.bar(["Early", "Late"], vals, bottom=bottom, label=str(int(t)) if not pd.isna(t) else str(t))
        bottom += vals

    plt.title(f"Figure D2: Topic shift for {b} (Early vs Late, %)")
    plt.xlabel("Phase")
    plt.ylabel("% of reviews")
    plt.legend(title="Topic ID", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_fig(f"Figure_D2_topic_shift_{b}_early_vs_late")

    chi2b, pb, dofb, _ = stats.chi2_contingency(tab)
    vb = cramers_v(tab)
    report.append(f"[Topics] {b} Topic × Phase (Chi-square): chi2={chi2b:.2f}, dof={dofb}, p={pb:.6f}, Cramers_V={vb:.3f}")

# ============================================================
# E) TOPIC ↔ SENTIMENT (VADER + BERT)
# ============================================================

# Table E1: VADER by topic x brand x phase
t_vader = (
    df_core.groupby([topic_col, "brand_std", "phase_std"])[vader_col]
    .agg(["count", "mean", "median", "std"])
    .round(4)
)
save_table(t_vader, "Table_E1_vader_by_topic_brand_phase")

# Figure E1: mean VADER by topic (brand comparison)
mean_v = df_core.groupby([topic_col, "brand_std"])[vader_col].mean().unstack().sort_index()
plt.figure()
mean_v.plot(kind="bar")
plt.title("Figure E1: Mean VADER by topic (brand comparison)")
plt.xlabel("Topic ID")
plt.ylabel("Mean VADER compound")
plt.legend(title="Brand")
save_fig("Figure_E1_mean_vader_by_topic_brand")

# BERT: positive rate by topic x brand x phase
tmpb = df_core.copy()
tmpb["bert_pos"] = (tmpb["bert_score"] == 1.0).astype(int)

t_bert = (
    tmpb.groupby([topic_col, "brand_std", "phase_std"])["bert_pos"]
    .agg(["count", "mean"])
    .rename(columns={"mean": "pos_rate"})
    .round(4)
)
save_table(t_bert, "Table_E2_bert_posrate_by_topic_brand_phase")

# Figure E2: BERT %positive by topic (brand comparison)
mean_bp = tmpb.groupby([topic_col, "brand_std"])["bert_pos"].mean().unstack().sort_index()
plt.figure()
mean_bp.plot(kind="bar")
plt.title("Figure E2: BERT % Positive by topic (brand comparison)")
plt.xlabel("Topic ID")
plt.ylabel("Proportion Positive")
plt.ylim(0, 1)
plt.legend(title="Brand")
save_fig("Figure_E2_bert_positive_rate_by_topic_brand")

# ============================================================
# F) ROBUSTNESS: VADER vs BERT agreement (confusion heatmap)
# ============================================================
tmp_agree = df2.dropna(subset=[vader_col, "bert_score"]).copy()
tmp_agree["vader_pol"] = tmp_agree[vader_col].apply(vader_pol)
tmp_agree["bert_pol"] = tmp_agree["bert_score"].map({1.0: "pos", 0.0: "neu", -1.0: "neg"})

cm = pd.crosstab(tmp_agree["vader_pol"], tmp_agree["bert_pol"])
save_table(cm, "Table_F1_vader_vs_bert_confusion")

# Heatmap (matplotlib only)
cm2 = cm.reindex(index=["neg", "neu", "pos"], columns=["neg", "neu", "pos"], fill_value=0)
plt.figure()
arr = cm2.to_numpy()
plt.imshow(arr, aspect="auto")
plt.title("Figure F1: VADER polarity vs BERT polarity (counts)")
plt.xlabel("BERT polarity")
plt.ylabel("VADER polarity")
plt.xticks([0, 1, 2], ["neg", "neu", "pos"])
plt.yticks([0, 1, 2], ["neg", "neu", "pos"])
plt.colorbar(label="Count")
for (i, j), val in np.ndenumerate(arr):
    plt.text(j, i, str(int(val)), ha="center", va="center")
save_fig("Figure_F1_vader_vs_bert_confusion_heatmap")

# ============================================================
# 5) SAVE REPORT
# ============================================================
report_path = os.path.join(OUT_DIR, "stats_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\nDONE ✅")
print(f"All outputs saved in: '{OUT_DIR}'")
print("Files include: tables (.csv), figures (.png), stats_report.txt")


# In[ ]:





# In[ ]:





# In[ ]:




