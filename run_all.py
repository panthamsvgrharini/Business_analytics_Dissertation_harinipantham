"""harinidissertationsenti: end-to-end reproducible pipeline for dissertation outputs.

This script regenerates all tables/figures for:
- Amazon reviews (Dove vs Pantene)
- Reddit submissions (Dove vs Pantene)

Key improvement vs earlier notebook version:
- Reddit BERT is computed with CHUNKED inference to reduce long-text bias.
  (If you cannot download the model in your environment, point MODEL_NAME
   to a local model folder or run once online to cache weights.)

Outputs
-------
Saves CSV tables, PNG figures, and a stats report into:
  ./outputs/amazon
  ./outputs/reddit

Usage
-----
python run_all.py \
  --amazon_csv ../outputs/shared/amazon_dove_pantene_ucsd_with_sentiment_topics.csv \
  --reddit_csv  ../outputs/shared/reddit_dove_pantene_with_sentiment_topics.csv \
  --reddit_raw  ../outputs/shared/reddit_raw_posts.csv \
  --out_root    ../outputs

"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, chi2_contingency, pearsonr, spearmanr

# --- Sentiment models ---
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Transformers is optional at import time; we only require it when --recompute_reddit_bert is enabled.
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
except Exception:
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    torch = None


# ----------------------------
# Config
# ----------------------------
MODEL_NAME_DEFAULT = "distilbert-base-uncased-finetuned-sst-2-english"


@dataclass
class BertResult:
    label: str
    confidence: float
    score: float  # signed: +pos_prob, -neg_prob (or pos_prob - neg_prob)


# ----------------------------
# Helpers: IO
# ----------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


# ----------------------------
# Helpers: Stats
# ----------------------------

def mann_whitney_report(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Return U, p, Cohen's d (approx using pooled std; fine for reporting effect size)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    # Cohen's d
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        d = np.nan
    else:
        sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
        s_pooled = np.sqrt(((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2)) if (nx + ny - 2) > 0 else np.nan
        d = (np.mean(x) - np.mean(y)) / s_pooled if s_pooled and not np.isnan(s_pooled) and s_pooled != 0 else np.nan
    return float(u), float(p), float(d)


def chi_square_report(table: pd.DataFrame) -> Tuple[float, int, float, float]:
    """Return chi2, dof, p, Cramer's V."""
    chi2, p, dof, _ = chi2_contingency(table.values)
    n = table.values.sum()
    r, k = table.shape
    v = np.sqrt(chi2 / (n * (min(r - 1, k - 1)))) if n > 0 and min(r - 1, k - 1) > 0 else np.nan
    return float(chi2), int(dof), float(p), float(v)


# ----------------------------
# Helpers: BERT chunked inference
# ----------------------------

def bert_chunked_predict(
    text: str,
    tokenizer,
    model,
    device: str = "cpu",
    max_length: int = 256,
    stride: int = 64,
) -> BertResult:
    """Chunk long texts with overlap, score each chunk, and aggregate.

    This reduces the long-text truncation bias that often produces overly negative labels
    for long Reddit submissions.
    """
    if not text or not isinstance(text, str):
        return BertResult(label="Negative", confidence=0.0, score=0.0)

    # Tokenize without truncation first to get full ids
    enc = tokenizer(text, add_special_tokens=False, return_attention_mask=False, return_tensors=None)
    input_ids = enc["input_ids"]

    # If short, run once
    if len(input_ids) <= (max_length - 2):
        chunk_ids = [input_ids]
    else:
        chunk_ids = []
        start = 0
        window = max_length - 2
        while start < len(input_ids):
            end = min(start + window, len(input_ids))
            chunk_ids.append(input_ids[start:end])
            if end == len(input_ids):
                break
            start = max(0, end - stride)

    probs = []
    model.eval()
    with torch.no_grad():
        for ids in chunk_ids:
            # Add CLS/SEP
            ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
            attn = [1] * len(ids)
            # Pad
            pad_len = max_length - len(ids)
            if pad_len > 0:
                ids = ids + [tokenizer.pad_token_id] * pad_len
                attn = attn + [0] * pad_len
            input_tensor = torch.tensor([ids], device=device)
            attn_tensor = torch.tensor([attn], device=device)
            out = model(input_ids=input_tensor, attention_mask=attn_tensor)
            logits = out.logits.detach().cpu().numpy().reshape(-1)
            # SST-2 is [NEG, POS]
            exp = np.exp(logits - logits.max())
            p = exp / exp.sum()
            probs.append(p)

    probs = np.vstack(probs)
    mean_prob = probs.mean(axis=0)
    neg_prob, pos_prob = float(mean_prob[0]), float(mean_prob[1])
    label = "Positive" if pos_prob >= neg_prob else "Negative"
    confidence = max(pos_prob, neg_prob)
    score = pos_prob - neg_prob
    return BertResult(label=label, confidence=confidence, score=score)


# ----------------------------
# Amazon analysis (uses existing sentiment/topics in CSV)
# ----------------------------

def run_amazon(amazon_csv: Path, out_dir: Path) -> str:
    ensure_dir(out_dir)
    df = pd.read_csv(amazon_csv)

    # Standardise phase labels
    if "phase" in df.columns:
        df["phase"] = df["phase"].astype(str).str.strip().str.title()

    # --- Table A1: counts brand by phase ---
    t_a1 = df.pivot_table(index="brand", columns="phase", values=df.columns[0], aggfunc="size", fill_value=0).reset_index()
    save_csv(t_a1, out_dir / "Table_A1_counts_brand_by_phase.csv")

    # --- Table A2: review characteristics ---
    # Robustly compute if columns exist
    cols = df.columns
    rating_col = "rating" if "rating" in cols else ("stars" if "stars" in cols else None)
    text_col = "text" if "text" in cols else None
    char_rows = []
    for brand, g in df.groupby("brand"):
        n = len(g)
        mean_len = g[text_col].fillna("").astype(str).str.split().str.len().mean() if text_col else np.nan
        mean_rating = g[rating_col].mean() if rating_col else np.nan
        char_rows.append({"brand": brand, "n": n, "mean_doc_len_words": mean_len, "mean_rating": mean_rating})
    t_a2 = pd.DataFrame(char_rows)
    save_csv(t_a2, out_dir / "Table_A2_review_characteristics.csv")

    # --- Figures A1 & A2 ---
    # Figure A1: volume brand by phase
    if "phase" in df.columns:
        vol = df.groupby(["brand", "phase"]).size().unstack(fill_value=0)
        vol.plot(kind="bar")
        plt.xlabel("Brand")
        plt.ylabel("Count")
        save_fig(out_dir / "Figure_A1_volume_brand_by_phase.png")

    # Figure A2: rating distribution
    if rating_col:
        df.boxplot(column=rating_col, by="brand")
        plt.suptitle("")
        plt.title("Rating distribution by brand")
        plt.xlabel("Brand")
        plt.ylabel("Rating")
        save_fig(out_dir / "Figure_A2_rating_distribution_by_brand.png")

    # --- Figures B1/B2: VADER boxplots ---
    if "vader_compound" in df.columns:
        df.boxplot(column="vader_compound", by="brand")
        plt.suptitle("")
        plt.title("VADER sentiment by brand")
        plt.xlabel("Brand")
        plt.ylabel("VADER compound")
        save_fig(out_dir / "Figure_B1_vader_by_brand_boxplot.png")

        if "phase" in df.columns:
            # brand x phase
            df["group"] = df["brand"].astype(str) + " - " + df["phase"].astype(str)
            df.boxplot(column="vader_compound", by="group", rot=45)
            plt.suptitle("")
            plt.title("VADER sentiment by brand and phase")
            plt.xlabel("Brand - Phase")
            plt.ylabel("VADER compound")
            save_fig(out_dir / "Figure_B2_vader_brand_by_phase_boxplot.png")

    # --- BERT counts and rates by phase ---
    if "bert_label" in df.columns:
        bert = df.copy()
        bert["bert_label"] = bert["bert_label"].astype(str).str.strip().str.title()
        t_c1 = bert.groupby(["brand", "bert_label"]).size().unstack(fill_value=0).reset_index()
        save_csv(t_c1, out_dir / "Table_C1_bert_counts_by_brand.csv")

        t_c2 = bert.assign(is_pos=(bert["bert_label"] == "Positive")).groupby(["brand", "phase"]).agg(
            positive_rate=("is_pos", "mean"),
            n=("is_pos", "size"),
        ).reset_index()
        save_csv(t_c2, out_dir / "Table_C2_bert_positive_rate_by_brand_phase.csv")

        # Figure C1
        t_c1.set_index("brand").plot(kind="bar")
        plt.xlabel("Brand")
        plt.ylabel("Count")
        save_fig(out_dir / "Figure_C1_bert_counts_by_brand.png")

        # Figure C2
        if "phase" in df.columns:
            # simple grouped bar
            pivot = t_c2.pivot(index="brand", columns="phase", values="positive_rate")
            pivot.plot(kind="bar")
            plt.xlabel("Brand")
            plt.ylabel("BERT positive rate")
            save_fig(out_dir / "Figure_C2_bert_positive_rate_brand_by_phase.png")

        # Figure C3 (jitter) if bert_score exists
        if "bert_score" in df.columns:
            x = bert["brand"].map({b: i for i, b in enumerate(sorted(bert["brand"].unique()))}).astype(float)
            jitter = np.random.RandomState(42).normal(scale=0.06, size=len(x))
            plt.scatter(x + jitter, bert["bert_score"].astype(float), alpha=0.3)
            plt.xticks(sorted(set(x)), sorted(bert["brand"].unique()))
            plt.xlabel("Brand")
            plt.ylabel("BERT score")
            save_fig(out_dir / "Figure_C3_bert_jitter_by_brand.png")

        # Table C3: positive vs not-positive by brand
        t_c3 = bert.assign(bert_pos=np.where(bert["bert_label"] == "Positive", "Positive", "Not-Positive")) \
            .groupby(["brand", "bert_pos"]).size().unstack(fill_value=0).reset_index()
        save_csv(t_c3, out_dir / "Table_C3_bert_positive_vs_not_by_brand.csv")

    # --- Topic prevalence ---
    if "topic_id" in df.columns:
        t_d1 = df.groupby(["brand", "topic_id"]).size().unstack(fill_value=0).reset_index()
        save_csv(t_d1, out_dir / "Table_D1_topic_counts_by_brand.csv")
        t_d2 = df.groupby(["brand", "topic_id"]).size().groupby(level=0).apply(lambda s: 100 * s / s.sum()).unstack(fill_value=0).reset_index()
        save_csv(t_d2, out_dir / "Table_D2_topic_percent_by_brand.csv")

        # Figure D1: topic prevalence by brand
        t_d2.set_index("brand").T.plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("% of documents")
        save_fig(out_dir / "Figure_D1_topic_prevalence_by_brand.png")

        # Topic shift by phase
        if "phase" in df.columns:
            t_d3 = df.groupby(["brand", "phase", "topic_id"]).size().reset_index(name="count")
            save_csv(t_d3, out_dir / "Table_D3_topic_counts_by_brand_by_phase.csv")

            for brand in sorted(df["brand"].unique()):
                sub = df[df["brand"] == brand]
                pvt = sub.groupby(["phase", "topic_id"]).size().groupby(level=0).apply(lambda s: 100 * s / s.sum()).unstack(fill_value=0)
                pvt.T.plot(kind="bar")
                plt.xlabel("Topic")
                plt.ylabel("% of documents")
                plt.title(f"Topic shift for {brand}: Early vs Late")
                save_fig(out_dir / f"Figure_D2_topic_shift_{brand}_early_vs_late.png")

    # --- Topic-sentiment ---
    if "vader_compound" in df.columns and "topic_id" in df.columns:
        t_e1 = df.groupby(["brand", "phase", "topic_id"]).agg(mean_vader=("vader_compound", "mean"), n=("vader_compound", "size")).reset_index()
        save_csv(t_e1, out_dir / "Table_E1_vader_by_topic_brand_phase.csv")
        # Figure E1: mean vader by topic & brand
        pivot = df.groupby(["brand", "topic_id"]).vader_compound.mean().unstack()
        pivot.T.plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("Mean VADER")
        save_fig(out_dir / "Figure_E1_mean_vader_by_topic_brand.png")

    if "bert_label" in df.columns and "topic_id" in df.columns:
        tmp = df.copy()
        tmp["bert_label"] = tmp["bert_label"].astype(str).str.title()
        tmp["is_pos"] = (tmp["bert_label"] == "Positive").astype(int)
        t_e2 = tmp.groupby(["brand", "phase", "topic_id"]).agg(pos_rate=("is_pos", "mean"), n=("is_pos", "size")).reset_index()
        save_csv(t_e2, out_dir / "Table_E2_bert_posrate_by_topic_brand_phase.csv")

        pivot = tmp.groupby(["brand", "topic_id"]).is_pos.mean().unstack()
        pivot.T.plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("BERT positive rate")
        save_fig(out_dir / "Figure_E2_bert_positive_rate_by_topic_brand.png")

    # --- Confusion between VADER polarity and BERT label ---
    if "bert_label" in df.columns and "vader_compound" in df.columns:
        tmp = df.copy()
        tmp["bert_label"] = tmp["bert_label"].astype(str).str.title()
        tmp["vader_pol"] = np.where(tmp["vader_compound"] >= 0, "Positive", "Negative")
        conf = pd.crosstab(tmp["vader_pol"], tmp["bert_label"])
        conf.to_csv(out_dir / "Table_F1_vader_vs_bert_confusion.csv")

        plt.imshow(conf.values)
        plt.xticks(range(conf.shape[1]), conf.columns, rotation=45)
        plt.yticks(range(conf.shape[0]), conf.index)
        for (i, j), v in np.ndenumerate(conf.values):
            plt.text(j, i, str(v), ha="center", va="center")
        plt.xlabel("BERT")
        plt.ylabel("VADER polarity")
        save_fig(out_dir / "Figure_F1_vader_vs_bert_confusion_heatmap.png")

    # --- Stats report ---
    lines = []
    lines.append(f"Amazon rows: {len(df)}")
    lines.append(f"Brand counts: {df['brand'].value_counts().to_dict()}")
    if "phase" in df.columns:
        lines.append(f"Phase counts: {df['phase'].value_counts().to_dict()}")

    if "vader_compound" in df.columns:
        # brand comparison
        dove = df[df.brand == "Dove"].vader_compound
        pant = df[df.brand == "Pantene"].vader_compound
        u, p, d = mann_whitney_report(dove, pant)
        lines.append(f"[VADER] Dove vs Pantene: U={u:.2f}, p={p:.6f}, d={d:.3f}")

        if "phase" in df.columns:
            for b in ["Dove", "Pantene"]:
                g = df[df.brand == b]
                if set(g.phase.unique()) >= {"Early", "Late"}:
                    u, p, d = mann_whitney_report(g[g.phase=="Early"].vader_compound, g[g.phase=="Late"].vader_compound)
                    lines.append(f"[VADER] {b} Early vs Late: U={u:.2f}, p={p:.6f}, d={d:.3f}")

    if "bert_label" in df.columns:
        tmp = df.copy()
        tmp["bert_label"] = tmp["bert_label"].astype(str).str.title()
        tmp["is_pos"] = (tmp["bert_label"] == "Positive").astype(int)
        table = pd.crosstab(tmp["brand"], tmp["is_pos"])
        chi2, dof, p, v = chi_square_report(table)
        lines.append(f"[BERT] Positive vs Not-Positive by Brand: chi2={chi2:.2f}, dof={dof}, p={p:.6f}, V={v:.3f}")

    if "topic_id" in df.columns:
        table = pd.crosstab(df["topic_id"], df["brand"])
        chi2, dof, p, v = chi_square_report(table)
        lines.append(f"[Topics] Topic x Brand: chi2={chi2:.2f}, dof={dof}, p={p:.6f}, V={v:.3f}")

        if "phase" in df.columns:
            for b in ["Dove", "Pantene"]:
                sub = df[df.brand == b]
                tab = pd.crosstab(sub["topic_id"], sub["phase"])
                chi2, dof, p, v = chi_square_report(tab)
                lines.append(f"[Topics] {b} Topic x Phase: chi2={chi2:.2f}, dof={dof}, p={p:.6f}, V={v:.3f}")

    report = "\n".join(lines) + "\n"
    (out_dir / "stats_report_amazon.txt").write_text(report, encoding="utf-8")
    return report


# ----------------------------
# Reddit analysis (optionally recompute BERT with chunking)
# ----------------------------

def run_reddit(
    reddit_csv: Path,
    reddit_raw: Path,
    out_dir: Path,
    recompute_bert: bool,
    model_name: str,
    max_length: int,
    stride: int,
) -> str:
    ensure_dir(out_dir)

    df = pd.read_csv(reddit_csv)
    raw = pd.read_csv(reddit_raw)

    # Standardise phase
    if "phase" in df.columns:
        df["phase"] = df["phase"].astype(str).str.strip().str.title()

    # Merge raw text if needed
    # Use URL as stable key
    raw_key = raw[["url", "title", "text"]].copy()
    merged = df.merge(raw_key, on="url", how="left", suffixes=("", "_raw"))
    # If processed already has title/text, prefer raw if present
    merged["title"] = merged["title_raw"].fillna(merged.get("title"))
    merged["text"] = merged["text_raw"].fillna(merged.get("text"))
    merged.drop(columns=[c for c in merged.columns if c.endswith("_raw")], inplace=True, errors="ignore")

    # Ensure VADER exists; compute if missing
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()
    if "vader_compound" not in merged.columns:
        merged["vader_compound"] = (merged["title"].fillna("") + "\n" + merged["text"].fillna("")).map(lambda t: sia.polarity_scores(t)["compound"])

    # Recompute BERT with chunking to fix Reddit long-text truncation
    if recompute_bert:
        if AutoTokenizer is None or AutoModelForSequenceClassification is None or torch is None:
            raise RuntimeError("transformers/torch not available. Install with: pip install transformers torch")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

        texts = (merged["title"].fillna("") + "\n" + merged["text"].fillna("")).astype(str).tolist()
        labels, confs, scores = [], [], []
        for t in texts:
            r = bert_chunked_predict(t, tokenizer, model, device=device, max_length=max_length, stride=stride)
            labels.append(r.label)
            confs.append(r.confidence)
            scores.append(r.score)
        merged["bert_label"] = labels
        merged["bert_confidence"] = confs
        merged["bert_score"] = scores

    # Save updated processed reddit dataset
    save_csv(merged, out_dir / "reddit_with_chunked_bert.csv")

    # --- Table 1: counts brand by phase ---
    t1 = merged.pivot_table(index="brand", columns="phase", values=merged.columns[0], aggfunc="size", fill_value=0).reset_index()
    save_csv(t1, out_dir / "Table1_counts_brand_by_phase_reddit.csv")

    # Figure 1
    vol = merged.groupby(["brand", "phase"]).size().unstack(fill_value=0)
    vol.plot(kind="bar")
    plt.xlabel("Brand")
    plt.ylabel("Count")
    save_fig(out_dir / "Figure1_volume_brand_by_phase_reddit.png")

    # Figure 2: VADER by brand
    merged.boxplot(column="vader_compound", by="brand")
    plt.suptitle("")
    plt.title("VADER sentiment by brand (Reddit)")
    plt.xlabel("Brand")
    plt.ylabel("VADER compound")
    save_fig(out_dir / "Figure2_vader_by_brand_reddit.png")

    # Figure 3: VADER by brand x phase
    merged["group"] = merged["brand"].astype(str) + " - " + merged["phase"].astype(str)
    merged.boxplot(column="vader_compound", by="group", rot=45)
    plt.suptitle("")
    plt.title("VADER sentiment by brand and phase (Reddit)")
    plt.xlabel("Brand - Phase")
    plt.ylabel("VADER compound")
    save_fig(out_dir / "Figure3_vader_brand_by_phase_reddit.png")

    # Figure 4: BERT by brand (score distribution)
    if "bert_score" in merged.columns:
        merged.boxplot(column="bert_score", by="brand")
        plt.suptitle("")
        plt.title("BERT score by brand (Reddit)")
        plt.xlabel("Brand")
        plt.ylabel("BERT score")
        save_fig(out_dir / "Figure4_bert_by_brand_reddit.png")

    # Figure 5: scatter VADER vs BERT
    if "bert_score" in merged.columns:
        plt.scatter(merged["vader_compound"].astype(float), merged["bert_score"].astype(float), alpha=0.25)
        plt.xlabel("VADER compound")
        plt.ylabel("BERT score")
        save_fig(out_dir / "Figure5_vader_vs_bert_scatter_reddit.png")

    # Confusion matrix (VADER polarity vs BERT label)
    if "bert_label" in merged.columns:
        tmp = merged.copy()
        tmp["bert_label"] = tmp["bert_label"].astype(str).str.title()
        tmp["vader_pol"] = np.where(tmp["vader_compound"] >= 0, "Positive", "Negative")
        conf = pd.crosstab(tmp["vader_pol"], tmp["bert_label"])
        conf.to_csv(out_dir / "Table_vader_vs_bert_confusion_reddit.csv")

        plt.imshow(conf.values)
        plt.xticks(range(conf.shape[1]), conf.columns, rotation=45)
        plt.yticks(range(conf.shape[0]), conf.index)
        for (i, j), v in np.ndenumerate(conf.values):
            plt.text(j, i, str(v), ha="center", va="center")
        plt.xlabel("BERT")
        plt.ylabel("VADER polarity")
        save_fig(out_dir / "Figure10_vader_vs_bert_confusion_heatmap_reddit.png")

    # Topic prevalence by brand
    if "topic_id" in merged.columns:
        t_counts = merged.groupby(["brand", "topic_id"]).size().unstack(fill_value=0).reset_index()
        save_csv(t_counts, out_dir / "Table_topic_counts_by_brand_reddit.csv")
        t_pct = merged.groupby(["brand", "topic_id"]).size().groupby(level=0).apply(lambda s: 100 * s / s.sum()).unstack(fill_value=0).reset_index()
        save_csv(t_pct, out_dir / "Table_topic_percent_by_brand_reddit.csv")

        t_pct.set_index("brand").T.plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("% of documents")
        save_fig(out_dir / "Figure6_topic_prevalence_by_brand_reddit.png")

        # Topic shift by phase per brand
        for brand in sorted(merged["brand"].unique()):
            sub = merged[merged.brand == brand]
            pvt = sub.groupby(["phase", "topic_id"]).size().groupby(level=0).apply(lambda s: 100 * s / s.sum()).unstack(fill_value=0)
            pvt.T.plot(kind="bar")
            plt.xlabel("Topic")
            plt.ylabel("% of documents")
            plt.title(f"Topic shift for {brand} (Reddit): Early vs Late")
            save_fig(out_dir / f"Figure7_topic_shift_{brand}_reddit.png")

    # Topic–sentiment (VADER)
    if "topic_id" in merged.columns:
        t_v = merged.groupby(["brand", "topic_id"]).agg(mean_vader=("vader_compound", "mean"), n=("vader_compound", "size")).reset_index()
        save_csv(t_v, out_dir / "Table_topic_sentiment_vader_reddit.csv")
        pivot = merged.groupby(["brand", "topic_id"]).vader_compound.mean().unstack()
        pivot.T.plot(kind="bar")
        plt.xlabel("Topic")
        plt.ylabel("Mean VADER")
        save_fig(out_dir / "Figure8_mean_vader_by_topic_brand_reddit.png")

        # Topic–sentiment (BERT)
        if "bert_score" in merged.columns:
            t_b = merged.groupby(["brand", "topic_id"]).agg(mean_bert=("bert_score", "mean"), n=("bert_score", "size")).reset_index()
            save_csv(t_b, out_dir / "Table_topic_sentiment_bert_reddit.csv")
            pivot = merged.groupby(["brand", "topic_id"]).bert_score.mean().unstack()
            pivot.T.plot(kind="bar")
            plt.xlabel("Topic")
            plt.ylabel("Mean BERT score")
            save_fig(out_dir / "Figure9_mean_bert_by_topic_brand_reddit.png")

    # Stats report
    lines = []
    lines.append(f"User-Agent: MScDissertationBot/0.1")
    lines.append(f"Posts extracted: {len(raw)}")
    lines.append(f"Comments extracted: 0")
    lines.append(f"Final rows: {len(merged)}")
    lines.append(f"Brand counts: {merged['brand'].value_counts().to_dict()}")
    lines.append(f"Phase counts: {merged['phase'].value_counts().to_dict()}")
    if "subreddit" in merged.columns:
        lines.append(f"Top subreddits: {merged['subreddit'].value_counts().head(8).to_dict()}")

    # VADER tests
    dove = merged[merged.brand == "Dove"].vader_compound
    pant = merged[merged.brand == "Pantene"].vader_compound
    u, p, d = mann_whitney_report(dove, pant)
    lines.append(f"\n[VADER] Dove vs Pantene: U={u:.2f}, p={p:.6f}, d={d:.3f}")

    for b in ["Dove", "Pantene"]:
        g = merged[merged.brand == b]
        u, p, d = mann_whitney_report(g[g.phase=="Early"].vader_compound, g[g.phase=="Late"].vader_compound)
        lines.append(f"[VADER] {b} Early vs Late: U={u:.2f}, p={p:.6f}, d={d:.3f}")

    # Robustness VADER vs BERT
    if "bert_score" in merged.columns:
        x = merged["vader_compound"].astype(float).values
        y = merged["bert_score"].astype(float).values
        r, rp = pearsonr(x, y)
        rho, rhop = spearmanr(x, y)
        lines.append(f"\n[Robustness] Pearson r={r:.3f}, p={rp:.6f}")
        lines.append(f"[Robustness] Spearman rho={rho:.3f}, p={rhop:.6f}")

    # Topic x Brand
    if "topic_id" in merged.columns:
        tab = pd.crosstab(merged["topic_id"], merged["brand"])
        chi2, dof, p, v = chi_square_report(tab)
        lines.append(f"\n[Topics] Topic x Brand: chi2={chi2:.2f}, dof={dof}, p={p:.6f}, V={v:.3f}")

    report = "\n".join(lines) + "\n"
    (out_dir / "stats_report_reddit_chunked_bert.txt").write_text(report, encoding="utf-8")
    return report


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amazon_csv", type=Path, required=True)
    parser.add_argument("--reddit_csv", type=Path, required=True)
    parser.add_argument("--reddit_raw", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, required=True)

    parser.add_argument("--recompute_reddit_bert", action="store_true",
                        help="Recompute Reddit BERT with chunking (fix long-text bias). Requires transformers model availability.")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME_DEFAULT)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)

    args = parser.parse_args()

    out_amz = args.out_root / "amazon"
    out_red = args.out_root / "reddit"
    ensure_dir(out_amz)
    ensure_dir(out_red)

    print("Running Amazon pipeline...")
    amz_report = run_amazon(args.amazon_csv, out_amz)
    print(amz_report)

    print("Running Reddit pipeline...")
    red_report = run_reddit(
        reddit_csv=args.reddit_csv,
        reddit_raw=args.reddit_raw,
        out_dir=out_red,
        recompute_bert=args.recompute_reddit_bert,
        model_name=args.model_name,
        max_length=args.max_length,
        stride=args.stride,
    )
    print(red_report)


if __name__ == "__main__":
    main()
