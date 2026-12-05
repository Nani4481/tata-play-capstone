import os
import re
import chromadb
from chromadb.utils import embedding_functions
import numpy as np
import pandas as pd
import mock_llm
from llm_client import call_llm

FALLBACK_ANSWER = "I don't have enough information to answer that."
GROUNDED_SYSTEM = (
    "POLICY ASSISTANT. Answer the question using only the context below. "
    "If the context does not contain the answer, say I don't have enough information to answer that."
)
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def resolve_path(filename):
    """Find a CSV file inside data/raw or the current directory."""
    for folder in [os.path.join("data", "raw"), "."]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Missing required file: {filename}")


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping windows where start + overlap < len(text)."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_fn():
    """Return SentenceTransformerEmbeddingFunction with ONNXMiniLM_L6_V2 fallback."""
    try:
        fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        return fn, "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
    except Exception:
        fn = embedding_functions.ONNXMiniLM_L6_V2()
        return fn, "ONNXMiniLM_L6_V2"


def build_policy_collection(client, name, embed_fn, size=400, overlap=60):
    """Chunk all policy files in data/policies/ and index them in an in-memory cosine Chroma collection."""
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embed_fn,
    )
    policy_dir = os.path.join("data", "policies")
    ids, docs, metas = [], [], []
    counts_by_file = {}

    for fname in sorted(os.listdir(policy_dir)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(policy_dir, fname), "r", encoding="utf-8") as f:
            raw_text = f.read().strip()
        file_chunks = chunk_text(raw_text, size=size, overlap=overlap)
        counts_by_file[fname] = len(file_chunks)
        for idx, ch in enumerate(file_chunks):
            ids.append(f"{fname}__{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, counts_by_file


def retrieve(collection, query, k=3):
    """Query a cosine ChromaDB collection and return source, similarity (1 - distance), and text."""
    res = collection.query(query_texts=[query], n_results=k)
    items = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        items.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return items


def keyword_baseline_top1(question):
    """Rank policy files by shared non-stopword count with alphabetical tie-breaking."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    policy_dir = os.path.join("data", "policies")
    best_file = None
    best_overlap = -1
    for fname in sorted(os.listdir(policy_dir)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(policy_dir, fname), "r", encoding="utf-8") as f:
            p_words = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def answer_question(collection, question, threshold):
    """Return grounded answer using top-3 retrieved chunks, or FALLBACK_ANSWER below threshold."""
    hits = retrieve(collection, question, k=3)
    if not hits or hits[0]["similarity"] < threshold:
        return FALLBACK_ANSWER, [h["source"] for h in hits]

    context_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user_prompt = f"CONTEXT:\n{context_blocks}\nQUESTION:\n{question}"
    reply = call_llm([
        {"role": "system", "content": GROUNDED_SYSTEM},
        {"role": "user", "content": user_prompt},
    ])
    return reply.strip(), [h["source"] for h in hits]


def fact_matches(expected_fact, generated_answer):
    """Check whether expected_fact appears in generated_answer ignoring line breaks and extra spaces."""
    norm_fact = " ".join(str(expected_fact).lower().split())
    norm_ans = " ".join(str(generated_answer).lower().split())
    return norm_fact in norm_ans


def main():
    """Run full policy chunking, retrieval evaluation, grounded/ungrounded QA, and chunk-size comparison."""
    eval_df = pd.read_csv(resolve_path("policy_eval.csv"), keep_default_na=False)
    embed_fn, embed_name = get_embedding_fn()
    print("Embedding function used:", embed_name)

    client = chromadb.Client()
    col_400, counts_400 = build_policy_collection(client, "policies_400_60", embed_fn, size=400, overlap=60)
    print(f"Chunks (400, 60): total={sum(counts_400.values())} -> {counts_400}")

    ans_df = eval_df[eval_df["expected_file"].str.strip() != ""].copy()
    unans_df = eval_df[eval_df["expected_file"].str.strip() == ""].copy()

    ans_top1_sims = []
    unans_top1_sims = []
    top3_hits = 0
    top1_hits = 0
    kw_top1_hits = 0

    for _, row in ans_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"].strip()
        hits = retrieve(col_400, q, k=3)
        ans_top1_sims.append(hits[0]["similarity"])
        if hits[0]["source"] == exp_file:
            top1_hits += 1
        if any(h["source"] == exp_file for h in hits):
            top3_hits += 1
        if keyword_baseline_top1(q) == exp_file:
            kw_top1_hits += 1

    for _, row in unans_df.iterrows():
        hits = retrieve(col_400, row["question"], k=3)
        unans_top1_sims.append(hits[0]["similarity"])

    min_ans = min(ans_top1_sims)
    max_ans = max(ans_top1_sims)
    max_unans = max(unans_top1_sims)
    threshold = round((min_ans + max_unans) / 2.0, 3)
    margin = min_ans - max_unans

    print(f"Answerable top-3 file accuracy: {top3_hits}/{len(ans_df)}, top-1 file accuracy: {top1_hits}/{len(ans_df)}")
    print(f"Answerable top-1 sim: {min_ans:.3f} to {max_ans:.3f} (mean {np.mean(ans_top1_sims):.3f})")
    print("Unanswerable top-1 sims:", [round(s, 3) for s in unans_top1_sims])
    print(f"Keyword baseline top-1 correct: {kw_top1_hits}/{len(ans_df)}")
    print(f"Threshold={threshold:.3f}, margin={margin:.3f}")

    mock_llm.reset()
    rows_out = []
    grounded_fact_hits = 0
    unans_fallback_hits = 0

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"].strip()
        exp_fact = row["expected_fact"].strip()
        hits = retrieve(col_400, q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = round(hits[0]["similarity"], 4)
        hit3 = bool(exp_file and any(h["source"] == exp_file for h in hits))

        g_ans, _ = answer_question(col_400, q, threshold)
        u_ans = call_llm([
            {"role": "system", "content": UNGROUNDED_SYSTEM},
            {"role": "user", "content": q},
        ]).strip()

        if exp_file:
            if fact_matches(exp_fact, g_ans):
                grounded_fact_hits += 1
        else:
            if g_ans == FALLBACK_ANSWER:
                unans_fallback_hits += 1

        rows_out.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": top1_src,
            "top1_similarity": top1_sim,
            "hit_at_3": hit3,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows_out).to_csv(os.path.join("outputs", "rag_eval.csv"), index=False)
    print(f"Grounded facts present: {grounded_fact_hits}/{len(ans_df)} | Unanswerable fallback: {unans_fallback_hits}/{len(unans_df)}")

    col_200, counts_200 = build_policy_collection(client, "policies_200_30", embed_fn, size=200, overlap=30)
    mock_llm.reset()
    top3_fact_200 = 0
    grounded_fact_200 = 0

    for _, row in ans_df.iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"].strip()
        hits = retrieve(col_200, q, k=3)
        if any(fact_matches(exp_fact, h["text"]) for h in hits):
            top3_fact_200 += 1
        g_ans_200, _ = answer_question(col_200, q, threshold)
        if fact_matches(exp_fact, g_ans_200):
            grounded_fact_200 += 1

    print(
        f"Chunks (200, 30): total={sum(counts_200.values())} | "
        f"fact in top-3={top3_fact_200}/{len(ans_df)} | grounded fact={grounded_fact_200}/{len(ans_df)}"
    )


if __name__ == "__main__":
    main()