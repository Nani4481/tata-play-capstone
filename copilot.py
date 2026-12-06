import json
import os
from typing import Literal
import chromadb
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError
import mock_llm
from features import FEATURE_COLS, build_feature_frame
from llm_client import call_llm
from policy_rag import build_policy_collection, get_embedding_fn, retrieve

DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def lc_messages_to_api(prompt_value):
    """Convert a LangChain PromptValue into OpenAI-style role/content dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map.get(m.type, m.type), "content": m.content} for m in prompt_value.to_messages()]


def derive_risk_band(prob):
    """Assign High (>=0.40), Medium (>=0.20), or Low churn risk band."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def check_offer_rule(risk_band, tenure_months, failed_6m, action):
    """Verify that the brief's recommended_action obeys the retention offer policy rule."""
    low_action = action.lower()
    if risk_band == "High":
        if failed_6m >= 3:
            return "auto-renew setup call" in low_action and "7 day grace extension" in low_action
        if tenure_months >= 12:
            return "loyalty discount of 15 percent" in low_action
        return "free add-on pack for 2 months" in low_action
    return "no retention offer applies" in low_action


def build_brief(subscriber_id, model_artifact, priority_map, segment_map, collection, parser, prompt_template, valid_policy_files):
    """Build, validate, and consistency-check one RetentionBrief for subscriber_id."""
    feat_df = build_feature_frame(DB_PATH, subscriber_ids=[subscriber_id])
    X_row = feat_df[FEATURE_COLS].where(pd.notna(feat_df[FEATURE_COLS]), np.nan).copy()
    X_row["recency_days"] = X_row["recency_days"].replace(999, np.nan)

    pipe = model_artifact.get("pipeline")
    if pipe is not None:
        recomputed_prob = float(pipe.predict_proba(X_row)[0, 1])
    else:
        X_proc = model_artifact["preprocessor"].transform(X_row)
        recomputed_prob = float(model_artifact["model"].predict_proba(X_proc)[0, 1])

    prob_key = "churn_probability" if "churn_probability" in next(iter(priority_map.values()), {}) else "churn_prob"
    stored_prob = float(priority_map[subscriber_id][prob_key])
    assert np.isclose(recomputed_prob, stored_prob, atol=1e-4), (
        f"Probability mismatch for {subscriber_id}: {recomputed_prob:.6f} vs {stored_prob:.6f}"
    )

    risk_band = derive_risk_band(stored_prob)
    tenure_months = int(feat_df.loc[0, "tenure_months"])
    n_failed = int(feat_df.loc[0, "n_failed_6m"])
    segment_name = str(segment_map[subscriber_id])

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    chunks = retrieve(collection, query, k=3)
    policy_ctx = "\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)

    facts_block = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}"
    )

    messages = lc_messages_to_api(
        prompt_template.invoke({"facts": facts_block, "policy_context": policy_ctx})
    )

    brief = None
    for attempt in range(1, 4):
        raw_reply = call_llm(messages)
        try:
            brief = parser.invoke(raw_reply)
            break
        except (OutputParserException, ValidationError) as exc:
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief is None:
        raise RuntimeError(f"Failed to parse valid RetentionBrief for {subscriber_id}")

    assert brief.subscriber_id == subscriber_id
    assert brief.risk_band == risk_band
    assert brief.policy_source in valid_policy_files
    assert check_offer_rule(risk_band, tenure_months, n_failed, brief.recommended_action)

    facts_dict = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(stored_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment_name": segment_name,
    }
    return facts_dict, brief


def main():
    """Generate and validate retention briefs for all 15 priority subscribers."""
    priority_df = pd.read_csv(PRIORITY_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)
    model_artifact = joblib.load(MODEL_PATH)

    priority_map = priority_df.set_index("subscriber_id").to_dict(orient="index")
    seg_col = "segment_name" if "segment_name" in segments_df.columns else "segment"
    segment_map = dict(zip(segments_df["subscriber_id"], segments_df[seg_col]))

    embed_fn, _ = get_embedding_fn()
    client = chromadb.Client()
    collection, _ = build_policy_collection(client, "copilot_policies", embed_fn, size=400, overlap=60)
    valid_policy_files = set(os.listdir(os.path.join("data", "policies")))

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n{format_instructions}",
        ),
        ("human", "FACTS:\n{facts}\n\nPOLICY CONTEXT:\n{policy_context}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "retention_briefs.jsonl")

    band_counts = {}
    action_counts = {}

    with open(out_path, "w", encoding="utf-8") as f:
        for sid in priority_df["subscriber_id"]:
            facts, brief = build_brief(
                sid,
                model_artifact,
                priority_map,
                segment_map,
                collection,
                parser,
                prompt_template,
                valid_policy_files,
            )
            band_counts[brief.risk_band] = band_counts.get(brief.risk_band, 0) + 1
            action_counts[brief.recommended_action] = action_counts.get(brief.recommended_action, 0) + 1
            record_line = {"facts": facts, "brief": json.loads(brief.model_dump_json())}
            f.write(json.dumps(record_line) + "\n")

    print(f"Valid briefs written: {len(priority_df)}")
    print("Counts per risk_band:", band_counts)
    print("Counts per recommended_action:", action_counts)


if __name__ == "__main__":
    main()