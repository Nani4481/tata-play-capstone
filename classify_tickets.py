import os
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import mock_llm
from llm_client import call_llm

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}

WEAK_SYSTEM = "TICKET CLASSIFIER. Classify the ticket."

STRONG_ZERO_SHOT_SYSTEM = (
    "TICKET CLASSIFIER. You are a Tata Play customer support specialist. "
    "Classify the customer ticket into exactly one of the four allowed labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label and do not create new labels."
)


def resolve_path(filename):
    """Find a CSV file inside data/raw or the current directory."""
    for folder in [os.path.join("data", "raw"), "."]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Missing required file: {filename}")


def lc_messages_to_api(prompt_value):
    """Convert a LangChain PromptValue into OpenAI-style role/content dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = []
    for msg in prompt_value.to_messages():
        messages.append({"role": role_map.get(msg.type, msg.type), "content": msg.content})
    return messages


def invoke_classifier(prompt_value):
    """Bridge function for LangChain pipe operator that calls call_llm."""
    return call_llm(lc_messages_to_api(prompt_value))


def build_few_shot_system(examples_df):
    """Build the few-shot system prompt using the 13 examples from few_shot_examples.csv."""
    blocks = [STRONG_ZERO_SHOT_SYSTEM, ""]
    for _, row in examples_df.iterrows():
        blocks.append(f"Ticket: {row['text']}\nLabel: {row['label']}")
    return "\n".join(blocks)


def run_prompt_eval(chain, readable_df):
    """Run a LangChain classification chain across all 146 readable tickets."""
    mock_llm.reset()
    preds = []
    valid_count = 0
    correct_count = 0
    for _, row in readable_df.iterrows():
        pred = chain.invoke({"ticket": row["text"]}).strip()
        preds.append(pred)
        if pred in VALID_LABELS:
            valid_count += 1
            if pred == row["true_category"].strip():
                correct_count += 1
    recovered_429 = mock_llm._state["calls"] - len(readable_df)
    return preds, valid_count, correct_count, recovered_429


def main():
    """Evaluate weak, zero-shot, and few-shot LangChain classifiers and write outputs/ticket_classification.csv."""
    tickets_df = pd.read_csv(resolve_path("tickets.csv"), keep_default_na=False)
    examples_df = pd.read_csv(resolve_path("few_shot_examples.csv"), keep_default_na=False)
    readable_df = tickets_df[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)

    few_shot_system = build_few_shot_system(examples_df)

    prompt_configs = [
        ("Weak", WEAK_SYSTEM),
        ("Zero-shot", STRONG_ZERO_SHOT_SYSTEM),
        ("Few-shot", few_shot_system),
    ]

    outputs_by_name = {}
    for name, system_text in prompt_configs:
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_text),
            ("human", "{ticket}"),
        ])
        chain = prompt | invoke_classifier | StrOutputParser()
        preds, valid_n, correct_n, rec_429 = run_prompt_eval(chain, readable_df)
        outputs_by_name[name] = preds
        acc_str = f"{correct_n} ({correct_n / len(readable_df) * 100:.2f}%)" if valid_n == len(readable_df) else "n/a"
        print(f"{name}: valid={valid_n} of {len(readable_df)}, correct={acc_str}, recovered_429={rec_429}")

    os.makedirs("outputs", exist_ok=True)
    out_df = pd.DataFrame({
        "ticket_id": readable_df["ticket_id"],
        "true_category": readable_df["true_category"],
        "zero_shot": outputs_by_name["Zero-shot"],
        "few_shot": outputs_by_name["Few-shot"],
    })
    out_df.to_csv(os.path.join("outputs", "ticket_classification.csv"), index=False)

    mistakes = out_df[out_df["true_category"] != out_df["few_shot"]].copy()
    mistakes["text"] = readable_df.loc[mistakes.index, "text"]
    print("\nFew-shot errors (4 tickets):")
    print(mistakes[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))


if __name__ == "__main__":
    main()