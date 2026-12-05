import json
import os
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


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
    return [{"role": role_map.get(m.type, m.type), "content": m.content} for m in prompt_value.to_messages()]


def demo_pydantic_validation():
    """Demonstrate coercion and ValidationError reporting on three hand-made inputs."""
    valid_rec = TicketRecord(subscriber_id="TP00010", category="billing", urgency="3", wants_refund=False)
    print("Coerced urgency='3':", valid_rec.urgency, type(valid_rec.urgency))

    for bad_input in [
        {"subscriber_id": "TP00010", "category": "billing", "urgency": 9, "wants_refund": False},
        {"subscriber_id": "TP00010", "category": "refund", "urgency": 3, "wants_refund": True},
    ]:
        try:
            TicketRecord(**bad_input)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"ValidationError -> field={err['loc'][0]}, error_type={err['type']}")


def main():
    """Run LangChain PydanticOutputParser extraction with retries on all 150 tickets."""
    demo_pydantic_validation()

    tickets_df = pd.read_csv(resolve_path("tickets.csv"), keep_default_na=False)
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    base_prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract ticket fields as JSON.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    first_try_ok = 0
    retry_ok = 0
    manual_review = 0
    non_json_failures = 0
    schema_failures = 0
    urgency_7_count = 0
    bad_cat_count = 0
    refund_true_count = 0
    null_sub_count = 0

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "ticket_extractions.jsonl")

    with open(out_path, "w", encoding="utf-8") as out_file:
        for _, row in tickets_df.iterrows():
            tid = row["ticket_id"]
            ticket_text = row["text"]
            messages = lc_messages_to_api(base_prompt.invoke({"ticket_text": ticket_text}))

            status = "manual_review"
            parsed_record = None
            attempts = 0

            for attempt in range(1, 4):
                attempts = attempt
                raw_reply = call_llm(messages)
                try:
                    parsed_record = parser.invoke(raw_reply)
                    status = "valid"
                    break
                except (OutputParserException, ValidationError) as exc:
                    if attempt == 1:
                        stripped = raw_reply.strip()
                        if stripped.startswith("{") and stripped.endswith("}"):
                            schema_failures += 1
                            if '"urgency": 7' in stripped:
                                urgency_7_count += 1
                            if '"category": "Billing Issue"' in stripped:
                                bad_cat_count += 1
                        else:
                            non_json_failures += 1
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

            if status == "valid" and parsed_record is not None:
                if attempts == 1:
                    first_try_ok += 1
                else:
                    retry_ok += 1
                if parsed_record.wants_refund:
                    refund_true_count += 1
                if parsed_record.subscriber_id is None:
                    null_sub_count += 1
                line_obj = {
                    "ticket_id": tid,
                    "status": "valid",
                    "attempts": attempts,
                    "record": json.loads(parsed_record.model_dump_json()),
                }
            else:
                manual_review += 1
                line_obj = {
                    "ticket_id": tid,
                    "status": "manual_review",
                    "attempts": attempts,
                    "record": None,
                }

            out_file.write(json.dumps(line_obj) + "\n")

    total_calls = mock_llm._state["calls"]
    total_attempts = first_try_ok + retry_ok * 2 + manual_review * 3
    recovered_429 = total_calls - total_attempts

    print(f"\nExtraction outcomes: first_try={first_try_ok}, after_retry={retry_ok}, manual_review={manual_review}")
    print(
        f"First-attempt failures={non_json_failures + schema_failures} "
        f"(non_json={non_json_failures}, schema={schema_failures} [urgency_7={urgency_7_count}, bad_category={bad_cat_count}])"
    )
    print(f"Recovered 429s={recovered_429}, total_calls={total_calls}")
    print(f"Valid records summary: wants_refund=True -> {refund_true_count}, subscriber_id=None -> {null_sub_count}")


if __name__ == "__main__":
    main()