import json
import os
import sys
import uuid
from typing import Any, Dict, List

from dotenv import load_dotenv

# Ensure the project root (which contains the `mem0` package) is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mem0 import Memory


load_dotenv()


def load_locomo_dataset(path: str) -> List[Dict[str, Any]]:
    """Load the LoCoMo dataset from the given path."""
    with open(path, "r") as f:
        return json.load(f)


def conversation_to_turns(conversation: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Convert a LoCoMo conversation entry into a flat list of turns in the
    `{ "user": "..."} / {"assistant": "..."}` format.

    We follow the same speaker mapping used in `MemoryADD.process_conversation`:
    - speaker_a -> user
    - speaker_b -> assistant
    """
    speaker_a = conversation["speaker_a"]
    speaker_b = conversation["speaker_b"]

    turns: List[Dict[str, str]] = []

    # Each non-meta key is a session with a corresponding *_date_time entry.
    for key, chats in conversation.items():
        if key in ["speaker_a", "speaker_b"]:
            continue
        if "date" in key or "timestamp" in key:
            continue

        # `chats` is a list of {"speaker": ..., "text": ...}
        for chat in chats:
            speaker = chat["speaker"]
            text = chat["text"]

            if speaker == speaker_a:
                turns.append({"user": text})
            elif speaker == speaker_b:
                turns.append({"assistant": text})
            else:
                # Unknown speaker – skip to avoid corrupting the format
                continue

    return turns


def build_mem0_messages_from_turns(turns: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Convert our `turns` representation into the message format expected by `Memory._extract_facts`:
    `[{"role": "user" | "assistant", "content": "..."}]`
    """
    messages: List[Dict[str, Any]] = []
    for turn in turns:
        if "user" in turn:
            messages.append({"role": "user", "content": turn["user"]})
        elif "assistant" in turn:
            messages.append({"role": "assistant", "content": turn["assistant"]})
    return messages


def extract_memories_for_conversation(memory: Memory, turns: List[Dict[str, str]], user_id: str) -> List[str]:
    """
    Run Mem0's memory extraction up to the `_extract_facts` step and return the
    list of extracted memories (facts) for a single conversation.
    """
    messages = build_mem0_messages_from_turns(turns)
    # Metadata only needs to carry the user_id for scoping purposes
    metadata = {"user_id": user_id}
    # NOTE: `_extract_facts` is an internal helper we refactored; this call does
    # not write anything to the vector store – it only performs extraction.
    facts = memory._extract_facts(messages, metadata)  # type: ignore[attr-defined]
    if not facts:
        return []
    # Ensure everything is a string
    return [str(f) for f in facts]


def main():
    dataset_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "locomo10.json")
    output_path = os.path.join(os.path.dirname(__file__), "..", "results", "locomo_mem0_extractions_first20.json")

    data = load_locomo_dataset(dataset_path)

    # Initialise a single Memory instance that we reuse across conversations.
    mem = Memory()

    conversations_payload: List[Dict[str, Any]] = []

    # Only process the first 20 conversations
    for idx, item in enumerate(data[:20]):
        conversation = item["conversation"]

        turns = conversation_to_turns(conversation)

        # Use a stable synthetic id and title so you can track conversations later.
        conv_id = str(uuid.uuid4())
        title = f"locomo_conversation_{idx}"

        # LoCoMo has various timestamps per session; for now we keep simple numeric placeholders.
        create_time = idx  # you can replace with a real timestamp if needed
        update_time = idx

        user_id = f"locomo_user_{idx}"
        memories = extract_memories_for_conversation(mem, turns, user_id)

        conversations_payload.append(
            {
                "id": conv_id,
                "title": title,
                "create_time": create_time,
                "update_time": update_time,
                "turns": turns,
                "memories": memories,
            }
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"conversations": conversations_payload}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()


