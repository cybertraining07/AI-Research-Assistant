
import json
from pathlib import Path

HISTORY_PATH = Path("data/chat_history.json")


def load_chat_history() -> list[dict]:
    """Load saved conversations from JSON storage."""
    if not HISTORY_PATH.exists():
        return []

    try:
        with HISTORY_PATH.open("r", encoding="utf-8") as file:
            history = json.load(file)

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Chat history file contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(history, list):
        raise RuntimeError("Chat history must contain a JSON list.")

    return history


def save_chat_history(history: list[dict]) -> None:
    """Save conversations to JSON storage."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = HISTORY_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=4)

    temporary_path.replace(HISTORY_PATH)


def clear_chat_history() -> None:
    """Remove all saved conversations."""
    save_chat_history([])
