from __future__ import annotations

from mem0 import MemoryClient

from app.config import config


_mem_client: MemoryClient | None = None


def get_mem_client() -> MemoryClient:
    global _mem_client
    if _mem_client is None:
        _mem_client = MemoryClient(api_key=config.mem0_api_key)
    return _mem_client


def save_turn(session_id: str, user_query: str, assistant_response: str) -> None:
    """Store a conversation turn in Mem0 under the given session_id."""
    try:
        messages = [
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": assistant_response},
        ]
        get_mem_client().add(messages, user_id=session_id)
    except Exception as e:
        print(f"[Mem0] save_turn failed: {e}")


def retrieve_context(session_id: str, query: str) -> str:
    """Search Mem0 for relevant past memories and return as a context string."""
    try:
        client = get_mem_client()
        results = client.search(query, filters={"user_id": session_id}, limit=5)
        memory_list = results.get("results", results) if isinstance(results, dict) else results
        if not memory_list:
            return ""
        memory_lines = [f"- {m['memory']}" for m in memory_list if "memory" in m]
        if not memory_lines:
            return ""
        return "Relevant context from past conversation:\n" + "\n".join(memory_lines)
    except Exception as e:
        print(f"[Mem0] retrieve_context failed: {e}")
        return ""
