"""Optional user accounts and saved chat history (Supabase Auth + Postgres).

The app works without this: when SUPABASE_URL / SUPABASE_KEY are not set, nothing is saved.
Each signed-in user only reads and writes their own rows (row-level security, see
report/supabase_schema.sql). The key is the project's public "anon" key, kept in the
Streamlit secrets.
"""
from __future__ import annotations

import uuid


def _plain(v):
    """numpy / pandas scalars -> plain Python, so the row can be stored as JSON."""
    if hasattr(v, "item"):
        return v.item()
    return v


def slim_sources(sources: list[dict]) -> list[dict]:
    keep = ("document", "section", "page", "chunk_text", "score")
    return [{k: _plain(s.get(k)) for k in keep if k in s} for s in sources]


class Accounts:
    def __init__(self, url: str, key: str):
        from supabase import create_client
        self.client = create_client(url, key)
        self.user = None

    # ------------------------------------------------------------------ auth
    def sign_up(self, email: str, password: str) -> str:
        res = self.client.auth.sign_up({"email": email, "password": password})
        if res.session is None:
            return "Account created. Check your email to confirm it, then sign in."
        self.user = res.user
        return ""

    def sign_in(self, email: str, password: str) -> None:
        res = self.client.auth.sign_in_with_password({"email": email, "password": password})
        self.user = res.user

    def sign_out(self) -> None:
        try:
            self.client.auth.sign_out()
        finally:
            self.user = None

    @property
    def email(self) -> str:
        return self.user.email if self.user else ""

    # --------------------------------------------------------------- history
    def save_turn(self, conversation_id: str, turn: dict) -> None:
        self.client.table("chats").insert({
            "conversation_id": conversation_id,
            "question": turn["q"],
            "answer": turn.get("a") or "",
            "answer_md": turn["md"],
            "sources": slim_sources(turn.get("sources") or []),
        }).execute()

    def conversations(self, limit: int = 30) -> list[dict]:
        """Most recent conversations, each with its first question as the title."""
        rows = (self.client.table("chats").select("conversation_id,question,created_at")
                .order("created_at", desc=False).limit(1000).execute().data)
        convs: dict[str, dict] = {}
        for r in rows:
            c = convs.setdefault(r["conversation_id"], {"id": r["conversation_id"], "title": r["question"],
                                                        "turns": 0})
            c["turns"] += 1
            c["last"] = r["created_at"]
        return sorted(convs.values(), key=lambda c: c["last"], reverse=True)[:limit]

    def load(self, conversation_id: str) -> list[dict]:
        rows = (self.client.table("chats").select("*").eq("conversation_id", conversation_id)
                .order("created_at").execute().data)
        return [{"q": r["question"], "a": r["answer"], "md": r["answer_md"], "sources": r["sources"] or []}
                for r in rows]

    def delete(self, conversation_id: str) -> None:
        self.client.table("chats").delete().eq("conversation_id", conversation_id).execute()


def new_conversation_id() -> str:
    return str(uuid.uuid4())
