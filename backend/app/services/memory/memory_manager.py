"""
MemoryManager — SQLite-backed persistent memory for users.
Fixes: missing __init__ data structures, missing defaultdict initialisations.
"""

import json
import uuid
import logging
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MemoryManager:
    """Manages user memories, preferences, and historical data using SQLite + in-memory caches."""

    def __init__(self):
        self.db_path = Path("./behavioral_coaching.db")

        # ── In-memory caches (persist to SQLite for chat; others are in-memory for this session) ──
        self.user_preferences: Dict[str, Dict[str, Any]] = defaultdict(dict)
        self.user_traits:      Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.user_goals:       Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.user_triggers:    Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.user_insights:    Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.user_mood:        Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        self._init_database()

    # ────────────────────────────────────────────────────────────
    # DB setup
    # ────────────────────────────────────────────────────────────
    def _init_database(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute("""
                    CREATE TABLE IF NOT EXISTS chat_history (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        message_type TEXT NOT NULL,
                        metadata TEXT,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                c.execute("""
                    CREATE TABLE IF NOT EXISTS interview_sessions (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        company TEXT NOT NULL,
                        final_score REAL,
                        questions_answered INTEGER,
                        session_data TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.commit()
            logger.info("Database initialised successfully")
        except Exception as e:
            logger.error(f"DB init failed: {e}")
            raise

    # ────────────────────────────────────────────────────────────
    # Preferences
    # ────────────────────────────────────────────────────────────
    async def save_preference(self, user_id: str, preference_data: Dict[str, Any], confidence: float = 0.8) -> Dict[str, Any]:
        try:
            pid = str(uuid.uuid4())
            for key, value in preference_data.items():
                self.user_preferences[user_id][key] = {
                    "value": value, "confidence": confidence, "updated_at": datetime.utcnow()
                }
            return {"success": True, "memory_id": pid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_preferences(self, user_id: str) -> List[Dict[str, Any]]:
        return [
            {"preference_key": k, "value": v["value"], "confidence": v["confidence"], "updated_at": v["updated_at"]}
            for k, v in self.user_preferences.get(user_id, {}).items()
        ]

    # ────────────────────────────────────────────────────────────
    # Traits
    # ────────────────────────────────────────────────────────────
    async def save_trait(self, user_id: str, trait_name: str, trait_value: float, confidence: float = 0.8) -> Dict[str, Any]:
        try:
            tid = str(uuid.uuid4())
            traits = self.user_traits[user_id]
            for i, t in enumerate(traits):
                if t["trait_name"] == trait_name:
                    oc, ov = t["confidence"], t["trait_value"]
                    traits[i] = {**t, "trait_value": (ov*oc + trait_value*confidence)/(oc+confidence),
                                 "confidence": min(1.0, (oc+confidence)/2), "last_updated": datetime.utcnow()}
                    return {"success": True, "memory_id": tid}
            traits.append({"id": tid, "trait_name": trait_name, "trait_value": trait_value,
                           "confidence": confidence, "last_updated": datetime.utcnow()})
            return {"success": True, "memory_id": tid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_traits(self, user_id: str) -> List[Dict[str, Any]]:
        return self.user_traits.get(user_id, [])

    # ────────────────────────────────────────────────────────────
    # Goals
    # ────────────────────────────────────────────────────────────
    async def save_goal(self, user_id: str, goal: str, category: str = "general") -> Dict[str, Any]:
        try:
            gid = str(uuid.uuid4())
            self.user_goals[user_id].append({"id": gid, "goal": goal, "category": category,
                                              "status": "active", "created_at": datetime.utcnow()})
            return {"success": True, "memory_id": gid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_goals(self, user_id: str) -> List[Dict[str, Any]]:
        return self.user_goals.get(user_id, [])

    # ────────────────────────────────────────────────────────────
    # Triggers
    # ────────────────────────────────────────────────────────────
    async def save_trigger(self, user_id: str, trigger: str, severity: str = "medium") -> Dict[str, Any]:
        try:
            tid = str(uuid.uuid4())
            self.user_triggers[user_id].append({"id": tid, "trigger": trigger, "severity": severity,
                                                 "identified_at": datetime.utcnow()})
            return {"success": True, "memory_id": tid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_triggers(self, user_id: str) -> List[Dict[str, Any]]:
        return self.user_triggers.get(user_id, [])

    # ────────────────────────────────────────────────────────────
    # Insights
    # ────────────────────────────────────────────────────────────
    async def save_insight(self, user_id: str, insight: str, context: Optional[str] = None) -> Dict[str, Any]:
        try:
            iid = str(uuid.uuid4())
            self.user_insights[user_id].append({"id": iid, "insight": insight, "context": context,
                                                 "created_at": datetime.utcnow()})
            return {"success": True, "memory_id": iid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_insights(self, user_id: str, days_back: int = 30) -> List[Dict[str, Any]]:
        cutoff = datetime.utcnow() - timedelta(days=days_back)
        return [i for i in self.user_insights.get(user_id, []) if i["created_at"] > cutoff]

    # ────────────────────────────────────────────────────────────
    # Mood
    # ────────────────────────────────────────────────────────────
    async def save_mood_entry(self, user_id: str, mood_score: float, mood_tags: Optional[List[str]] = None,
                              context: Optional[str] = None) -> Dict[str, Any]:
        try:
            mid = str(uuid.uuid4())
            self.user_mood[user_id].append({"id": mid, "mood_score": mood_score,
                                             "mood_tags": mood_tags or [], "context": context,
                                             "timestamp": datetime.utcnow()})
            return {"success": True, "memory_id": mid}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def get_mood_history(self, user_id: str, days_back: int = 30) -> List[Dict[str, Any]]:
        cutoff = datetime.utcnow() - timedelta(days=days_back)
        return [m for m in self.user_mood.get(user_id, []) if m["timestamp"] > cutoff]

    # ────────────────────────────────────────────────────────────
    # Chat history (SQLite-persisted)
    # ────────────────────────────────────────────────────────────
    async def save_chat_message(self, user_id: str, session_id: str, content: str,
                                message_type: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            msg_id = str(uuid.uuid4())
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO chat_history (id,user_id,session_id,content,message_type,metadata) VALUES (?,?,?,?,?,?)",
                    (msg_id, user_id, session_id, content, message_type, json.dumps(metadata or {}))
                )
            return {"success": True, "message_id": msg_id}
        except Exception as e:
            logger.error(f"save_chat_message failed: {e}")
            return {"success": False, "error": str(e)}

    async def get_chat_history(self, user_id: str, session_id: Optional[str] = None,
                               limit: int = 50) -> List[Dict[str, Any]]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                if session_id:
                    rows = conn.execute(
                        "SELECT id,user_id,session_id,content,message_type,metadata,timestamp "
                        "FROM chat_history WHERE user_id=? AND session_id=? ORDER BY timestamp DESC LIMIT ?",
                        (user_id, session_id, limit)
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id,user_id,session_id,content,message_type,metadata,timestamp "
                        "FROM chat_history WHERE user_id=? ORDER BY timestamp DESC LIMIT ?",
                        (user_id, limit)
                    ).fetchall()
            return [{"id": r[0], "user_id": r[1], "session_id": r[2], "content": r[3],
                     "message_type": r[4], "metadata": json.loads(r[5] or "{}"), "timestamp": r[6]}
                    for r in rows]
        except Exception as e:
            logger.error(f"get_chat_history failed: {e}")
            return []

    # ────────────────────────────────────────────────────────────
    # Interview sessions (SQLite-persisted)
    # ────────────────────────────────────────────────────────────
    async def save_interview_session(self, user_id: str, company: str, final_score: float,
                                     questions_answered: int, session_data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            sid = str(uuid.uuid4())
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO interview_sessions (id,user_id,company,final_score,questions_answered,session_data) VALUES (?,?,?,?,?,?)",
                    (sid, user_id, company, final_score, questions_answered, json.dumps(session_data))
                )
            return {"success": True, "session_id": sid}
        except Exception as e:
            logger.error(f"save_interview_session failed: {e}")
            return {"success": False, "error": str(e)}

    async def get_interview_sessions(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT id,company,final_score,questions_answered,created_at FROM interview_sessions "
                    "WHERE user_id=? ORDER BY created_at DESC LIMIT ?", (user_id, limit)
                ).fetchall()
            return [{"session_id": r[0], "company": r[1], "final_score": r[2],
                     "questions_answered": r[3], "created_at": r[4]} for r in rows]
        except Exception as e:
            return []

    # ────────────────────────────────────────────────────────────
    # Summary helper
    # ────────────────────────────────────────────────────────────
    async def get_user_summary(self, user_id: str) -> Dict[str, Any]:
        prefs    = await self.get_preferences(user_id)
        traits   = await self.get_traits(user_id)
        goals    = await self.get_goals(user_id)
        triggers = await self.get_triggers(user_id)
        insights = await self.get_insights(user_id, 7)
        mood     = await self.get_mood_history(user_id, 7)
        scores   = [m["mood_score"] for m in mood]
        trend    = "stable"
        if len(scores) >= 2:
            trend = "improving" if scores[-1] > scores[0] else "declining" if scores[-1] < scores[0] else "stable"
        return {
            "user_id": user_id,
            "preferences_count": len(prefs),
            "traits_count": len(traits),
            "goals_count": len(goals),
            "triggers_count": len(triggers),
            "recent_insights_count": len(insights),
            "mood_trend": trend,
            "average_mood": sum(scores) / len(scores) if scores else None,
            "last_updated": datetime.utcnow().isoformat(),
        }

    async def get_user_context_string(self, user_id: str) -> str:
        """Return a compact text summary of user memory for LLM context injection."""
        summary = await self.get_user_summary(user_id)
        goals    = await self.get_goals(user_id)
        prefs    = await self.get_preferences(user_id)
        lines = [f"User has {summary['goals_count']} goals, {summary['traits_count']} traits."]
        if goals:
            lines.append("Goals: " + ", ".join(g["goal"] for g in goals[:3]))
        if prefs:
            lines.append("Preferences: " + ", ".join(f"{p['preference_key']}={p['value']}" for p in prefs[:3]))
        return "\n".join(lines)
