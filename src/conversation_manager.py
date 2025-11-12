"""
Conversation Memory Management for Multi-Turn Dialogue

This module provides conversation history tracking and context-aware query rewriting
to enable natural multi-turn conversations with the RAG system.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

from src.exceptions import ValidationError

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation"""
    user_query: str
    assistant_response: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "user_query": self.user_query,
            "assistant_response": self.assistant_response,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


@dataclass
class ConversationSession:
    """Represents a conversation session with history"""
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)
    max_history: int = 5  # Keep last N turns

    def add_turn(self, user_query: str, assistant_response: str, metadata: Dict = None):
        """Add a conversation turn to the session"""
        turn = ConversationTurn(
            user_query=user_query,
            assistant_response=assistant_response,
            metadata=metadata or {}
        )
        self.turns.append(turn)
        self.last_accessed = datetime.now()

        # Keep only last N turns
        if len(self.turns) > self.max_history:
            self.turns = self.turns[-self.max_history:]

        logger.info(f"Added turn to session {self.session_id}. Total turns: {len(self.turns)}")

    def get_context(self, include_last_n: Optional[int] = None) -> str:
        """
        Get conversation context as a formatted string.

        Args:
            include_last_n: Number of recent turns to include (default: all)

        Returns:
            Formatted conversation history
        """
        n = include_last_n or len(self.turns)
        recent_turns = self.turns[-n:]

        if not recent_turns:
            return ""

        context_parts = []
        for i, turn in enumerate(recent_turns, 1):
            context_parts.append(f"Turn {i}:")
            context_parts.append(f"User: {turn.user_query}")
            context_parts.append(f"Assistant: {turn.assistant_response}")
            context_parts.append("")

        return "\n".join(context_parts)

    def get_recent_queries(self, n: int = 3) -> List[str]:
        """Get last N user queries"""
        return [turn.user_query for turn in self.turns[-n:]]

    def is_expired(self, ttl_minutes: int) -> bool:
        """Check if session has expired"""
        expiry_time = self.last_accessed + timedelta(minutes=ttl_minutes)
        return datetime.now() > expiry_time

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "session_id": self.session_id,
            "turns": [turn.to_dict() for turn in self.turns],
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "metadata": self.metadata,
            "max_history": self.max_history
        }


class ConversationManager:
    """
    Manages conversation sessions and context-aware query rewriting.

    Features:
    - Session management with automatic expiry
    - Conversation history tracking
    - Context-aware query rewriting using LLM
    """

    def __init__(
        self,
        max_history: int = 5,
        session_ttl_minutes: int = 30,
        enable_context_rewriting: bool = True,
        query_rewriter = None
    ):
        """
        Initialize conversation manager.

        Args:
            max_history: Maximum number of turns to keep per session
            session_ttl_minutes: Session expiry time in minutes
            enable_context_rewriting: Enable context-aware query rewriting
            query_rewriter: Optional QueryRewriter instance for context-aware rewriting
        """
        if max_history <= 0:
            raise ValidationError(f"max_history must be positive, got {max_history}")
        if session_ttl_minutes <= 0:
            raise ValidationError(f"session_ttl_minutes must be positive, got {session_ttl_minutes}")

        self.max_history = max_history
        self.session_ttl_minutes = session_ttl_minutes
        self.enable_context_rewriting = enable_context_rewriting
        self.query_rewriter = query_rewriter

        # In-memory session storage (use Redis for production)
        self.sessions: Dict[str, ConversationSession] = {}

        logger.info(
            f"ConversationManager initialized: max_history={max_history}, "
            f"ttl={session_ttl_minutes}min, context_rewriting={enable_context_rewriting}"
        )

    def create_session(self, metadata: Dict = None) -> str:
        """
        Create a new conversation session.

        Args:
            metadata: Optional metadata for the session

        Returns:
            session_id: Unique session identifier
        """
        session_id = str(uuid.uuid4())
        session = ConversationSession(
            session_id=session_id,
            max_history=self.max_history,
            metadata=metadata or {}
        )
        self.sessions[session_id] = session

        logger.info(f"Created new session: {session_id}")
        return session_id

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get session by ID.

        Args:
            session_id: Session identifier

        Returns:
            ConversationSession or None if not found/expired
        """
        if session_id not in self.sessions:
            logger.warning(f"Session not found: {session_id}")
            return None

        session = self.sessions[session_id]

        # Check expiry
        if session.is_expired(self.session_ttl_minutes):
            logger.info(f"Session expired: {session_id}")
            del self.sessions[session_id]
            return None

        return session

    def add_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        metadata: Dict = None
    ):
        """
        Add a conversation turn to a session.

        Args:
            session_id: Session identifier
            user_query: User's query
            assistant_response: Assistant's response
            metadata: Optional metadata for this turn
        """
        if not user_query or not user_query.strip():
            raise ValidationError("user_query cannot be empty")
        if not assistant_response or not assistant_response.strip():
            raise ValidationError("assistant_response cannot be empty")

        session = self.get_session(session_id)
        if not session:
            raise ValidationError(f"Session not found or expired: {session_id}")

        session.add_turn(user_query, assistant_response, metadata)

    def get_context_aware_query(
        self,
        session_id: str,
        current_query: str
    ) -> Tuple[str, bool]:
        """
        Get context-aware version of the query using conversation history.

        Args:
            session_id: Session identifier
            current_query: Current user query

        Returns:
            Tuple of (rewritten_query, was_rewritten)
        """
        if not current_query or not current_query.strip():
            raise ValidationError("current_query cannot be empty")

        # If no session or context rewriting disabled, return original
        session = self.get_session(session_id)
        if not session or not self.enable_context_rewriting:
            return current_query, False

        # If no conversation history, return original
        if not session.turns:
            return current_query, False

        # If no query rewriter, return original
        if not self.query_rewriter:
            logger.warning("Context rewriting enabled but no query_rewriter provided")
            return current_query, False

        try:
            # Build context from recent turns
            context = session.get_context(include_last_n=3)

            # Create prompt for context-aware rewriting
            prompt = f"""Given the following conversation history, rewrite the current query to be standalone and include necessary context.

Conversation History:
{context}

Current Query: {current_query}

Rewrite the query to be self-contained, incorporating relevant context from the conversation history. If the query already contains all necessary context, return it unchanged.

Rewritten Query:"""

            # Use the query rewriter's LLM
            rewritten = self.query_rewriter._rewrite_with_retry(prompt)

            logger.info(f"Context-aware rewriting: '{current_query}' → '{rewritten}'")
            return rewritten, True

        except Exception as e:
            logger.warning(f"Context-aware rewriting failed: {e}. Using original query.")
            return current_query, False

    def get_session_summary(self, session_id: str) -> Optional[Dict]:
        """
        Get summary of a session.

        Args:
            session_id: Session identifier

        Returns:
            Dictionary with session summary or None if not found
        """
        session = self.get_session(session_id)
        if not session:
            return None

        return {
            "session_id": session.session_id,
            "total_turns": len(session.turns),
            "created_at": session.created_at.isoformat(),
            "last_accessed": session.last_accessed.isoformat(),
            "recent_queries": session.get_recent_queries(3),
            "metadata": session.metadata
        }

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted, False if not found
        """
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Deleted session: {session_id}")
            return True
        return False

    def cleanup_expired_sessions(self):
        """Remove all expired sessions"""
        expired = [
            sid for sid, session in self.sessions.items()
            if session.is_expired(self.session_ttl_minutes)
        ]

        for session_id in expired:
            del self.sessions[session_id]

        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")

    def get_active_sessions_count(self) -> int:
        """Get count of active (non-expired) sessions"""
        self.cleanup_expired_sessions()
        return len(self.sessions)

    def get_all_sessions(self) -> Dict[str, Dict]:
        """Get all active sessions (for admin/debugging)"""
        self.cleanup_expired_sessions()
        return {
            session_id: session.to_dict()
            for session_id, session in self.sessions.items()
        }
