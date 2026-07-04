"""
Voice-enabled RAG: ask questions about documents via voice.

Integrates the voice pipeline with document retrieval to answer
questions grounded in uploaded documents.
"""

from voice_agents.config.settings import get_settings
from voice_agents.llm.client import ConversationLLM
from voice_agents.models.schemas import ConversationTurn
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class VoiceRAG:
    """
    Voice-enabled Retrieval Augmented Generation.

    Answers user's voice questions by retrieving relevant context
    from a document collection and generating grounded responses.
    """

    def __init__(self) -> None:
        """Initialize Voice RAG."""
        self._settings = get_settings()
        self._llm = ConversationLLM()
        # In-memory document store (production uses vector DB)
        self._documents: list[dict[str, str]] = []

    def add_document(self, title: str, content: str) -> None:
        """
        Add a document to the RAG collection.

        Args:
            title: Document title.
            content: Document text content.
        """
        self._documents.append({"title": title, "content": content})
        logger.info("document_added", title=title, content_length=len(content))

    async def query(self, question: str, history: list[ConversationTurn] | None = None) -> str:
        """
        Answer a question using retrieved document context.

        Args:
            question: User's question (from voice transcription).
            history: Previous conversation context.

        Returns:
            Grounded response based on retrieved documents.
        """
        # Retrieve relevant documents (simple keyword matching; production uses embeddings)
        context = self._retrieve(question)

        if not context:
            return await self._llm.generate_response(question, history or [])

        # Build RAG prompt with context
        rag_prompt = (
            f"Answer the following question based on the provided context. "
            f"If the answer is not in the context, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        # Use LLM with custom system message for RAG
        response = await self._llm.generate_response(rag_prompt, history or [])
        logger.info("rag_response_generated", question=question[:50])
        return response

    def _retrieve(self, query: str, top_k: int | None = None) -> str:
        """
        Retrieve relevant document chunks for the query.

        Args:
            query: Search query.
            top_k: Number of results to return.

        Returns:
            Concatenated relevant document content.
        """
        k = top_k or self._settings.rag.top_k
        query_terms = set(query.lower().split())

        # Score documents by keyword overlap (production uses vector similarity)
        scored = []
        for doc in self._documents:
            doc_terms = set(doc["content"].lower().split())
            overlap = len(query_terms & doc_terms)
            if overlap > 0:
                scored.append((overlap, doc))

        # Sort by relevance score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Return top-k results
        results = scored[:k]
        if not results:
            return ""

        context_parts = [f"[{doc['title']}]: {doc['content'][:500]}" for _, doc in results]
        return "\n\n".join(context_parts)

    def get_document_count(self) -> int:
        """Return the number of documents in the collection."""
        return len(self._documents)
