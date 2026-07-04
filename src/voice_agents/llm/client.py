"""LLM client for processing voice conversation turns."""

import anthropic
import openai

from voice_agents.config.settings import get_settings
from voice_agents.models.schemas import ConversationTurn
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationLLM:
    """
    LLM client that processes conversation turns and generates responses.

    Maintains conversation history and generates contextual responses
    optimized for voice output (concise, conversational).
    """

    def __init__(self) -> None:
        """Initialize the conversation LLM."""
        self._settings = get_settings()
        self._provider = self._settings.llm.provider
        if self._provider == "anthropic":
            self._anthropic = anthropic.AsyncAnthropic(api_key=self._settings.anthropic_api_key)
        else:
            self._openai = openai.AsyncOpenAI(api_key=self._settings.openai_api_key)

    async def generate_response(self, user_text: str, history: list[ConversationTurn]) -> str:
        """
        Generate a conversational response to the user's input.

        Args:
            user_text: The user's transcribed speech.
            history: Previous conversation turns for context.

        Returns:
            Generated response text optimized for voice.
        """
        if self._provider == "anthropic":
            return await self._generate_anthropic(user_text, history)
        return await self._generate_openai(user_text, history)

    async def _generate_anthropic(self, user_text: str, history: list[ConversationTurn]) -> str:
        """Generate response using Anthropic Claude."""
        # Build messages from history
        messages = []
        for turn in history[-10:]:  # Keep last 10 turns for context
            messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": user_text})

        response = await self._anthropic.messages.create(
            model=self._settings.llm.model,
            max_tokens=self._settings.llm.max_tokens,
            temperature=self._settings.llm.temperature,
            system=self._settings.llm.system_message,
            messages=messages,
        )
        content = response.content[0].text if response.content else ""
        logger.debug("llm_response_generated", length=len(content))
        return content

    async def _generate_openai(self, user_text: str, history: list[ConversationTurn]) -> str:
        """Generate response using OpenAI."""
        messages = [{"role": "system", "content": self._settings.llm.system_message}]
        for turn in history[-10:]:
            messages.append({"role": turn.role, "content": turn.text})
        messages.append({"role": "user", "content": user_text})

        completion = await self._openai.chat.completions.create(
            model=self._settings.llm.model,
            max_tokens=self._settings.llm.max_tokens,
            temperature=self._settings.llm.temperature,
            messages=messages,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        return content
