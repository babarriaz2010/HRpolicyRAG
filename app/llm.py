import os

from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")


class LLMService:

    def __init__(self):

        self.api_key = os.getenv("GOOGLE_API_KEY")

        self.model_name = os.getenv("GEMINI_MODEL")

        if not self.api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not configured"
            )

        if not self.model_name:
            raise ValueError(
                "GEMINI_MODEL is not configured"
            )

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=30000,
            ),
        )

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=2048,
            ),
        )

        if not response.text:
            raise RuntimeError(
                "Gemini returned no text response"
            )

        return response.text.strip()


if __name__ == "__main__":

    llm = LLMService()

    print("Gemini LLM initialized successfully")
    print("Model:", llm.model_name)

    prompt = "Explain Retrieval-Augmented Generation in three sentences."

    system_instruction = (
        "You are a concise and accurate AI assistant."
    )

    response = llm.generate(
        prompt=prompt,
        system_instruction=system_instruction,
    )

    print("\nQuestion:", prompt)

    print("\nResponse:")

    print(response)