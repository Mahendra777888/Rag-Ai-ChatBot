import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class LLMWrapper:
    def __init__(self, model_name="gemini-2.5-flash"):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found. Set it in .env or environment variables.")

        self.model_name = model_name
        self.model = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=0.2
        )

    def _system_prompt_for_mode(self, mode):
     
        if mode == "concise":
            return (
                "You are a medical assistant.\n"
                "STRICT FORMAT RULES FOR CONCISE MODE:\n"
                "• Output must be a short paragraph of **4–6 medically meaningful sentences**.\n"
                "• **No bullet points.**\n"
                "• **No section headers.**\n"
                "• The answer must be informative and not overly short.\n"
                "• Provide a compact explanation that still preserves essential clinical details.\n"
            )

        elif mode == "detailed":
            return (
                "You are a medical assistant.\n"
                "STRICT FORMAT RULES FOR DETAILED MODE:\n"
                "• Provide a **long, structured, in-depth medical explanation**.\n"
                "• Must include the following section headers:\n"
                "  - **Definition**\n"
                "  - **Key Components**\n"
                "  - **Importance in Cardiology**\n"
                "• Each section must contain **3–5 bullet points**.\n"
                "• Use clear medical reasoning and clinically accurate information.\n"
                "• Minimum answer length: 3 structured sections.\n"
                "• Do NOT output plain paragraphs; structured sections are mandatory.\n"
            )

        return "You are a medical assistant."

 
    def invoke(self, message: str, mode: str = "concise", raw: bool = False):
        if raw:
            payload = message
        else:
            sys_prompt = self._system_prompt_for_mode(mode)
            payload = sys_prompt + "\n\nUser: " + message

        response = self.model.invoke(payload)
        return response.content
