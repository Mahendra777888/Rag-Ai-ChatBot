import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchResults
load_dotenv()

class WebSearch:
    def __init__(self, mode="concise"):
        self.mode = mode
        self.search = DuckDuckGoSearchResults(max_results=5)

        self.llm = GoogleGenerativeAI(
            model="gemini-2.0-flash",
            api_key=os.getenv("GOOGLE_API_KEY")
        )

    def _system_prompt_for_mode(self):
        if self.mode == "concise":
            return (
                "You are a medical assistant.\n"
                "STRICT FORMAT RULES FOR CONCISE MODE:\n"
                "• Output must be a short paragraph of **4–6 medically meaningful sentences**.\n"
                "• **No bullet points.**\n"
                "• **No section headers.**\n"
                "• The answer must be informative and not overly short.\n"
                "• Provide a compact explanation while keeping essential clinical details.\n"
            )

        elif self.mode == "detailed":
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
                "• Do NOT write plain paragraphs—structure is mandatory.\n"
            )

        return "You are a medical assistant."

    def query(self, question: str):
        """Perform web search → summarize using LLM with strict formatting."""
        results = self.search.run(question)

        prompt = f"""
{self._system_prompt_for_mode()}

You must answer using ONLY the web search results below:

--- WEB SEARCH RESULTS ---
{results}
--------------------------

Question:
{question}

Follow ALL formatting rules based on the selected response mode.
"""

        response = self.llm.invoke(prompt)
        return response
