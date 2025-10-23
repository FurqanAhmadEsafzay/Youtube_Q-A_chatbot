from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from config import GOOGLE_API_KEY, GEMINI_MODEL


class QAgent:
    def __init__(self, model: str = GEMINI_MODEL):
        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3,
            max_output_tokens=1024,  # increased from 512
        )

    def _summarize_context(self, text):
        """Summarize long context to fit within Gemini token limits."""
        print("⚠️ Context too long, summarizing before asking...")
        summarize_prompt = (
            f"Summarize this YouTube transcript in under 300 words:\n\n{text[:15000]}"
        )
        summary = self.llm.invoke([HumanMessage(content=summarize_prompt)])
        return summary.content.strip() if getattr(summary, "content", "") else text[:10000]

    def answer_question(self, question, context_chunks):
        # Combine transcript text
        texts = [chunk.page_content for chunk in context_chunks]
        context = "\n".join(texts)

        # Handle very long text
        if len(context) > 15000:
            context = self._summarize_context(context)

        # Clear and simple prompt (Gemini performs best with direct tasks)
        prompt = (
            f"You are a helpful assistant.\n"
            f"Answer the question based ONLY on the YouTube transcript below.\n\n"
            f"Transcript:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer in 3–5 sentences."
        )

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])

            if response and getattr(response, "content", "").strip():
                return response.content.strip()
            else:
                print("⚠️ Empty response from Gemini, retrying with fallback prompt...")
                fallback = f"Briefly summarize this transcript: {context[:5000]}"
                retry = self.llm.invoke([HumanMessage(content=fallback)])
                return retry.content.strip() if getattr(retry, "content", "") else "⚠️ No answer generated."
        except Exception as e:
            print("❌ Error calling Gemini:", e)
            return "⚠️ Failed to get an answer from Gemini."
