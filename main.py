import argparse
from vector_store import VectorStore
from agent import QAgent
from loader import get_transcript  # your yt-dlp loader

VECTOR_STORE_PATH = "vector_store.pkl"  # optional if you want to save/load

def build_store(video_id):
    transcript_text = get_transcript(video_id)
    vs = VectorStore()
    chunks = transcript_text.split("\n\n")
    vs.build(chunks)
    vs.save(VECTOR_STORE_PATH)  # save index

def ask_question(question):
    vs = VectorStore()
    vs.load(VECTOR_STORE_PATH)  # load index
    chunks = vs.similarity_search(question, k=5)
    agent = QAgent()
    answer = agent.answer_question(question, chunks)
    print("Question:", question)
    print("Answer:", answer)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_id", type=str, help="YouTube video ID")
    parser.add_argument("--build", action="store_true", help="Build vector store for a video")
    parser.add_argument("--ask", type=str, help="Ask a question about the video")
    args = parser.parse_args()

    if args.build and args.video_id:
        build_store(args.video_id)
    elif args.ask:
        ask_question(args.ask)
    else:
        print("❌ Please provide either --build with --video_id or --ask with a question.")

if __name__ == "__main__":
    main()
