import subprocess
import os

def get_transcript(video_id, lang="en"):
    """Downloads subtitles using yt-dlp and returns them as plain text."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    output_file = f"{video_id}.en.vtt"

    # Download subtitles with yt-dlp
    try:
        subprocess.run([
            "yt-dlp",
            "--skip-download",
            "--write-auto-sub",
            "--sub-lang", lang,
            "--sub-format", "vtt",
            "--output", f"{video_id}.%(ext)s",
            url
        ], check=True)
    except subprocess.CalledProcessError as e:
        print("❌ Failed to download subtitles:", e)
        return None

    # Read subtitle file if exists
    if not os.path.exists(output_file):
        print("⚠️ No subtitles found for this video.")
        return None

    # Convert VTT to plain text
    text = []
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith(("WEBVTT", "NOTE", "-->")):
                text.append(line)

    transcript = " ".join(text)
    print(f"✅ Transcript loaded ({len(transcript.split())} words)")
    return transcript


def chunk_text(text, max_tokens=1500, overlap=100):
    """Splits long text into overlapping chunks for embeddings."""
    if not text:
        return []

    words = text.split()
    chunks = []
    for i in range(0, len(words), max_tokens - overlap):
        chunk = " ".join(words[i:i + max_tokens])
        chunks.append(chunk)
    return chunks
