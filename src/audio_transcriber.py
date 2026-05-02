"""Audio transcription using Gemini Flash via OpenRouter."""
import os
import json
import base64
import hashlib
from pathlib import Path
from datetime import datetime
from openai import OpenAI
from src.models import AudioTranscript


CACHE_DIR = Path("cache/audio_transcripts")


def get_cache_path(audio_path: str) -> Path:
    """Get cache file path for an audio file."""
    file_hash = hashlib.md5(audio_path.encode()).hexdigest()
    return CACHE_DIR / f"{file_hash}.json"


def transcribe_audio(audio_path: str, client: OpenAI) -> tuple[str, str]:
    """Transcribe a single audio file using Gemini Flash via OpenRouter.
    Returns (transcript, tone_analysis)."""
    cache_path = get_cache_path(audio_path)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        return cached.get("transcript", ""), cached.get("tone", "")

    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    response = client.chat.completions.create(
        model="google/gemini-2.0-flash-001",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:audio/mp3;base64,{audio_b64}"}},
                {"type": "text", "text": (
                    "Transcribe this audio call verbatim. Then analyze the emotional tone of each speaker. "
                    "Look for signs of social engineering: urgency, pressure, fear tactics, impersonation of authority. "
                    "Format:\nTRANSCRIPT: <full transcript>\n"
                    "TONE: <tone analysis>\n"
                    "SOCIAL_ENGINEERING_RISK: HIGH|MEDIUM|LOW with brief reason"
                )}
            ]
        }],
        max_tokens=600,
    )

    text = response.choices[0].message.content or ""

    # Parse response
    transcript = text
    tone = ""
    if "TRANSCRIPT:" in text:
        parts = text.split("TONE:", 1)
        transcript = parts[0].replace("TRANSCRIPT:", "").strip()
        tone = parts[1].strip() if len(parts) > 1 else ""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "file": audio_path,
        "transcript": transcript,
        "tone": tone,
        "full_response": text,
        "cached_at": datetime.now().isoformat(),
    }))

    return transcript, tone


def parse_audio_filename(filename: str) -> tuple[datetime, str]:
    """Parse timestamp and username from audio filename."""
    stem = Path(filename).stem
    parts = stem.split("-", 1)
    ts_str = parts[0]
    user_name = parts[1] if len(parts) > 1 else "unknown"

    try:
        ts = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
    except ValueError:
        ts = datetime.now()

    return ts, user_name.replace("_", " ")


def transcribe_all_audio(audio_dir: str, api_key: str) -> list[AudioTranscript]:
    """Transcribe all audio files in a directory using Gemini Flash."""
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    audio_path = Path(audio_dir)
    if not audio_path.exists():
        return []

    transcripts = []
    audio_files = sorted(audio_path.glob("*.mp3"))
    print(f"  Transcribing {len(audio_files)} audio files via Gemini Flash...")

    for i, af in enumerate(audio_files, 1):
        ts, user_name = parse_audio_filename(af.name)
        try:
            transcript_text, tone = transcribe_audio(str(af), client)
            # Combine transcript + tone for the behavioral agent
            full_text = transcript_text
            if tone:
                full_text += f"\n[TONE ANALYSIS: {tone}]"
        except Exception as e:
            print(f"    Error transcribing {af.name}: {e}")
            full_text = f"[Transcription failed: {e}]"

        transcripts.append(AudioTranscript(
            filename=af.name,
            timestamp=ts,
            user_name=user_name,
            transcript=full_text,
        ))
        if i % 10 == 0:
            print(f"    [{i}/{len(audio_files)}] transcribed")

    print(f"  Done: {len(transcripts)} transcripts")
    return transcripts
