#!/usr/bin/env python3
"""
Video Chat API - Chat with AI about videos from TikTok, YouTube, Instagram
Uses Gemini's native video understanding (video + audio)
"""

import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import google.generativeai as genai

app = FastAPI(title="Video Chat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store sessions: session_id -> {videos: [], chat: ChatSession}
sessions: dict = {}

# Store uploaded files for cleanup
uploaded_files: dict = {}


class VideoRequest(BaseModel):
    url: str
    session_id: Optional[str] = None


class ChatRequest(BaseModel):
    session_id: str
    message: str


class NewSessionRequest(BaseModel):
    api_key: str


def download_video(url: str, output_dir: str) -> str:
    """Download video using yt-dlp"""
    output_template = os.path.join(output_dir, f"{uuid.uuid4().hex[:8]}.%(ext)s")

    cmd = [
        "yt-dlp",
        "-f", "best[ext=mp4][filesize<50M]/best[ext=mp4]/best[filesize<50M]/best",
        "--no-playlist",
        "-o", output_template,
        url
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise Exception(f"Download failed: {result.stderr}")

    # Find downloaded file
    for f in os.listdir(output_dir):
        if f.endswith(('.mp4', '.webm', '.mkv', '.mov')):
            return os.path.join(output_dir, f)

    raise FileNotFoundError("Downloaded video not found")


def upload_to_gemini(file_path: str) -> genai.types.File:
    """Upload file to Gemini and wait for processing"""
    video_file = genai.upload_file(path=file_path)

    while video_file.state.name == "PROCESSING":
        time.sleep(2)
        video_file = genai.get_file(video_file.name)

    if video_file.state.name == "FAILED":
        raise ValueError(f"File processing failed")

    return video_file


@app.post("/api/session")
async def create_session(request: NewSessionRequest):
    """Create a new chat session with API key"""
    try:
        genai.configure(api_key=request.api_key)
        # Test the key
        model = genai.GenerativeModel("gemini-2.0-flash")

        session_id = uuid.uuid4().hex
        sessions[session_id] = {
            "videos": [],
            "video_files": [],
            "chat": None,
            "model": model,
            "api_key": request.api_key
        }

        return {"session_id": session_id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid API key: {str(e)}")


@app.post("/api/video")
async def add_video(request: VideoRequest):
    """Download and add a video to the session"""
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[request.session_id]
    genai.configure(api_key=session["api_key"])

    try:
        # Create temp directory for this session if needed
        temp_dir = f"/tmp/video_chat_{request.session_id}"
        os.makedirs(temp_dir, exist_ok=True)

        # Download video
        video_path = download_video(request.url, temp_dir)

        # Upload to Gemini
        video_file = upload_to_gemini(video_path)

        # Store reference
        video_info = {
            "url": request.url,
            "file_name": video_file.name,
            "display_name": video_file.display_name,
            "id": uuid.uuid4().hex[:8]
        }

        session["videos"].append(video_info)
        session["video_files"].append(video_file)

        # Reset chat when videos change
        session["chat"] = None

        return {
            "success": True,
            "video": video_info,
            "total_videos": len(session["videos"])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/video/{session_id}/{video_id}")
async def remove_video(session_id: str, video_id: str):
    """Remove a video from the session"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]

    # Find and remove video
    for i, video in enumerate(session["videos"]):
        if video["id"] == video_id:
            session["videos"].pop(i)
            video_file = session["video_files"].pop(i)
            # Try to delete from Gemini
            try:
                genai.configure(api_key=session["api_key"])
                genai.delete_file(video_file.name)
            except:
                pass
            break

    # Reset chat
    session["chat"] = None

    return {"success": True, "remaining_videos": len(session["videos"])}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Send a message and get AI response"""
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[request.session_id]
    genai.configure(api_key=session["api_key"])

    if not session["videos"]:
        raise HTTPException(status_code=400, detail="No videos loaded")

    try:
        # Initialize chat if needed
        if session["chat"] is None:
            # Build initial content with all videos
            initial_content = session["video_files"].copy()
            initial_content.append(
                "You are analyzing the video(s) above. "
                "You can see and hear everything in them. "
                "Answer questions about the content, style, audio, and any details the user asks about. "
                "Be specific and reference what you actually see/hear."
            )

            session["chat"] = session["model"].start_chat(history=[
                {"role": "user", "parts": initial_content},
                {"role": "model", "parts": ["I've loaded and analyzed the video(s). I can see the visual content and hear the audio. What would you like to know about them?"]}
            ])

        # Send message
        response = session["chat"].send_message(request.message)

        return {
            "response": response.text,
            "videos_in_context": len(session["videos"])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    """Get session info"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    return {
        "videos": session["videos"],
        "has_chat": session["chat"] is not None
    }


# Serve static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(static_dir / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
