#!/usr/bin/env python3
"""
Video Analyzer - Analyze videos from TikTok, YouTube, Instagram using Gemini AI
Downloads video and sends directly to Gemini for multimodal analysis (video + audio)
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import google.generativeai as genai
except ImportError:
    print("Missing dependency. Install with: pip install google-generativeai")
    sys.exit(1)


def download_video(url: str, output_dir: str) -> str:
    """Download video using yt-dlp"""
    # Check if yt-dlp is installed
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("yt-dlp not found. Install with: pip install yt-dlp")
        sys.exit(1)

    output_template = os.path.join(output_dir, "video.%(ext)s")

    cmd = [
        "yt-dlp",
        "-f", "best[ext=mp4]/best",  # Prefer mp4
        "--no-playlist",
        "-o", output_template,
        url
    ]

    print(f"Downloading video from: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Download failed: {result.stderr}")
        sys.exit(1)

    # Find the downloaded file
    for f in os.listdir(output_dir):
        if f.startswith("video."):
            return os.path.join(output_dir, f)

    raise FileNotFoundError("Downloaded video not found")


def upload_to_gemini(file_path: str) -> genai.types.File:
    """Upload file to Gemini and wait for processing"""
    print(f"Uploading video to Gemini...")

    video_file = genai.upload_file(path=file_path)

    # Wait for file to be processed
    print("Processing video (this may take a moment)...")
    while video_file.state.name == "PROCESSING":
        time.sleep(2)
        video_file = genai.get_file(video_file.name)

    if video_file.state.name == "FAILED":
        raise ValueError(f"File processing failed: {video_file.state.name}")

    print("Video ready for analysis")
    return video_file


def analyze_video(video_file: genai.types.File, prompt: str, model_name: str = "gemini-2.0-flash") -> str:
    """Send video to Gemini for analysis"""
    model = genai.GenerativeModel(model_name)

    print(f"Analyzing with {model_name}...")
    response = model.generate_content(
        [video_file, prompt],
        request_options={"timeout": 600}
    )

    return response.text


def analyze_from_url(url: str, prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> str:
    """Main function: download video and analyze with Gemini"""
    genai.configure(api_key=api_key)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Download
        video_path = download_video(url, tmp_dir)
        print(f"Downloaded: {video_path}")

        # Upload to Gemini
        video_file = upload_to_gemini(video_path)

        # Analyze
        result = analyze_video(video_file, prompt, model)

        # Cleanup uploaded file
        try:
            genai.delete_file(video_file.name)
        except:
            pass

        return result


def analyze_local_file(file_path: str, prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> str:
    """Analyze a local video file"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    genai.configure(api_key=api_key)

    video_file = upload_to_gemini(file_path)
    result = analyze_video(video_file, prompt, model)

    # Cleanup
    try:
        genai.delete_file(video_file.name)
    except:
        pass

    return result


DEFAULT_PROMPT = """Analyze this video in detail. Include:
1. Summary of the content
2. Key points or messages
3. Visual elements and style
4. Audio/speech content (what is being said)
5. Tone and target audience
6. Any notable techniques used (editing, effects, hooks)
"""


def main():
    parser = argparse.ArgumentParser(
        description="Analyze videos from TikTok, YouTube, Instagram using Gemini AI"
    )
    parser.add_argument("input", help="Video URL or local file path")
    parser.add_argument(
        "-p", "--prompt",
        default=DEFAULT_PROMPT,
        help="Custom prompt for analysis"
    )
    parser.add_argument(
        "-k", "--api-key",
        default=os.environ.get("GEMINI_API_KEY"),
        help="Gemini API key (or set GEMINI_API_KEY env var)"
    )
    parser.add_argument(
        "-m", "--model",
        default="gemini-2.0-flash",
        choices=["gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.5-flash"],
        help="Gemini model to use"
    )
    parser.add_argument(
        "-o", "--output",
        help="Save output to file"
    )

    args = parser.parse_args()

    if not args.api_key:
        print("Error: Gemini API key required. Set GEMINI_API_KEY or use -k flag")
        print("Get your key at: https://aistudio.google.com/apikey")
        sys.exit(1)

    # Determine if input is URL or local file
    is_url = args.input.startswith(("http://", "https://", "www."))

    try:
        if is_url:
            result = analyze_from_url(args.input, args.prompt, args.api_key, args.model)
        else:
            result = analyze_local_file(args.input, args.prompt, args.api_key, args.model)

        print("\n" + "="*60)
        print("ANALYSIS RESULT")
        print("="*60 + "\n")
        print(result)

        if args.output:
            with open(args.output, "w") as f:
                f.write(result)
            print(f"\nSaved to: {args.output}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
