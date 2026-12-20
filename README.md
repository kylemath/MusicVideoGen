# Music Video Storyboard Studio (`MusicVideoGen`)

<p align="center">
  <img src="screenshot.png" alt="Music Video Storyboard Studio" width="720" />
</p>

A local web studio for turning an audio track into a complete AI-generated music video. It guides a project through a 7-step pipeline:

0. **Track** — Upload or select an audio track and analyze timing/structure.
1. **Story & Shots** — Generate a visual bible and shot-by-shot storyboard.
2. **Prompts** — Refine image and motion prompts for each shot.
3. **Keyframes** — Generate and approve 16:9 keyframe stills.
4. **Animate** — Turn approved keyframes into video clips via Gemini video generation.
5. **Lip-Sync** — Apply audio-driven lip-sync to performance shots.
6. **Assemble** — Stitch clips and audio into a final MP4 music video.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```
3. Launch the local studio:
   ```bash
   python run.py
   ```
4. Open `http://127.0.0.1:8000` in your browser.
