---
title: AURA Smart Emotion & Context Detector
emoji: 🎭
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# AURA // Smart Emotion, Condition & Context Detector

Real-time multi-person emotion detector with **Live Camera**, **Photo Lab**, and **Video Emotion-Change Scanner**, paired with a 60fps emotion-reactive UI field and **zero-persistence RAM-only privacy** (uploaded media is deleted automatically when the session ends).

## Capabilities
- **Multi-Face & Varying Conditions**: YuNet + Haar fallback, eye-landmark roll alignment, TTA + dual-scale expression scoring, and adaptive gamma + LAB CLAHE rescue for low-light or backlit scenes.
- **7 Emotions + Circumplex Telemetry**: `happy`, `surprise`, `neutral`, `sad`, `angry`, `fear`, `disgust`, plus Valence/Arousal mapping and secondary emotion blends.
- **Context & Environment**: YOLOv8n object/setting inference, group dynamics, and optional Gemini 2.5 Flash deep context (`GEMINI_API_KEY` Space Secret).
- **Video Transition Scanner**: Extracts and annotates a keyframe at every point where any tracked person's emotion or overall scene mood changes.
- **Privacy First**: Photos and video keyframes are processed in RAM and automatically purged on session end or browser close.

## Deploy to Hugging Face Spaces (Free)
1. Create a new Space on Hugging Face (`https://huggingface.co/new-space`):
   - **Space SDK**: `Docker` (Blank)
   - **Hardware**: `CPU basic · 16 GB RAM · Free`
2. *(Optional)* In Space **Settings → Variables and secrets**, add `GEMINI_API_KEY` to enable Deep VLM Context.
3. Push this repository to the Space:
   ```bash
   hf auth login
   git init
   git add .
   git commit -m "Deploy AURA emotion detector to HF Spaces"
   git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
   git push -u space main
   ```
4. Hugging Face Spaces will build the `Dockerfile` on port `7860` and serve the live HTTPS app.
