# Replit Video Generation API
# ============================
# AI video generation service, deployable on Replit.
# Supports: text-to-video, image-to-video, and video download.

## Quick Start (Replit)

1. **Import from GitHub**: replit.com → Create Repl → Import from GitHub → paste this repo URL

2. **Set API Key** in Replit Secrets (lock icon in sidebar):
   - `REPLICATE_API_TOKEN` — Get from https://replicate.com/account/api-tokens
   
   Replicate gives you access to all video models (Kling, Wan, AnimateDiff, etc.)

3. **Run** — Click the Run button. Server starts on port 5000.

4. **Your API URL**: `https://your-repl-name.your-username.repl.co`

## API Endpoints

### POST /generate — Text to Video
```bash
curl -X POST https://your-repl.repl.co/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a timelapse of clouds moving over mountains",
    "model": "wan-t2v",
    "duration": 4,
    "fps": 24
  }'
```

### POST /image-to-video — Animate Still Image
```bash
curl -X POST https://your-repl.repl.co/image-to-video \
  -H "Content-Type: application/json" \
  -d '{
    "image_url": "https://example.com/photo.jpg",
    "prompt": "smooth camera zoom in",
    "model": "wan-i2v"
  }'
```

### POST /download — Save Video Locally
```bash
curl -X POST https://your-repl.repl.co/download \
  -H "Content-Type: application/json" \
  -d '{"url": "https://replicate.delivery/...", "filename": "my_video.mp4"}'
```

### GET /models — List Models
### GET /health — Health Check
### GET / — Web UI

## Available Models

| Key | Type | Description |
|-----|------|-------------|
| wan-t2v | t2v | Wan 2.1 Text-to-Video 14B (best quality) |
| wan-i2v | i2v | Wan 2.1 Image-to-Video 14B |
| kling | t2v+i2v | Kling v1.6 (versatile) |
| minimax-video | t2v | MiniMax Video-01 |
| animate-diff | t2v | AnimateDiff (fast, stylized) |
| stable-video | i2v | Stable Video Diffusion |

## Calling from Hermes Agent

```bash
# Generate a video
curl -s -X POST https://your-repl.repl.co/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a cat playing piano", "model": "wan-t2v"}'

# Animate an image
curl -s -X POST https://your-repl.repl.co/image-to-video \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://your-image-url.com/cat.jpg"}'
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| REPLICATE_API_TOKEN | Yes | Replicate API token |
| PORT | auto | Server port (Replit sets this) |
| OUTPUT_DIR | generated_videos | Where to save downloaded videos |

## Pricing (Replicate)

Video generation is more expensive than images:
- Wan 2.1 (~14B params): ~$0.10-0.30 per video
- Kling: ~$0.10-0.50 per video
- AnimateDiff: ~$0.02-0.05 per video
- Stable Video Diffusion: ~$0.03-0.10 per video
