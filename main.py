"""
Replit Video Generation API
=============================
A Flask API for AI video generation and motion graphics, designed for Replit.
Supports: Replicate video models, image-to-video, text-to-video.

Call from Hermes or any agent via HTTP POST.

Endpoints:
  POST /generate          - Generate video from text or image
  POST /image-to-video    - Animate a still image
  POST /motion-graphics   - Create programmatic motion graphics (React-style)
  GET  /models            - List available models
  GET  /health            - Health check
  GET  /                  - Web UI for testing
"""

import os
import io
import json
import time
import base64
import hashlib
import tempfile
import requests
from datetime import datetime
from flask import Flask, request, jsonify, send_file, render_template_string

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")
FAL_KEY = os.environ.get("FAL_KEY", "")

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "generated_videos")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------
MODELS = {
    "stable-video": {
        "backend": "replicate",
        "model": "stability-ai/stable-video-diffusion:latest",
        "label": "Stable Video Diffusion (image-to-video)",
        "type": "i2v",
    },
    "animate-diff": {
        "backend": "replicate",
        "model": "lucataco/animate-diff:latest",
        "label": "AnimateDiff (text-to-video)",
        "type": "t2v",
    },
    "kling": {
        "backend": "replicate",
        "model": "kwaivgi/kling-v1.6:latest",
        "label": "Kling v1.6 (text/image-to-video)",
        "type": "t2v+i2v",
    },
    "minimax-video": {
        "backend": "replicate",
        "model": "minimax/video-01:latest",
        "label": "MiniMax Video-01 (text-to-video)",
        "type": "t2v",
    },
    "wan-t2v": {
        "backend": "replicate",
        "model": "wan-ai/wan2.1-t2v-14b:latest",
        "label": "Wan 2.1 Text-to-Video (14B)",
        "type": "t2v",
    },
    "wan-i2v": {
        "backend": "replicate",
        "model": "wan-ai/wan2.1-i2v-480p-14b:latest",
        "label": "Wan 2.1 Image-to-Video (14B)",
        "type": "i2v",
    },
}

# ---------------------------------------------------------------------------
# Backend: Replicate (unified for all video models)
# ---------------------------------------------------------------------------
def replicate_predict(prompt, model, image_url=None, **kwargs):
    """Run a prediction on Replicate and poll for result."""
    if not REPLICATE_API_TOKEN:
        return {"error": "REPLICATE_API_TOKEN not set in Replit Secrets"}

    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
    }

    input_data = {}
    if prompt:
        input_data["prompt"] = prompt
    if image_url:
        input_data["image"] = image_url
    for k, v in kwargs.items():
        if v is not None and k not in ("prompt", "image"):
            input_data[k] = v

    # Start prediction
    resp = requests.post(
        f"https://api.replicate.com/v1/models/{model}/predictions",
        headers=headers,
        json={"input": input_data},
        timeout=15,
    )
    if resp.status_code != 201:
        return {"error": f"Replicate API error: {resp.status_code}", "detail": resp.text}

    prediction = resp.json()
    poll_url = prediction.get("urls", {}).get("get", prediction.get("url", ""))

    # Poll for completion (max 10 minutes for video)
    for _ in range(120):
        time.sleep(5)
        poll_resp = requests.get(poll_url, headers=headers, timeout=10)
        data = poll_resp.json()
        status = data.get("status")
        if status == "succeeded":
            output = data.get("output", "")
            if isinstance(output, str):
                output = [output]
            elif isinstance(output, list) and len(output) > 0:
                # Some models return list of URLs
                pass
            return {"videos": output, "model": model, "backend": "replicate"}
        elif status in ("failed", "canceled"):
            return {"error": f"Generation failed: {data.get('error', 'unknown')}"}

    return {"error": "Generation timed out after 10 minutes"}


def generate_text_to_video(prompt, model_key, duration=4, fps=24,
                           width=512, height=512, **kwargs):
    """Generate video from text prompt."""
    cfg = MODELS.get(model_key, {})
    model = cfg.get("model", MODELS["wan-t2v"]["model"])

    extra = {}
    # Model-specific parameters
    if "wan" in model_key:
        extra["num_frames"] = duration * fps
    elif "kling" in model_key:
        extra["duration"] = str(duration)

    return replicate_predict(prompt=prompt, model=model, **extra)


def generate_image_to_video(image_url, prompt="", model_key="wan-i2v",
                            duration=4, fps=24, **kwargs):
    """Animate a still image into video."""
    cfg = MODELS.get(model_key, {})
    model = cfg.get("model", MODELS["wan-i2v"]["model"])

    extra = {}
    if "wan" in model_key:
        extra["num_frames"] = duration * fps

    return replicate_predict(
        prompt=prompt or "smooth cinematic camera movement",
        model=model,
        image_url=image_url,
        **extra,
    )


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    available = "Yes" if REPLICATE_API_TOKEN else "No (set REPLICATE_API_TOKEN)"
    model_list = "\n".join(
        f'      <option value="{k}">{v["label"]} [{v["type"]}]</option>'
        for k, v in MODELS.items()
    )

    return render_template_string("""
<!DOCTYPE html>
<html><head>
  <title>Replit Video Generation API</title>
  <style>
    body { font-family: system-ui; max-width: 800px; margin: 40px auto; padding: 20px;
           background: #1a1a2e; color: #e0e0e0; }
    h1 { color: #ff6b6b; }
    .card { background: #16213e; padding: 20px; border-radius: 12px; margin: 16px 0; }
    input, select, textarea { width: 100%; padding: 10px; margin: 8px 0;
           background: #0f3460; color: #e0e0e0; border: 1px solid #533483;
           border-radius: 6px; box-sizing: border-box; }
    button { background: #ff6b6b; color: white; border: none; padding: 12px 24px;
             border-radius: 6px; cursor: pointer; font-size: 16px; }
    button:hover { background: #ee5a5a; }
    pre { background: #0f3460; padding: 12px; border-radius: 6px; overflow-x: auto; }
    video { max-width: 100%; border-radius: 8px; margin: 8px 0; }
    .tab { display: inline-block; padding: 8px 16px; cursor: pointer;
           background: #0f3460; border-radius: 6px 6px 0 0; margin-right: 4px; }
    .tab.active { background: #533483; }
    .panel { display: none; } .panel.active { display: block; }
  </style>
</head><body>
  <h1>🎬 Replit Video Generation API</h1>
  <div class="card">
    <p><strong>Replicate API:</strong> {{ available }}</p>
    <p>Set REPLICATE_API_TOKEN in Replit Secrets.</p>
  </div>

  <div class="card">
    <div>
      <span class="tab active" onclick="showTab('t2v')">Text → Video</span>
      <span class="tab" onclick="showTab('i2v')">Image → Video</span>
    </div>

    <div id="t2v" class="panel active">
      <h3>Text to Video</h3>
      <label>Describe the video</label>
      <textarea id="t2v_prompt" rows="3" placeholder="A timelapse of a blooming flower..."></textarea>
      <label>Model</label>
      <select id="t2v_model">{{ models | safe }}</select>
      <div style="display:flex;gap:12px">
        <div style="flex:1"><label>Duration (sec)</label><input id="t2v_dur" type="number" value="4"></div>
      </div>
      <button onclick="doT2V()">Generate Video</button>
    </div>

    <div id="i2v" class="panel">
      <h3>Image to Video</h3>
      <label>Image URL</label>
      <input id="i2v_url" placeholder="https://example.com/image.png">
      <label>Motion prompt (optional)</label>
      <input id="i2v_prompt" placeholder="smooth camera zoom in">
      <label>Model</label>
      <select id="i2v_model">{{ models | safe }}</select>
      <button onclick="doI2V()">Animate Image</button>
    </div>
  </div>

  <div class="card" id="result" style="display:none">
    <h3>Result</h3>
    <div id="videos"></div>
    <pre id="json"></pre>
  </div>

  <div class="card">
    <h3>API Usage</h3>
    <pre># Text to video
curl -X POST https://your-repl.repl.co/generate \\
  -H "Content-Type: application/json" \\
  -d '{"prompt": "ocean waves at sunset", "model": "wan-t2v"}'

# Image to video
curl -X POST https://your-repl.repl.co/image-to-video \\
  -H "Content-Type: application/json" \\
  -d '{"image_url": "https://...", "model": "wan-i2v"}'</pre>
  </div>

  <script>
    function showTab(id) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      event.target.classList.add('active');
    }
    async function doT2V() {
      const btn = event.target; btn.textContent='Generating...'; btn.disabled=true;
      document.getElementById('result').style.display='block';
      document.getElementById('videos').innerHTML='<p>Working (may take 1-5 minutes)...</p>';
      try {
        const r = await fetch('/generate', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({
            prompt: document.getElementById('t2v_prompt').value,
            model: document.getElementById('t2v_model').value,
            duration: parseInt(document.getElementById('t2v_dur').value),
          })
        });
        const d = await r.json();
        document.getElementById('json').textContent = JSON.stringify(d, null, 2);
        let h = '';
        if (d.videos) d.videos.forEach(u => h += '<video controls src="'+u+'"></video>');
        if (d.error) h = '<p style="color:#ff6b6b">'+d.error+'</p>';
        document.getElementById('videos').innerHTML = h;
      } catch(e) { document.getElementById('videos').innerHTML='<p style="color:#ff6b6b">'+e+'</p>'; }
      btn.textContent='Generate Video'; btn.disabled=false;
    }
    async function doI2V() {
      const btn = event.target; btn.textContent='Animating...'; btn.disabled=true;
      document.getElementById('result').style.display='block';
      document.getElementById('videos').innerHTML='<p>Working (may take 1-5 minutes)...</p>';
      try {
        const r = await fetch('/image-to-video', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({
            image_url: document.getElementById('i2v_url').value,
            prompt: document.getElementById('i2v_prompt').value,
            model: document.getElementById('i2v_model').value,
          })
        });
        const d = await r.json();
        document.getElementById('json').textContent = JSON.stringify(d, null, 2);
        let h = '';
        if (d.videos) d.videos.forEach(u => h += '<video controls src="'+u+'"></video>');
        if (d.error) h = '<p style="color:#ff6b6b">'+d.error+'</p>';
        document.getElementById('videos').innerHTML = h;
      } catch(e) { document.getElementById('videos').innerHTML='<p style="color:#ff6b6b">'+e+'</p>'; }
      btn.textContent='Animate Image'; btn.disabled=false;
    }
  </script>
</body></html>
    """, available=available, models=model_list)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "replicate_configured": bool(REPLICATE_API_TOKEN),
        "fal_configured": bool(FAL_KEY),
        "models_count": len(MODELS),
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/models")
def list_models():
    result = {}
    for k, v in MODELS.items():
        result[k] = {**v, "available": bool(REPLICATE_API_TOKEN)}
    return jsonify(result)


@app.route("/generate", methods=["POST"])
def api_generate():
    """Generate video from text prompt.

    Body (JSON):
      prompt (required)  - Text description of the video
      model (optional)   - Model key (default: wan-t2v)
      duration (optional)- Video duration in seconds (default: 4)
      fps (optional)     - Frames per second (default: 24)
    """
    data = request.get_json(force=True)
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    result = generate_text_to_video(
        prompt=prompt,
        model_key=data.get("model", "wan-t2v"),
        duration=data.get("duration", 4),
        fps=data.get("fps", 24),
    )
    return jsonify(result), (200 if "error" not in result else 400)


@app.route("/image-to-video", methods=["POST"])
def api_image_to_video():
    """Animate a still image into video.

    Body (JSON):
      image_url (required) - URL of the source image
      prompt (optional)    - Motion description
      model (optional)     - Model key (default: wan-i2v)
      duration (optional)  - Duration in seconds
    """
    data = request.get_json(force=True)
    image_url = data.get("image_url", "").strip()
    if not image_url:
        return jsonify({"error": "image_url is required"}), 400

    result = generate_image_to_video(
        image_url=image_url,
        prompt=data.get("prompt", ""),
        model_key=data.get("model", "wan-i2v"),
        duration=data.get("duration", 4),
        fps=data.get("fps", 24),
    )
    return jsonify(result), (200 if "error" not in result else 400)


@app.route("/download", methods=["POST"])
def api_download():
    """Download a video URL to local storage and return the file.

    Body (JSON):
      url (required)      - Video URL to download
      filename (optional) - Local filename
    """
    data = request.get_json(force=True)
    url = data.get("url", "")
    if not url:
        return jsonify({"error": "url is required"}), 400

    filename = data.get("filename", f"video_{int(time.time())}.mp4")
    filepath = os.path.join(OUTPUT_DIR, filename)

    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(resp.content)
        return jsonify({
            "saved": filepath,
            "size_bytes": len(resp.content),
            "filename": filename,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Video Generation API on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
