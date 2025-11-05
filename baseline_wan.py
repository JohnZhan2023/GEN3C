import argparse
import base64
import json
import mimetypes
import os
import sys
import time
from typing import Optional
import subprocess

import requests
import yaml


API_BASE = "https://api.siliconflow.cn"
SUBMIT_ENDPOINT = f"{API_BASE}/v1/video/submit"

# Hardcoded API key and model per request
API_KEY = "Bearer sk-peggkmkktzeiwzqxkjowiwwdsdhspqkpllmculzsfstwnpul"
FIXED_MODEL = "Wan-AI/Wan2.2-I2V-A14B"

# Known models and which require an image input
MODELS_REQUIRE_IMAGE = {"Wan-AI/Wan2.2-I2V-A14B"}

DEFAULT_MODEL = FIXED_MODEL


def read_prompt_from_cli(prompt: str) -> str:
    return (prompt or "").strip()


def guess_mime_type_from_path(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    return mime or "image/png"


def path_to_data_url(image_path: str) -> str:
    mime = guess_mime_type_from_path(image_path)
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def normalize_image_arg(image_arg: Optional[str]) -> Optional[str]:
    if not image_arg:
        return None
    value = image_arg.strip()
    if value.startswith("data:image/"):
        return value
    if value.startswith("http://") or value.startswith("https://"):
        return value
    if os.path.isfile(value):
        return path_to_data_url(value)
    return value


def submit_job(api_key: str, payload: dict) -> dict:
    def _format_auth(key: str) -> str:
        return key if str(key).lower().startswith("bearer ") else f"Bearer {key}"
    headers = {
        "Authorization": _format_auth(api_key),
        "Content-Type": "application/json",
    }
    response = requests.post(SUBMIT_ENDPOINT, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    return response.json()


def fetch_video_url_by_request_id(api_key: str, request_id: str, timeout_sec: int = 900, interval_sec: float = 5.0) -> Optional[str]:
    """Use the documented status interface to get the video URL by requestId.
    Reference: https://docs.siliconflow.cn/cn/api-reference/videos/videos_submit
    """
    status_url = f"{API_BASE}/v1/video/status"
    def _format_auth(key: str) -> str:
        return key if str(key).lower().startswith("bearer ") else f"Bearer {key}"
    headers = {
        "Authorization": _format_auth(api_key),
        "Content-Type": "application/json",
    }

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        r = requests.post(status_url, json={"requestId": request_id}, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        status = (data.get("status") or "").lower()
        if status in {"succeed", "success"}:
            # Prefer results.videos[0].url, fallback to data.videos[0].url
            results = data.get("results") or {}
            videos = results.get("videos") or []
            if not videos and isinstance(data.get("data"), dict):
                videos = (data.get("data") or {}).get("videos") or []
            if videos and isinstance(videos, list):
                first = videos[0] or {}
                url = first.get("url") or first.get("video_url")
                if isinstance(url, str):
                    return url
            return None
        if status in {"inqueue", "inprogress", "running", "queued", "processing"}:
            time.sleep(interval_sec)
            continue
        # Any other terminal state
        return None
    return None


def download_file(url: str, output_path: str) -> None:
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def extract_frames_to_dir(video_path: str, frames_dir: str) -> int:
    """Extract frames from video into frames_dir as PNG images.
    Returns the number of frames saved.
    Tries OpenCV first; if unavailable, falls back to ffmpeg.
    """
    os.makedirs(frames_dir, exist_ok=True)
    num_frames = 0
    try:
        import cv2  # type: ignore
        cap = cv2.VideoCapture(video_path)
        success, frame = cap.read()
        while success:
            num_frames += 1
            out_path = os.path.join(frames_dir, f"frame_{num_frames:06d}.png")
            cv2.imwrite(out_path, frame)
            success, frame = cap.read()
        cap.release()
        return num_frames
    except Exception:
        # Fallback to ffmpeg
        pattern = os.path.join(frames_dir, "frame_%06d.png")
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", video_path, pattern
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Count files
            num_frames = sum(1 for name in os.listdir(frames_dir) if name.lower().endswith(".png"))
            return num_frames
        except Exception:
            return 0


def load_config(config_path: str) -> dict:
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit SiliconFlow Wan video job and save the result")
    parser.add_argument("--config", required=True, help="Path to YAML config file (e.g. examples/configs/apple.yaml)")
    parser.add_argument("--max-wait-seconds", type=int, default=900, help="Max seconds to wait for task completion")

    args = parser.parse_args()

    # 加载配置文件
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)
    
    config = load_config(args.config)
    
    # 从配置中提取scene_name
    scene_name = config.get("scene_name")
    if not scene_name:
        print(f"Error: 'scene_name' not found in config file.", file=sys.stderr)
        sys.exit(1)
    
    # 从配置中提取wan_prompt
    optimization_config = config.get("optimization_config", {})
    wan_prompt = optimization_config.get("wan_prompt")
    if not wan_prompt:
        print(f"Error: 'optimization_config.wan_prompt' not found in config file.", file=sys.stderr)
        sys.exit(1)
    
    # 构建图片路径：examples/imgs/{scene_name}/{scene_name}.png
    image_path = os.path.join("examples", "imgs", scene_name, f"{scene_name}.png")
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)
    
    # 输出路径：3d_result/{scene_name}/
    output_dir = os.path.join("3d_result", scene_name)

    api_key = API_KEY

    prompt = wan_prompt.strip()
    image_value = normalize_image_arg(image_path)
    model = DEFAULT_MODEL

    if model in MODELS_REQUIRE_IMAGE and not image_value:
        print(f"Error: Model {model} requires image to be provided.", file=sys.stderr)
        sys.exit(2)

    os.makedirs(output_dir, exist_ok=True)

    # 固定尺寸为1280x704
    image_size = "1280x704"
    
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "image_size": image_size,
    }

    # The API documentation indicates `image` is required for I2V models and accepts either a data URL or an http(s) URL
    if image_value:
        payload["image"] = image_value

    try:
        submit_resp = submit_job(api_key, payload)
    except requests.HTTPError as e:
        print(f"Submit failed: {e} | Response: {getattr(e, 'response', None) and getattr(e.response, 'text', '')}", file=sys.stderr)
        sys.exit(3)
    except Exception as e:
        print(f"Submit failed: {e}", file=sys.stderr)
        sys.exit(3)

    request_id = (
        submit_resp.get("requestId")
        or (submit_resp.get("data") or {}).get("requestId")
    )

    if not request_id:
        print(json.dumps({"status": "unknown", "detail": submit_resp}, ensure_ascii=False))
        sys.exit(0)

    video_url = fetch_video_url_by_request_id(api_key, request_id, timeout_sec=args.max_wait_seconds)
    if not video_url:
        print(json.dumps({"status": "failed", "warning": "No video URL found for requestId", "requestId": request_id}, ensure_ascii=False))
        sys.exit(0)

    filename = os.path.basename(video_url.split("?")[0]) or f"{request_id}.mp4"
    if not os.path.splitext(filename)[1]:
        filename = f"{filename}.mp4"
    asset_dir = os.path.join(output_dir, os.path.splitext(filename)[0])
    os.makedirs(asset_dir, exist_ok=True)
    output_path = os.path.join(asset_dir, filename)
    download_file(video_url, output_path)

    frames_dir = os.path.join(asset_dir, "frames")
    frames_count = extract_frames_to_dir(output_path, frames_dir)

    print(json.dumps({
        "status": "succeeded",
        "video_path": output_path,
        "frames_dir": frames_dir,
        "num_frames": frames_count,
        "requestId": request_id
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()