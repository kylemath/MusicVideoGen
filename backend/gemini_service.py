from __future__ import annotations

import base64
import io
import mimetypes
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image

from backend.models import (
    AudioStoryboardPlan,
    ProjectState,
    REQUIRED_MOTION_SUFFIX,
    Shot,
    ShotPromptSchema,
    VeoMode,
)
from backend.storage import WORKSPACE_ROOT

load_dotenv(WORKSPACE_ROOT / ".env", override=False)


def _require_api_key() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to the workspace .env file and restart."
        )


def _sanitize_error(err: Exception) -> str:
    msg = str(err)
    key = os.environ.get("GEMINI_API_KEY")
    if key and len(key) >= 8:
        msg = msg.replace(key, "[REDACTED]")
    msg = re.sub(r"AIza[0-9A-Za-z_\-]{25,}", "[REDACTED]", msg)
    msg = re.sub(r"([?&](?:key|api_key)=)[^&\s\"']+", r"\1[REDACTED]", msg)
    if len(msg) > 450:
        msg = msg[:447] + "..."
    return msg


def _is_retryable_error(err: Exception) -> bool:
    if isinstance(err, errors.APIError):
        code = getattr(err, "code", None)
        if code in (429, 500, 502, 503, 504):
            return True
    lower = str(err).lower()
    return any(
        tok in lower
        for tok in ("429", "rate limit", "resource_exhausted", "quota", "503", "500", "temporarily unavailable", "timeout")
    )


def _sleep_with_cancel(seconds: float, cancel_event: Optional[threading.Event]) -> None:
    if not cancel_event:
        time.sleep(seconds)
        return
    cancel_event.wait(timeout=seconds)


def _run_with_backoff(
    fn: Callable,
    max_retries: int = 4,
    base_delay: float = 2.5,
    cancel_event: Optional[threading.Event] = None,
):
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Batch stopped by user.")
        try:
            return fn()
        except Exception as err:
            last_err = err
            if attempt >= max_retries or not _is_retryable_error(err):
                raise RuntimeError(_sanitize_error(err)) from err
            delay = base_delay * (2 ** attempt) + random.uniform(0.2, 1.2)
            _sleep_with_cancel(delay, cancel_event)
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Batch stopped by user.")
    raise RuntimeError(_sanitize_error(last_err or RuntimeError("Unknown API error")))


def _guess_mime(path: Path, default: str = "image/png") -> str:
    ext = path.suffix.lower()
    if ext == ".mp3":
        return "audio/mp3"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".m4a":
        return "audio/mp4"
    if ext == ".ogg":
        return "audio/ogg"
    if ext == ".flac":
        return "audio/flac"
    mime, _ = mimetypes.guess_type(str(path))
    return mime or default


def _ensure_motion_suffix(motion_prompt: str) -> str:
    text = (motion_prompt or "").strip().rstrip(" .;,")
    if not text:
        return f"Subtle handheld cinematic camera push-in, natural micro-movement, {REQUIRED_MOTION_SUFFIX}"
    lower = text.lower()
    if REQUIRED_MOTION_SUFFIX in lower:
        return text
    text = re.sub(
        r",?\s*no spoken dialogue.*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" .;,")
    return f"{text}, {REQUIRED_MOTION_SUFFIX}"


def _upload_and_wait_active(client: genai.Client, local_path: Path, default_mime: str = "image/png") -> tuple[str, str]:
    uploaded = client.files.upload(file=str(local_path))
    file_name = uploaded.name
    deadline = time.time() + 180
    while True:
        meta = client.files.get(name=file_name)
        state_str = str(getattr(meta, "state", "")).upper()
        if "ACTIVE" in state_str:
            uri = getattr(meta, "uri", None) or getattr(uploaded, "uri", None)
            mime = getattr(meta, "mime_type", None) or _guess_mime(local_path, default_mime)
            if not uri:
                raise RuntimeError(f"Uploaded file '{local_path.name}' became ACTIVE without a URI.")
            return uri, mime
        if "FAILED" in state_str:
            raise RuntimeError(f"Gemini Files API processing failed for '{local_path.name}'.")
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for '{local_path.name}' to become ACTIVE.")
        time.sleep(2.0)


# ---------------------------------------------------------------------------
# Step 0 — Music Generation (Lyria 3.5)
# ---------------------------------------------------------------------------

def generate_music_track(
    prompt: str,
    output_mp3_path: Path,
    instrumental: bool = False,
    model: str = "lyria-3.5",
) -> tuple[Path, str]:
    """
    Step 0: Generates a full-length song using Lyria 3.5 via the Interactions API,
    saving MP3 bytes to output_mp3_path and returning (path, generated_lyrics_text).
    """
    _require_api_key()
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Please enter a music prompt describing the song style, mood, or lyrics.")

    if instrumental and "instrumental" not in clean_prompt.lower():
        clean_prompt = f"{clean_prompt}. Purely instrumental, no vocals or lyrics."

    client = genai.Client(http_options=types.HttpOptions(timeout=300_000, api_version="v1beta"))

    def _call():
        return client.interactions.create(
            model=model or "lyria-3.5",
            input=clean_prompt,
        )

    interaction = _run_with_backoff(_call, max_retries=2)

    lyrics_parts: list[str] = []
    audio_bytes: Optional[bytes] = None

    # Prefer convenience helper if populated, while also capturing interleaved lyrics from steps
    out_audio = getattr(interaction, "output_audio", None)
    if out_audio and getattr(out_audio, "data", None):
        audio_bytes = base64.b64decode(out_audio.data)

    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for block in getattr(step, "content", None) or []:
                btype = getattr(block, "type", None)
                if btype == "audio" and getattr(block, "data", None) and audio_bytes is None:
                    audio_bytes = base64.b64decode(block.data)
                elif btype == "text" and getattr(block, "text", None):
                    lyrics_parts.append(block.text)

    if not audio_bytes:
        raise RuntimeError("Lyria 3.5 completed without returning audio data.")

    output_mp3_path.parent.mkdir(parents=True, exist_ok=True)
    output_mp3_path.write_bytes(audio_bytes)
    lyrics_text = "\n".join(p.strip() for p in lyrics_parts if p.strip())
    return output_mp3_path, lyrics_text


# ---------------------------------------------------------------------------
# Step 1 — Audio Analysis -> Auto Style Bible & Timestamped Shot List
# ---------------------------------------------------------------------------

def analyze_audio_to_storyboard(
    state: ProjectState,
    audio_path: Path,
    available_references: list[str],
    visual_concept: str = "",
    target_clip_sec: int = 6,
) -> AudioStoryboardPlan:
    """
    Step 1: Listens to the project's audio track using gemini-4-hydrogen and generates
    a cohesive Style Bible, Character Bible, and timestamped shot list synced to the music.
    """
    _require_api_key()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio track not found at {audio_path}")

    clip_sec = max(4, min(12, int(target_clip_sec or 6)))
    client = genai.Client(http_options=types.HttpOptions(timeout=240_000))

    file_size = audio_path.stat().st_size
    audio_mime = _guess_mime(audio_path, "audio/mp3")

    if file_size < 14 * 1024 * 1024:
        audio_part = {
            "type": "audio",
            "data": base64.b64encode(audio_path.read_bytes()).decode("utf-8"),
            "mime_type": audio_mime,
        }
    else:
        audio_uri, uploaded_mime = _upload_and_wait_active(client, audio_path, audio_mime)
        audio_part = {
            "type": "audio",
            "uri": audio_uri,
            "mime_type": uploaded_mime,
        }

    system_instruction = (
        "You are an acclaimed Music Video Director and Storyboard Architect. "
        "Listen carefully to the full uploaded song — its tempo, instrumentation, vocal/lyric beats, "
        "energy shifts, intros, verses, choruses, bridges, and outro — and design a complete, cohesive "
        "music video treatment and timestamped shot list.\n"
        f"Break the entire duration of the song into consecutive shots averaging roughly {clip_sec} seconds each "
        "(varying naturally between 4s and 10s to hit real musical transitions cleanly, with no gaps or overlaps, "
        "starting at 0:00 and ending at the song's true end).\n"
        "Every shot's scene_direction should tell a vivid, visual story that builds across the song and avoids "
        "repetitive filler. Enforce a single continuous 16:9 cinematic frame style in the style_bible."
    )

    concept_text = (visual_concept or state.visual_concept or "").strip()
    refs_text = ", ".join(available_references) if available_references else "(None uploaded yet)"
    existing_lyrics = (state.audio_lyrics or "").strip()

    prompt_text = (
        f"Project Name: {state.project_name}\n"
        f"Director's Visual Concept / Idea: {concept_text or 'Invent a memorable, cinematic visual story that fits the song mood and lyrics.'}\n"
        f"Available Reference Images in 01_References/: {refs_text}\n"
        f"Known Lyrics / Music Prompt Context: {existing_lyrics or state.audio_prompt or '(Listen directly to the audio)'}\n"
        f"Target Average Clip Length: ~{clip_sec} seconds per shot.\n\n"
        "Listen to the attached audio track and output the complete structured JSON storyboard plan now."
    )

    def _call():
        interaction = client.interactions.create(
            model=state.settings.text_model or "gemini-4-hydrogen",
            system_instruction=system_instruction,
            input=[
                {"type": "text", "text": prompt_text},
                audio_part,
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": AudioStoryboardPlan.model_json_schema(),
            },
        )
        if not interaction.output_text:
            raise RuntimeError("Gemini returned an empty response while analyzing the audio track.")
        return AudioStoryboardPlan.model_validate_json(interaction.output_text)

    return _run_with_backoff(_call, max_retries=3)


# ---------------------------------------------------------------------------
# Step 2 — Automated Prompt Generator
# ---------------------------------------------------------------------------

def _run_background_interaction(
    client: genai.Client,
    kwargs: dict,
    service_tier: Optional[str] = None,
    poll_interval: float = 5.0,
    max_wait_sec: float = 420.0,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[str], None]] = None,
):
    """
    Runs a long-running interaction (Omni 1.2 Flash video gen / HD polish) with background=True
    and polls client.interactions.get(id) every poll_interval seconds. Eliminates hanging HTTP sockets,
    supports live elapsed-time reporting, and cancels cleanly if the user clicks Stop.
    """
    req_kwargs = dict(kwargs)
    req_kwargs["background"] = True
    req_kwargs["store"] = True

    t0 = time.time()
    initial = _create_interaction_with_tier(client, req_kwargs, service_tier=service_tier, timeout_sec=60.0)
    inter_id = getattr(initial, "id", None)
    status = str(getattr(initial, "status", "") or "").lower()

    if not inter_id or status == "completed":
        return initial
    if status in ("failed", "cancelled"):
        raise RuntimeError(f"Interaction {status}: {getattr(initial, 'error', None)}")

    while True:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Batch stopped by user.")
        elapsed = int(time.time() - t0)
        if elapsed > max_wait_sec:
            raise TimeoutError(f"Timed out after {elapsed}s waiting for Gemini Omni interaction {inter_id}.")
        if on_progress:
            on_progress(f"Omni 1.2 {status or 'in_progress'} ({elapsed}s)...")

        _sleep_with_cancel(poll_interval, cancel_event)
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Batch stopped by user.")

        res = client.interactions.get(inter_id)
        status = str(getattr(res, "status", "") or "").lower()
        if status == "completed":
            return res
        if status in ("failed", "cancelled", "incomplete"):
            raise RuntimeError(f"Interaction {status}: {getattr(res, 'error', None)}")


def _create_interaction_with_tier(
    client: genai.Client,
    kwargs: dict,
    service_tier: Optional[str] = None,
    timeout_sec: Optional[float] = None,
):
    """Calls client.interactions.create with optional service_tier='flex' (50% off) and explicit per-call timeout."""
    req_kwargs = dict(kwargs)
    if timeout_sec is not None:
        req_kwargs["timeout"] = float(timeout_sec)
    if service_tier == "flex":
        req_kwargs["service_tier"] = "flex"
        try:
            return client.interactions.create(**req_kwargs)
        except Exception as err:
            lower = str(err).lower()
            if "service_tier" in lower or "flex" in lower or "not supported" in lower:
                req_kwargs.pop("service_tier", None)
                return client.interactions.create(**req_kwargs)
            raise
    return client.interactions.create(**req_kwargs)


def generate_shot_prompt(
    state: ProjectState,
    shot: Shot,
    available_references: list[str],
    next_shot: Optional[Shot] = None,
    cancel_event: Optional[threading.Event] = None,
    service_tier: Optional[str] = None,
) -> ShotPromptSchema:
    _require_api_key()
    client = genai.Client()

    active_refs = [r for r in state.active_references if r in available_references]
    refs_pool = active_refs if active_refs else available_references

    system_instruction = (
        "You are an expert Music Video Director of Photography and AI Storyboard Prompt Engineer. "
        "Given a project's Style & Character Bible, available reference image filenames, and a timestamped "
        "shot direction, output a strict JSON object with:\n"
        "1. keyframe_prompt: A rich, cohesive, production-ready still image prompt for a SINGLE 16:9 widescreen "
        "cinematic frame. Strictly enforce the Style & Character Bible. Specify camera angle, focal length/lens feel, "
        "lighting, staging, and key props. Explicitly ensure a single continuous full-bleed 16:9 frame with NO split "
        "screens, NO multi-panel grids, NO borders, and NO text overlays.\n"
        "2. recommended_veo_mode: Choose one of 'photo_to_video', 'ingredients_to_video', or 'frames_to_video'. "
        "Use 'photo_to_video' for standard single-keyframe camera/subject motion; 'ingredients_to_video' when multiple "
        "character/location references should actively guide video consistency; 'frames_to_video' when a smooth "
        "transition into the next shot is ideal.\n"
        "3. selected_references: Subset of exact filenames from the provided Available Reference Images list that "
        "depict the characters or locations appearing in this shot (return [] if none apply).\n"
        "4. veo_motion_prompt: Camera movement and subject action ONLY (concise, natural motion verbs, no redundant "
        "static art-style boilerplate). MUST end verbatim with: "
        f"'{REQUIRED_MOTION_SUFFIX}'."
    )

    next_shot_note = ""
    if next_shot:
        next_shot_note = (
            f"\nNext Shot Context (Shot #{next_shot.shot_num:02d}, {next_shot.timestamp}, {next_shot.section}): "
            f"{next_shot.scene_direction}"
        )

    user_prompt = (
        f"Project: {state.project_name}\n\n"
        f"STYLE BIBLE:\n{state.style_bible or 'Cinematic 16:9 widescreen music video frame.'}\n\n"
        f"CHARACTER & LOCATION BIBLE:\n{state.character_bible or '(None specified)'}\n\n"
        f"AVAILABLE REFERENCE IMAGES (choose exact filenames only):\n"
        f"{', '.join(refs_pool) if refs_pool else '(None available)'}\n\n"
        f"CURRENT SHOT:\n"
        f"- Shot Number: {shot.shot_num:02d}\n"
        f"- Timestamp: {shot.timestamp} ({max(1, shot.end_sec - shot.start_sec)}s)\n"
        f"- Song Section: {shot.section}\n"
        f"- Scene Direction: {shot.scene_direction}"
        f"{next_shot_note}\n\n"
        "Generate the structured storyboard JSON now."
    )

    def _call():
        interaction = _create_interaction_with_tier(
            client,
            {
                "model": state.settings.text_model or "gemini-4-hydrogen",
                "system_instruction": system_instruction,
                "input": user_prompt,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ShotPromptSchema.model_json_schema(),
                },
            },
            service_tier=service_tier,
        )
        if not interaction.output_text:
            raise RuntimeError("Gemini returned an empty response for structured prompt generation.")
        return ShotPromptSchema.model_validate_json(interaction.output_text)

    result: ShotPromptSchema = _run_with_backoff(_call, cancel_event=cancel_event)
    result.selected_references = [r for r in result.selected_references if r in available_references]
    result.veo_motion_prompt = _ensure_motion_suffix(result.veo_motion_prompt)
    return result


# ---------------------------------------------------------------------------
# Step 3 — Keyframe Generation (Nano Banana 2.1)
# ---------------------------------------------------------------------------

def generate_keyframe_image(
    state: ProjectState,
    shot: Shot,
    reference_paths: list[Path],
    output_png_path: Path,
    cancel_event: Optional[threading.Event] = None,
    service_tier: Optional[str] = None,
) -> Path:
    _require_api_key()
    if not shot.keyframe_prompt.strip():
        raise ValueError("Shot has no keyframe_prompt. Generate or enter a keyframe prompt first.")

    client = genai.Client(http_options=types.HttpOptions(timeout=180_000))

    attached_paths = [p for p in reference_paths if p.exists()][:14]
    ref_hint = ""
    if attached_paths:
        names = ", ".join(p.name for p in attached_paths)
        ref_hint = (
            f"\n\nReference images attached in order ({names}): preserve character likeness, wardrobe, "
            "and location design faithfully while rendering a brand-new single full-bleed 16:9 cinematic frame "
            "with no split screens, no borders, and no collages."
        )

    full_prompt = shot.keyframe_prompt.strip() + ref_hint
    input_parts: list[dict] = [{"type": "text", "text": full_prompt}]

    for ref_path in attached_paths:
        raw_bytes = ref_path.read_bytes()
        input_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(raw_bytes).decode("utf-8"),
                "mime_type": _guess_mime(ref_path),
            }
        )

    image_size = state.settings.image_size if state.settings.image_size in ("1K", "2K") else "2K"
    image_model = state.settings.image_model or "gemini-nano-banana-2.1"

    def _call():
        interaction = _create_interaction_with_tier(
            client,
            {
                "model": image_model,
                "input": input_parts,
                "response_format": {
                    "type": "image",
                    "aspect_ratio": "16:9",
                    "image_size": image_size,
                },
            },
            service_tier=service_tier,
        )
        out_img = getattr(interaction, "output_image", None)
        if not out_img or not getattr(out_img, "data", None):
            raise RuntimeError("Nano Banana did not return an image in the response.")
        return base64.b64decode(out_img.data)

    raw_image_bytes: bytes = _run_with_backoff(_call, cancel_event=cancel_event)

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_image_bytes)) as img:
        img.save(output_png_path, format="PNG")

    return output_png_path


# ---------------------------------------------------------------------------
# Step 4 — Video Animation (Gemini Omni 1.2 Flash)
# ---------------------------------------------------------------------------

def animate_shot_video(
    state: ProjectState,
    shot: Shot,
    keyframe_path: Path,
    output_mp4_path: Path,
    reference_paths: Optional[list[Path]] = None,
    next_keyframe_path: Optional[Path] = None,
    mode_override: Optional[VeoMode] = None,
    duration_override: Optional[int] = None,
    resolution_override: Optional[str] = None,
    service_tier: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple[Path, Optional[str], int]:
    _require_api_key()
    if not keyframe_path.exists():
        raise FileNotFoundError(f"Approved keyframe not found at {keyframe_path}")

    mode: VeoMode = mode_override or shot.recommended_veo_mode or "photo_to_video"
    raw_duration = duration_override if duration_override is not None else max(3, shot.end_sec - shot.start_sec)
    if mode == "frames_to_video" and next_keyframe_path and next_keyframe_path.exists():
        duration_sec = max(3, min(10, int(raw_duration)))
    else:
        duration_sec = max(3, min(15, int(raw_duration)))

    resolution = resolution_override or state.settings.video_resolution or "720p"
    if resolution not in ("360p", "720p", "1080p", "4k"):
        resolution = "720p"

    video_model = state.settings.video_model or "gemini-omni-1.2-flash"
    client = genai.Client(http_options=types.HttpOptions(timeout=600_000, api_version="v1beta"))

    input_parts: list[dict] = []
    kf_uri, kf_mime = _upload_and_wait_active(client, keyframe_path)
    input_parts.append({"type": "image", "uri": kf_uri, "mime_type": kf_mime})

    motion_text = _ensure_motion_suffix(shot.veo_motion_prompt or shot.scene_direction)

    if mode == "frames_to_video" and next_keyframe_path and next_keyframe_path.exists():
        next_uri, next_mime = _upload_and_wait_active(client, next_keyframe_path)
        input_parts.append({"type": "image", "uri": next_uri, "mime_type": next_mime})
        prompt_text = (
            f"Use the first image as the starting frame and the second image as the final frame, "
            f"transitioning smoothly in a single continuous shot with no scene cuts. {motion_text}"
        )
    elif mode == "ingredients_to_video" and reference_paths:
        valid_refs = [p for p in reference_paths if p.exists()][:5]
        for ref_p in valid_refs:
            r_uri, r_mime = _upload_and_wait_active(client, ref_p)
            input_parts.append({"type": "image", "uri": r_uri, "mime_type": r_mime})
        prompt_text = (
            f"Use the first image as the starting frame, and use the remaining reference images to "
            f"maintain character and location consistency throughout. In a single continuous shot, "
            f"no scene cuts. {motion_text}"
        )
    else:
        prompt_text = (
            f"Use this image as the starting frame. In a single continuous shot, no scene cuts. "
            f"{motion_text}"
        )

    input_parts.append({"type": "text", "text": prompt_text})

    response_format = {
        "type": "video",
        "delivery": "uri",
        "aspect_ratio": "16:9",
        "duration": f"{duration_sec}s",
        "resolution": resolution,
    }

    try:
        interaction = _run_background_interaction(
            client,
            {
                "model": video_model,
                "input": input_parts,
                "response_format": response_format,
            },
            service_tier=service_tier,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
    except InterruptedError:
        raise
    except Exception as err:
        raise RuntimeError(f"Video generation failed: {_sanitize_error(err)}") from err

    output_video = getattr(interaction, "output_video", None)
    if not output_video or not getattr(output_video, "uri", None):
        if output_video and getattr(output_video, "data", None):
            output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
            output_mp4_path.write_bytes(base64.b64decode(output_video.data))
            return output_mp4_path, getattr(interaction, "id", None), duration_sec
        raise RuntimeError("Video model completed without returning a video URI or payload.")

    video_bytes = client.files.download(file=output_video.uri)
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    output_mp4_path.write_bytes(video_bytes)

    return output_mp4_path, getattr(interaction, "id", None), duration_sec


def polish_lipsync_video_omni(
    state: ProjectState,
    input_mp4_path: Path,
    output_mp4_path: Path,
    keyframe_path: Optional[Path] = None,
    lyrics: str = "",
    scene_direction: str = "",
    service_tier: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple[Path, Optional[str]]:
    """
    Video-to-video HD detail restoration pass using Gemini Omni 1.2 Flash:
    Uploads the lip-synced clip (keeping its audio track intact) + optional original keyframe
    reference and instructs Omni to restore crisp high-resolution lip, teeth, beard, and film-grain
    detail while preserving exact lip-sync timing, framing, lighting, and everything else.
    """
    _require_api_key()
    if not input_mp4_path.exists():
        raise FileNotFoundError(f"Clip not found for HD polish: {input_mp4_path}")

    def _log(msg: str) -> None:
        print(f"[HD Polish {input_mp4_path.name}] {msg}", flush=True)
        if on_progress:
            on_progress(msg)

    video_model = state.settings.video_model or "gemini-omni-1.2-flash"
    resolution = state.settings.video_resolution or "720p"
    client = genai.Client(
        http_options=types.HttpOptions(
            timeout=180_000,
            api_version="v1beta",
            retry_options=types.HttpRetryOptions(attempts=2, initial_delay=2.0, max_delay=10.0),
        )
    )

    input_parts: list[dict] = []
    _log("Uploading lip-synced MP4...")
    vid_uri, vid_mime = _upload_and_wait_active(client, input_mp4_path, "video/mp4")
    input_parts.append({"type": "video", "uri": vid_uri, "mime_type": vid_mime})

    ref_clause = ""
    if keyframe_path and keyframe_path.exists():
        _log("Uploading reference keyframe...")
        kf_uri, kf_mime = _upload_and_wait_active(client, keyframe_path, "image/png")
        input_parts.append({"type": "image", "uri": kf_uri, "mime_type": kf_mime})
        ref_clause = (
            " Match the crisp facial texture, skin detail, beard stubble, and film grain from the reference image."
        )

    lyric_hint = (lyrics or "").strip()
    if not lyric_hint and scene_direction:
        quoted = re.findall(r"['\"]([^'\"]{6,})['\"]", scene_direction)
        if quoted:
            lyric_hint = " / ".join(quoted)

    lyric_clause = ""
    if lyric_hint:
        lyric_clause = (
            f" The singer is singing the lyrics: \"{lyric_hint}\" — ensure crisp, natural mouth, lip, "
            "and consonant/vowel articulation locked tightly to the existing audio track and mouth timing without altering or re-singing the audio."
        )

    base_prompt_text = (
        "Sharpen and restore crisp, photorealistic high-definition detail to the singer's mouth, lips, "
        "teeth, and jaw to eliminate any blurriness while keeping the exact lip-sync timing, mouth openings, "
        "camera movement, lighting, original audio track, and everything else completely identical."
        f"{ref_clause} Keep everything else the same."
    )
    prompt_with_lyrics = (
        "Sharpen and restore crisp, photorealistic high-definition detail to the singer's mouth, lips, "
        "teeth, and jaw to eliminate any blurriness while keeping the exact lip-sync timing, mouth openings, "
        "camera movement, lighting, original audio track, and everything else completely identical."
        f"{lyric_clause}{ref_clause} Keep everything else the same."
    )

    def _run_polish(prompt_str: str):
        parts = list(input_parts) + [{"type": "text", "text": prompt_str}]
        return _run_background_interaction(
            client,
            {
                "model": video_model,
                "input": parts,
                "response_format": {
                    "type": "video",
                    "delivery": "uri",
                    "aspect_ratio": "16:9",
                    "resolution": resolution,
                },
            },
            service_tier=service_tier,
            cancel_event=cancel_event,
            on_progress=_log,
        )

    _log("Rendering HD polish via Gemini Omni 1.2 Flash...")
    if lyric_clause:
        try:
            interaction = _run_polish(prompt_with_lyrics)
        except Exception as err:
            lower = str(err).lower()
            if "content_blocked" in lower or "sensitive words" in lower or "prohibited" in lower:
                _log("Lyric prompt blocked — retrying cleanly without lyric text...")
                interaction = _run_polish(base_prompt_text)
            else:
                raise
    else:
        interaction = _run_polish(base_prompt_text)

    output_video = getattr(interaction, "output_video", None)
    if not output_video or (not getattr(output_video, "uri", None) and not getattr(output_video, "data", None)):
        raise RuntimeError(
            "Gemini Omni 1.2 Flash did not return a polished video (note: video-to-video editing has regional restrictions in EEA/UK/CH)."
        )

    _log("Downloading polished MP4...")
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if getattr(output_video, "uri", None):
        video_bytes = client.files.download(file=output_video.uri)
        output_mp4_path.write_bytes(video_bytes)
    else:
        output_mp4_path.write_bytes(base64.b64decode(output_video.data))

    _log("Done!")
    return output_mp4_path, getattr(interaction, "id", None)
