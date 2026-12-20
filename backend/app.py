from __future__ import annotations

import asyncio
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.gemini_service import (
    analyze_audio_to_storyboard,
    animate_shot_video,
    generate_keyframe_image,
    generate_music_track,
    generate_shot_prompt,
    polish_lipsync_video_omni,
)
from backend.lipsync_service import lipsync_clip_local_mlx, sharpen_clip_local_gfpgan
from backend.models import (
    AnalyzeAudioRequest,
    AnimateShotRequest,
    BatchJobStatus,
    CreateProjectRequest,
    GenerateMusicRequest,
    ImportLooseAudioRequest,
    ProjectUpdateRequest,
    Shot,
    ShotCreateRequest,
    ShotImportRequest,
    ShotUpdateRequest,
    TimelineUpdateRequest,
)
from backend.timeline_service import (
    build_otio_document,
    render_timeline_mp4,
    sync_timeline_from_shots,
    write_otio_file,
)
from backend.storage import (
    AUDIO_EXTS,
    IMAGE_EXTS,
    WORKSPACE_ROOT,
    archive_if_exists,
    build_shot_stem,
    copy_loose_audio_to_project,
    copy_loose_images_to_references,
    ensure_project_dirs,
    export_prompts_csv,
    get_active_project_name,
    get_project_paths,
    list_loose_root_audio,
    list_loose_root_images,
    list_projects,
    list_reference_images,
    load_project_state,
    parse_shot_list_text,
    parse_timestamp_range,
    sanitize_project_name,
    save_project_state,
    set_active_project_name,
)

load_dotenv(WORKSPACE_ROOT / ".env", override=False)

app = FastAPI(title="Music Video Storyboard Studio", version="2.0.0")

STATIC_DIR = WORKSPACE_ROOT / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_BATCH_LOCK = threading.Lock()
_BATCH_STATUS = BatchJobStatus()
_BATCH_CANCEL = threading.Event()
_BATCH_THREAD: Optional[threading.Thread] = None

_ANIM_THREADS: dict[str, threading.Thread] = {}
_AUDIO_THREADS: dict[str, threading.Thread] = {}
_RENDER_THREADS: dict[str, threading.Thread] = {}
_LIPSYNC_THREADS: dict[str, threading.Thread] = {}


def _resolve_project(project: Optional[str]) -> str:
    if project:
        return sanitize_project_name(project)
    return get_active_project_name()


def _find_shot(shots: list[Shot], shot_id: str) -> tuple[int, Shot]:
    for idx, s in enumerate(shots):
        if s.id == shot_id:
            return idx, s
    raise HTTPException(status_code=404, detail=f"Shot '{shot_id}' not found.")


def _build_project_payload(project_name: str) -> dict:
    state = load_project_state(project_name)
    paths = ensure_project_dirs(project_name)
    refs = list_reference_images(project_name)
    loose_imgs = list_loose_root_images(project_name)
    loose_audio = list_loose_root_audio(project_name)
    audio_url = (
        f"/media/{project_name}/00_Audio/{state.audio_filename}"
        if state.audio_filename
        else None
    )
    export_url = (
        f"/media/{project_name}/04_Export/{state.timeline.export_filename}"
        if state.timeline.export_filename and (paths["export"] / state.timeline.export_filename).exists()
        else None
    )
    return {
        "state": state.model_dump(),
        "audio_url": audio_url,
        "export_url": export_url,
        "loose_root_audio": loose_audio,
        "references": refs,
        "loose_root_images": loose_imgs,
        "folders": {
            "root": str(paths["root"]),
            "audio": str(paths["audio"]),
            "references": str(paths["references"]),
            "keyframes": str(paths["keyframes"]),
            "clips": str(paths["clips"]),
            "export": str(paths["export"]),
        },
        "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "projects": list_projects(),
        "active_project": project_name,
    }


@app.on_event("startup")
def _clear_orphaned_running_states():
    """Clear any stale 'running' flags left behind from a previous server process."""
    for proj in list_projects():
        try:
            st = load_project_state(proj)
            changed = False
            if st.audio_gen_status == "running":
                st.audio_gen_status = "idle"
                changed = True
            if st.timeline.render_status == "running":
                st.timeline.render_status = "idle"
                changed = True
            for s in st.shots:
                if s.animation_status == "running":
                    s.animation_status = "completed" if s.clip_filename else "idle"
                    changed = True
                if s.lipsync_status == "running":
                    s.lipsync_status = "completed" if s.lipsync_applied else "idle"
                    changed = True
            if changed:
                save_project_state(st)
        except Exception:
            pass


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/media/{project_name}/{folder}/{filename}")
def serve_media(project_name: str, folder: str, filename: str):
    allowed = {
        "00_Audio": "audio",
        "01_References": "references",
        "02_Keyframes": "keyframes",
        "03_Clips": "clips",
        "04_Export": "export",
    }
    if folder not in allowed:
        raise HTTPException(status_code=400, detail="Invalid media folder.")
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    paths = get_project_paths(project_name)
    target = paths[allowed[folder]] / filename
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")

    return FileResponse(
        str(target),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


# ---------------------------------------------------------------------------
# Multi-project management
# ---------------------------------------------------------------------------

@app.get("/api/projects")
def api_list_projects():
    return {
        "projects": list_projects(),
        "active_project": get_active_project_name(),
    }


@app.post("/api/projects")
def api_create_project(req: CreateProjectRequest):
    try:
        name = set_active_project_name(req.name)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    load_project_state(name)
    return _build_project_payload(name)


@app.post("/api/projects/{project_name}/select")
def api_select_project(project_name: str):
    try:
        name = set_active_project_name(project_name)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    return _build_project_payload(name)


# ---------------------------------------------------------------------------
# Step 0 — Track Upload, Loose Audio Import & Lyria 3.5 Music Generation
# ---------------------------------------------------------------------------

@app.post("/api/audio/upload")
async def api_upload_audio(
    file: UploadFile = File(...),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    fname = Path(file.filename or "").name
    if not fname:
        raise HTTPException(status_code=400, detail="Empty audio filename.")
    ext = Path(fname).suffix.lower()
    if ext not in AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{fname}'. Use MP3, WAV, M4A, OGG, or FLAC.",
        )

    dest = paths["audio"] / fname
    archive_if_exists(dest, paths["audio_archive"])
    content = await file.read()
    dest.write_bytes(content)

    state = load_project_state(project_name)
    state.audio_filename = fname
    state.audio_updated_at = datetime.now().isoformat(timespec="seconds")
    state.audio_gen_status = "completed"
    state.audio_gen_error = None
    save_project_state(state)
    return _build_project_payload(project_name)


@app.post("/api/audio/import-loose")
def api_import_loose_audio(req: ImportLooseAudioRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    try:
        copied_name = copy_loose_audio_to_project(project_name, req.filename)
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err))

    state = load_project_state(project_name)
    state.audio_filename = copied_name
    state.audio_updated_at = datetime.now().isoformat(timespec="seconds")
    state.audio_gen_status = "completed"
    state.audio_gen_error = None
    save_project_state(state)
    return _build_project_payload(project_name)


def _generate_music_worker(project_name: str, prompt: str, instrumental: bool) -> None:
    try:
        state = load_project_state(project_name)
        paths = ensure_project_dirs(project_name)
        out_name = f"{project_name.lower()}_track.mp3"
        out_path = paths["audio"] / out_name
        archive_if_exists(out_path, paths["audio_archive"])

        _, lyrics = generate_music_track(
            prompt=prompt,
            output_mp3_path=out_path,
            instrumental=instrumental,
            model=state.settings.music_model or "lyria-3.5",
        )

        latest = load_project_state(project_name)
        latest.audio_filename = out_name
        latest.audio_prompt = prompt
        if lyrics:
            latest.audio_lyrics = lyrics
        latest.audio_updated_at = datetime.now().isoformat(timespec="seconds")
        latest.audio_gen_status = "completed"
        latest.audio_gen_error = None
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        latest.audio_gen_status = "failed"
        latest.audio_gen_error = str(err)
        save_project_state(latest)
    finally:
        _AUDIO_THREADS.pop(project_name, None)


@app.post("/api/audio/generate")
def api_generate_audio(req: GenerateMusicRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Enter a music prompt first.")

    existing = _AUDIO_THREADS.get(project_name)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Music generation is already running for this project.")

    state = load_project_state(project_name)
    state.audio_prompt = req.prompt.strip()
    state.audio_gen_status = "running"
    state.audio_gen_error = None
    save_project_state(state)

    t = threading.Thread(
        target=_generate_music_worker,
        args=(project_name, req.prompt.strip(), req.instrumental),
        daemon=True,
    )
    _AUDIO_THREADS[project_name] = t
    t.start()
    return _build_project_payload(project_name)


@app.get("/api/audio/status")
def api_audio_status(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    return {
        "audio_gen_status": state.audio_gen_status,
        "audio_gen_error": state.audio_gen_error,
        "audio_filename": state.audio_filename,
        "audio_lyrics": state.audio_lyrics,
        "audio_updated_at": state.audio_updated_at,
        "audio_url": f"/media/{project_name}/00_Audio/{state.audio_filename}" if state.audio_filename else None,
    }


@app.post("/api/audio/analyze")
async def api_analyze_audio(req: AnalyzeAudioRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    paths = ensure_project_dirs(project_name)

    if not state.audio_filename:
        raise HTTPException(status_code=400, detail="Upload or generate an audio track in Step 0 first.")
    audio_path = paths["audio"] / state.audio_filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file missing from 00_Audio/.")

    available_refs = [r["filename"] for r in list_reference_images(project_name)]

    try:
        plan = await asyncio.to_thread(
            analyze_audio_to_storyboard,
            state,
            audio_path,
            available_refs,
            req.visual_concept,
            req.target_clip_sec,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))

    latest = load_project_state(project_name)
    if req.visual_concept.strip():
        latest.visual_concept = req.visual_concept.strip()
    latest.style_bible = plan.style_bible
    latest.character_bible = plan.character_bible
    if plan.lyrics_or_summary and not latest.audio_lyrics.strip():
        latest.audio_lyrics = plan.lyrics_or_summary

    start_num = 1 if req.replace_existing else (max((s.shot_num for s in latest.shots), default=0) + 1)
    generated_shots: list[Shot] = []
    for i, ps in enumerate(plan.shots):
        start_s, end_s, norm_ts = parse_timestamp_range(ps.timestamp)
        generated_shots.append(
            Shot(
                id=uuid.uuid4().hex[:10],
                shot_num=start_num + i,
                timestamp=norm_ts,
                start_sec=start_s,
                end_sec=end_s,
                section=ps.section or "Scene",
                scene_direction=ps.scene_direction,
                is_singing=bool(getattr(ps, "is_singing", False)),
                lyrics=str(getattr(ps, "lyrics", "") or ""),
                selected_references=list(latest.active_references),
            )
        )

    if req.replace_existing:
        latest.shots = generated_shots
    else:
        latest.shots.extend(generated_shots)

    save_project_state(latest)
    return _build_project_payload(project_name)


# ---------------------------------------------------------------------------
# Step 1 — Project, Bible, References & Shot List Manager
# ---------------------------------------------------------------------------

@app.get("/api/project")
def api_get_project(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    return _build_project_payload(project_name)


@app.put("/api/project")
def api_update_project(req: ProjectUpdateRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    if req.visual_concept is not None:
        state.visual_concept = req.visual_concept
    if req.audio_prompt is not None:
        state.audio_prompt = req.audio_prompt
    if req.audio_lyrics is not None:
        state.audio_lyrics = req.audio_lyrics
    if req.style_bible is not None:
        state.style_bible = req.style_bible
    if req.character_bible is not None:
        state.character_bible = req.character_bible
    if req.active_references is not None:
        available = {r["filename"] for r in list_reference_images(project_name)}
        state.active_references = [r for r in req.active_references if r in available]
    if req.settings is not None:
        state.settings = req.settings
    save_project_state(state)
    return _build_project_payload(project_name)


@app.get("/api/references")
def api_list_references(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    return {
        "references": list_reference_images(project_name),
        "loose_root_images": list_loose_root_images(project_name),
    }


@app.post("/api/references/upload")
async def api_upload_references(
    files: list[UploadFile] = File(...),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    state = load_project_state(project_name)
    uploaded_names: list[str] = []

    for upload in files:
        fname = Path(upload.filename or "").name
        if not fname:
            continue
        ext = Path(fname).suffix.lower()
        if ext not in IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format '{fname}'. Use PNG, JPG, JPEG, or WEBP.",
            )
        content = await upload.read()
        dest = paths["references"] / fname
        dest.write_bytes(content)
        uploaded_names.append(fname)
        if fname not in state.active_references:
            state.active_references.append(fname)

    save_project_state(state)
    payload = _build_project_payload(project_name)
    payload["uploaded"] = uploaded_names
    return payload


@app.post("/api/references/import-loose")
def api_import_loose_references(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    copied = copy_loose_images_to_references(project_name)
    state = load_project_state(project_name)
    for fname in copied:
        if fname not in state.active_references:
            state.active_references.append(fname)
    save_project_state(state)
    payload = _build_project_payload(project_name)
    payload["copied"] = copied
    return payload


@app.post("/api/shots/import")
def api_import_shots(req: ShotImportRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    start_num = 1 if req.replace_existing else (max((s.shot_num for s in state.shots), default=0) + 1)
    new_shots = parse_shot_list_text(
        req.raw_text,
        starting_shot_num=start_num,
        default_refs=state.active_references,
    )
    if not new_shots:
        raise HTTPException(status_code=400, detail="No valid shots found in pasted text.")

    if req.replace_existing:
        state.shots = new_shots
    else:
        state.shots.extend(new_shots)

    save_project_state(state)
    return _build_project_payload(project_name)


@app.post("/api/shots")
def api_create_shot(req: ShotCreateRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    next_num = req.shot_num if req.shot_num is not None else (max((s.shot_num for s in state.shots), default=0) + 1)
    start_s, end_s, norm_ts = parse_timestamp_range(req.timestamp)
    shot = Shot(
        id=uuid.uuid4().hex[:10],
        shot_num=next_num,
        timestamp=norm_ts,
        start_sec=start_s,
        end_sec=end_s,
        section=req.section or "Scene",
        scene_direction=req.scene_direction,
        selected_references=list(req.selected_references)
        if req.selected_references is not None
        else list(state.active_references),
    )
    state.shots.append(shot)
    state.shots.sort(key=lambda s: s.shot_num)
    save_project_state(state)
    return {"shot": shot.model_dump(), "project": _build_project_payload(project_name)}


@app.put("/api/shots/{shot_id}")
def api_update_shot(shot_id: str, req: ShotUpdateRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)

    if req.shot_num is not None:
        shot.shot_num = max(1, int(req.shot_num))
    if req.timestamp is not None:
        start_s, end_s, norm_ts = parse_timestamp_range(req.timestamp)
        shot.timestamp = norm_ts
        shot.start_sec = start_s
        shot.end_sec = end_s
    if req.section is not None:
        shot.section = req.section
    if req.scene_direction is not None:
        shot.scene_direction = req.scene_direction
    if req.is_singing is not None:
        shot.is_singing = req.is_singing
    if req.lyrics is not None:
        shot.lyrics = req.lyrics
    if req.keyframe_prompt is not None:
        shot.keyframe_prompt = req.keyframe_prompt
    if req.recommended_veo_mode is not None:
        shot.recommended_veo_mode = req.recommended_veo_mode
    if req.selected_references is not None:
        shot.selected_references = req.selected_references
    if req.veo_motion_prompt is not None:
        shot.veo_motion_prompt = req.veo_motion_prompt
    if req.keyframe_approved is not None:
        shot.keyframe_approved = req.keyframe_approved

    state.shots.sort(key=lambda s: s.shot_num)
    save_project_state(state)
    return {"shot": shot.model_dump()}


@app.delete("/api/shots/{shot_id}")
def api_delete_shot(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    idx, _ = _find_shot(state.shots, shot_id)
    state.shots.pop(idx)
    save_project_state(state)
    return _build_project_payload(project_name)


# ---------------------------------------------------------------------------
# Step 2 — Automated Prompt Generator & CSV Export
# ---------------------------------------------------------------------------

def _generate_prompt_for_shot_sync(
    project_name: str,
    shot_id: str,
    cancel_event: Optional[threading.Event] = None,
    service_tier: Optional[str] = None,
) -> Shot:
    state = load_project_state(project_name)
    idx, shot = _find_shot(state.shots, shot_id)
    next_shot = state.shots[idx + 1] if idx + 1 < len(state.shots) else None
    available_refs = [r["filename"] for r in list_reference_images(project_name)]

    result = generate_shot_prompt(
        state=state,
        shot=shot,
        available_references=available_refs,
        next_shot=next_shot,
        cancel_event=cancel_event,
        service_tier=service_tier,
    )

    latest = load_project_state(project_name)
    _, target_shot = _find_shot(latest.shots, shot_id)
    target_shot.keyframe_prompt = result.keyframe_prompt
    target_shot.recommended_veo_mode = result.recommended_veo_mode
    target_shot.selected_references = result.selected_references
    target_shot.veo_motion_prompt = result.veo_motion_prompt
    save_project_state(latest)
    return target_shot


@app.post("/api/shots/{shot_id}/generate-prompt")
async def api_generate_shot_prompt(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    try:
        updated = await asyncio.to_thread(_generate_prompt_for_shot_sync, project_name, shot_id)
        return {"shot": updated.model_dump()}
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.get("/api/export/prompts.csv")
def api_export_prompts_csv(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    csv_text = export_prompts_csv(state)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{project_name}_prompts.csv"'},
    )


# ---------------------------------------------------------------------------
# Step 3 — Automated Keyframe Generator & Auto-Saver
# ---------------------------------------------------------------------------

def _generate_keyframe_for_shot_sync(
    project_name: str,
    shot_id: str,
    cancel_event: Optional[threading.Event] = None,
    service_tier: Optional[str] = None,
    auto_approve: bool = False,
) -> Shot:
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)
    paths = ensure_project_dirs(project_name)

    if not shot.keyframe_prompt.strip():
        raise ValueError(f"Shot #{shot.shot_num:02d} has no keyframe prompt yet.")

    ref_paths = [
        paths["references"] / fname
        for fname in shot.selected_references
        if (paths["references"] / fname).exists()
    ]

    stem = build_shot_stem(shot.shot_num, shot.start_sec, shot.end_sec)
    filename = f"{stem}.png"
    target_path = paths["keyframes"] / filename

    archive_if_exists(target_path, paths["keyframes_archive"])
    if shot.keyframe_filename and shot.keyframe_filename != filename:
        old_path = paths["keyframes"] / shot.keyframe_filename
        archive_if_exists(old_path, paths["keyframes_archive"])

    generate_keyframe_image(
        state=state,
        shot=shot,
        reference_paths=ref_paths,
        output_png_path=target_path,
        cancel_event=cancel_event,
        service_tier=service_tier,
    )

    latest = load_project_state(project_name)
    _, target_shot = _find_shot(latest.shots, shot_id)
    target_shot.keyframe_filename = filename
    target_shot.keyframe_approved = bool(auto_approve)
    target_shot.keyframe_updated_at = datetime.now().isoformat(timespec="seconds")
    target_shot.animation_error = None
    save_project_state(latest)
    return target_shot


@app.post("/api/shots/{shot_id}/generate-keyframe")
async def api_generate_shot_keyframe(
    shot_id: str,
    auto_approve: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    try:
        updated = await asyncio.to_thread(
            _generate_keyframe_for_shot_sync,
            project_name,
            shot_id,
            None,
            None,
            auto_approve,
        )
        return {"shot": updated.model_dump()}
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/shots/{shot_id}/approve")
def api_toggle_approve(
    shot_id: str,
    approved: bool = Query(default=True),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)
    if approved and not shot.keyframe_filename:
        raise HTTPException(status_code=400, detail="Generate a keyframe before approving.")
    shot.keyframe_approved = approved
    save_project_state(state)
    return {"shot": shot.model_dump()}


@app.post("/api/shots/approve-all")
def api_approve_all_generated(
    approved: bool = Query(default=True),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    count = 0
    for shot in state.shots:
        if shot.keyframe_filename:
            if shot.keyframe_approved != approved:
                shot.keyframe_approved = approved
                count += 1
    save_project_state(state)
    payload = _build_project_payload(project_name)
    payload["updated_count"] = count
    return payload


# ---------------------------------------------------------------------------
# Sequential Batch Runner (Prompts & Keyframes)
# ---------------------------------------------------------------------------

def _run_batch_worker(project_name: str, job_type: str, shot_ids: list[str]) -> None:
    global _BATCH_STATUS
    try:
        initial_state = load_project_state(project_name)
        tier = initial_state.settings.batch_service_tier or "flex"
        tier_tag = " [Flex 50% off]" if tier == "flex" else ""

        for idx, sid in enumerate(shot_ids):
            if _BATCH_CANCEL.is_set():
                with _BATCH_LOCK:
                    _BATCH_STATUS.current_message = "Stopped by user."
                break

            state = load_project_state(project_name)
            shot = next((s for s in state.shots if s.id == sid), None)
            if not shot:
                continue

            with _BATCH_LOCK:
                _BATCH_STATUS.current_shot_num = shot.shot_num
                action_label = (
                    "Generating prompt"
                    if job_type == "prompts"
                    else "Generating keyframe"
                    if job_type == "keyframes"
                    else "Animating video clip"
                    if job_type == "clips"
                    else "Lip-syncing clip (Apple MLX)"
                    if job_type == "lipsync"
                    else "Local HD Sharpening (GFPGAN $0)"
                    if job_type == "sharpen_local"
                    else "HD Polishing clip (Omni 1.2)"
                )
                use_tier_tag = tier_tag if job_type not in ("lipsync", "polish", "sharpen_local") else ""
                _BATCH_STATUS.current_message = (
                    f"{action_label} for Shot #{shot.shot_num:02d} ({idx + 1}/{len(shot_ids)}){use_tier_tag}..."
                )

            try:
                if job_type == "prompts":
                    _generate_prompt_for_shot_sync(
                        project_name, sid, cancel_event=_BATCH_CANCEL, service_tier=tier
                    )
                elif job_type == "keyframes":
                    _generate_keyframe_for_shot_sync(
                        project_name, sid, cancel_event=_BATCH_CANCEL, service_tier=tier
                    )
                elif job_type == "clips":
                    def _on_clip_prog(msg: str, sn=shot.shot_num, i=idx, tot=len(shot_ids)):
                        with _BATCH_LOCK:
                            _BATCH_STATUS.current_message = f"Shot #{sn:02d} ({i + 1}/{tot}): {msg}"

                    _animate_shot_worker(
                        project_name,
                        sid,
                        AnimateShotRequest(),
                        service_tier=tier,
                        raise_on_error=True,
                        cancel_event=_BATCH_CANCEL,
                        on_progress=_on_clip_prog,
                    )
                elif job_type == "lipsync":
                    _lipsync_shot_worker(project_name, sid, raise_on_error=True)
                elif job_type == "sharpen_local":
                    _sharpen_local_shot_worker(project_name, sid, raise_on_error=True)
                else:
                    def _on_prog(msg: str, sn=shot.shot_num, i=idx, tot=len(shot_ids)):
                        with _BATCH_LOCK:
                            _BATCH_STATUS.current_message = f"Shot #{sn:02d} ({i + 1}/{tot}): {msg}"

                    _polish_shot_worker(
                        project_name,
                        sid,
                        service_tier="standard",
                        raise_on_error=True,
                        cancel_event=_BATCH_CANCEL,
                        on_progress=_on_prog,
                    )
                with _BATCH_LOCK:
                    _BATCH_STATUS.completed += 1
            except InterruptedError:
                with _BATCH_LOCK:
                    _BATCH_STATUS.current_message = "Stopped by user."
                break
            except Exception as err:
                with _BATCH_LOCK:
                    _BATCH_STATUS.failed += 1
                    _BATCH_STATUS.errors.append(f"Shot #{shot.shot_num:02d}: {err}")
    finally:
        with _BATCH_LOCK:
            _BATCH_STATUS.running = False
            if not _BATCH_CANCEL.is_set():
                _BATCH_STATUS.current_message = (
                    f"Finished: {_BATCH_STATUS.completed} succeeded, {_BATCH_STATUS.failed} failed."
                )


def _start_batch(project_name: str, job_type: str, shot_ids: list[str]) -> BatchJobStatus:
    global _BATCH_STATUS, _BATCH_THREAD
    with _BATCH_LOCK:
        if _BATCH_STATUS.running:
            raise HTTPException(status_code=409, detail="A batch job is already running.")
        if not shot_ids:
            raise HTTPException(status_code=400, detail="No eligible shots to process.")
        _BATCH_CANCEL.clear()
        _BATCH_STATUS = BatchJobStatus(
            running=True,
            job_type=job_type,
            project_name=project_name,
            total=len(shot_ids),
            completed=0,
            failed=0,
            current_shot_num=None,
            current_message="Starting batch...",
            stop_requested=False,
            errors=[],
        )
        _BATCH_THREAD = threading.Thread(
            target=_run_batch_worker,
            args=(project_name, job_type, shot_ids),
            daemon=True,
        )
        _BATCH_THREAD.start()
        return _BATCH_STATUS.model_copy()


@app.post("/api/batch/prompts")
def api_batch_prompts(
    only_missing: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if (not only_missing or not s.keyframe_prompt.strip())
    ]
    return _start_batch(project_name, "prompts", targets).model_dump()


@app.post("/api/batch/keyframes")
def api_batch_keyframes(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if not s.keyframe_approved and s.keyframe_prompt.strip()
    ]
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No unapproved shots with keyframe prompts found. Generate prompts first.",
        )
    return _start_batch(project_name, "keyframes", targets).model_dump()


@app.post("/api/batch/clips")
def api_batch_clips(
    include_existing: bool = Query(default=False),
    limit: Optional[int] = Query(default=None, ge=1),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if s.keyframe_approved and s.keyframe_filename and (include_existing or not s.clip_filename)
    ]
    if limit is not None:
        targets = targets[:limit]
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No approved shots awaiting video animation. Approve keyframes in Step 3 first.",
        )
    return _start_batch(project_name, "clips", targets).model_dump()


@app.post("/api/batch/lipsync")
def api_batch_lipsync(
    include_existing: bool = Query(default=False),
    only_singing: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    if not state.audio_filename:
        raise HTTPException(status_code=400, detail="Load your master MP3 in Step 0 first.")
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if s.clip_filename
        and (include_existing or not s.lipsync_applied)
        and (not only_singing or s.is_singing)
    ]
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No eligible animated clips awaiting lip-sync.",
        )
    return _start_batch(project_name, "lipsync", targets).model_dump()


@app.post("/api/batch/sharpen-local")
def api_batch_sharpen_local(
    include_existing: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if s.clip_filename and s.lipsync_applied and (include_existing or not s.hd_polished)
    ]
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No lip-synced clips awaiting local HD sharpening.",
        )
    return _start_batch(project_name, "sharpen_local", targets).model_dump()


@app.post("/api/batch/polish")
def api_batch_polish(
    include_existing: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    targets = [
        s.id
        for s in sorted(state.shots, key=lambda x: x.shot_num)
        if s.clip_filename and s.lipsync_applied and (include_existing or not s.hd_polished)
    ]
    if not targets:
        raise HTTPException(
            status_code=400,
            detail="No lip-synced clips awaiting HD Polish. Lip-sync clips first.",
        )
    return _start_batch(project_name, "polish", targets).model_dump()


@app.post("/api/batch/stop")
def api_batch_stop():
    with _BATCH_LOCK:
        _BATCH_CANCEL.set()
        _BATCH_STATUS.stop_requested = True
        _BATCH_STATUS.current_message = "Stopping after current step..."
        return _BATCH_STATUS.model_dump()


@app.get("/api/batch/status")
def api_batch_status():
    with _BATCH_LOCK:
        return _BATCH_STATUS.model_dump()


# ---------------------------------------------------------------------------
# Step 4 — Video Animation (Gemini Omni 1.2 Flash)
# ---------------------------------------------------------------------------

def _animate_shot_worker(
    project_name: str,
    shot_id: str,
    req: AnimateShotRequest,
    service_tier: Optional[str] = None,
    raise_on_error: bool = False,
    cancel_event: Optional[threading.Event] = None,
    on_progress=None,
) -> None:
    try:
        state = load_project_state(project_name)
        idx, shot = _find_shot(state.shots, shot_id)
        paths = ensure_project_dirs(project_name)

        if not shot.keyframe_filename:
            raise RuntimeError("Shot has no keyframe image.")

        shot.animation_status = "running"
        shot.animation_error = None
        save_project_state(state)

        kf_path = paths["keyframes"] / shot.keyframe_filename
        ref_paths = [
            paths["references"] / fname
            for fname in shot.selected_references
            if (paths["references"] / fname).exists()
        ]

        next_kf_path: Optional[Path] = None
        if idx + 1 < len(state.shots) and state.shots[idx + 1].keyframe_filename:
            candidate = paths["keyframes"] / state.shots[idx + 1].keyframe_filename
            if candidate.exists():
                next_kf_path = candidate

        stem = build_shot_stem(shot.shot_num, shot.start_sec, shot.end_sec)
        clip_filename = f"{stem}.mp4"
        clip_path = paths["clips"] / clip_filename

        archive_if_exists(clip_path, paths["clips_archive"])
        if shot.clip_filename and shot.clip_filename != clip_filename:
            archive_if_exists(paths["clips"] / shot.clip_filename, paths["clips_archive"])

        _, interaction_id, duration_sec = animate_shot_video(
            state=state,
            shot=shot,
            keyframe_path=kf_path,
            output_mp4_path=clip_path,
            reference_paths=ref_paths,
            next_keyframe_path=next_kf_path,
            mode_override=req.mode,
            duration_override=req.duration_sec,
            resolution_override=req.resolution,
            service_tier=service_tier,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )

        latest = load_project_state(project_name)
        _, updated_shot = _find_shot(latest.shots, shot_id)
        updated_shot.clip_filename = clip_filename
        updated_shot.clip_updated_at = datetime.now().isoformat(timespec="seconds")
        updated_shot.clip_interaction_id = interaction_id
        updated_shot.clip_duration_sec = duration_sec
        updated_shot.animation_status = "completed"
        updated_shot.animation_error = None
        updated_shot.lipsync_applied = False
        updated_shot.hd_polished = False
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        for s in latest.shots:
            if s.id == shot_id:
                s.animation_status = "failed"
                s.animation_error = str(err)
                break
        save_project_state(latest)
        if raise_on_error:
            raise
    finally:
        _ANIM_THREADS.pop(f"{project_name}:{shot_id}", None)


@app.post("/api/shots/{shot_id}/animate")
def api_animate_shot(
    shot_id: str,
    req: Optional[AnimateShotRequest] = None,
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)

    if not shot.keyframe_filename:
        raise HTTPException(status_code=400, detail="Generate and approve a keyframe first.")
    if not shot.keyframe_approved:
        raise HTTPException(status_code=400, detail="Approve the keyframe before animating this shot.")

    key = f"{project_name}:{shot_id}"
    existing = _ANIM_THREADS.get(key)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Animation is already running for this shot.")

    shot.animation_status = "running"
    shot.animation_error = None
    save_project_state(state)

    body = req or AnimateShotRequest()
    t = threading.Thread(
        target=_animate_shot_worker,
        args=(project_name, shot_id, body),
        daemon=True,
    )
    _ANIM_THREADS[key] = t
    t.start()
    return {"shot": shot.model_dump()}


@app.get("/api/shots/{shot_id}/animation-status")
def api_animation_status(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)
    clip_url = (
        f"/media/{project_name}/03_Clips/{shot.clip_filename}"
        if shot.clip_filename
        else None
    )
    return {
        "shot_id": shot.id,
        "animation_status": shot.animation_status,
        "animation_error": shot.animation_error,
        "clip_filename": shot.clip_filename,
        "clip_url": clip_url,
        "clip_duration_sec": shot.clip_duration_sec,
        "clip_updated_at": shot.clip_updated_at,
    }


# ---------------------------------------------------------------------------
# Step 4b — Local Apple Silicon MLX Lip-Sync (Demucs MLX + MuseTalk 1.5 MLX)
# ---------------------------------------------------------------------------

def _lipsync_shot_worker(project_name: str, shot_id: str, raise_on_error: bool = False) -> None:
    try:
        paths = ensure_project_dirs(project_name)
        state = load_project_state(project_name)
        _, shot = _find_shot(state.shots, shot_id)

        if not shot.clip_filename:
            raise RuntimeError("Animate this shot into an MP4 clip first.")
        if not state.audio_filename:
            raise RuntimeError("Upload or generate a master audio track in Step 0 first.")

        shot.lipsync_status = "running"
        shot.lipsync_error = None
        save_project_state(state)

        clip_path = paths["clips"] / shot.clip_filename
        audio_path = paths["audio"] / state.audio_filename
        if not clip_path.exists():
            raise FileNotFoundError(f"Clip file missing: {shot.clip_filename}")

        # Preserve pristine pre-sync original in 03_Clips/originals/ so re-syncing never blurs cumulatively
        originals_dir = paths["clips"] / "originals"
        originals_dir.mkdir(parents=True, exist_ok=True)
        original_clip = originals_dir / shot.clip_filename
        if not original_clip.exists():
            import shutil
            shutil.copy2(clip_path, original_clip)

        # Write to temporary output first, reading from the sharp original clip!
        tmp_out = paths["clips"] / f".tmp_lipsync_{shot.clip_filename}"
        lipsync_clip_local_mlx(
            clip_mp4_path=original_clip,
            master_audio_path=audio_path,
            audio_dir=paths["audio"],
            start_sec=float(shot.start_sec),
            end_sec=float(shot.end_sec),
            output_mp4_path=tmp_out,
        )

        archive_if_exists(clip_path, paths["clips_archive"])
        tmp_out.replace(clip_path)

        latest = load_project_state(project_name)
        _, updated_shot = _find_shot(latest.shots, shot_id)
        updated_shot.lipsync_applied = True
        updated_shot.hd_polished = False
        updated_shot.lipsync_status = "completed"
        updated_shot.lipsync_error = None
        updated_shot.clip_updated_at = datetime.now().isoformat(timespec="seconds")

        # Auto-mute A2 SFX for lip-synced clips on Step 5 timeline so A1 Master MP3 doesn't double
        for tl_clip in latest.timeline.clips:
            if tl_clip.shot_id == shot_id:
                tl_clip.mute_sfx = True
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        for s in latest.shots:
            if s.id == shot_id:
                s.lipsync_status = "failed"
                s.lipsync_error = str(err)
                break
        save_project_state(latest)
        if raise_on_error:
            raise
    finally:
        _LIPSYNC_THREADS.pop(f"{project_name}:{shot_id}", None)


@app.post("/api/shots/{shot_id}/lipsync")
def api_lipsync_shot(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)

    if not shot.clip_filename:
        raise HTTPException(status_code=400, detail="Animate this shot in Step 4 before running Lip-Sync.")
    if not state.audio_filename:
        raise HTTPException(status_code=400, detail="Load your master MP3 in Step 0 first.")

    key = f"{project_name}:{shot_id}"
    existing = _LIPSYNC_THREADS.get(key)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Lip-sync is already running for this shot.")

    shot.lipsync_status = "running"
    shot.lipsync_error = None
    save_project_state(state)

    t = threading.Thread(target=_lipsync_shot_worker, args=(project_name, shot_id), daemon=True)
    _LIPSYNC_THREADS[key] = t
    t.start()
    return {"shot": shot.model_dump()}


@app.get("/api/shots/{shot_id}/lipsync-status")
def api_lipsync_status(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)
    return {
        "shot_id": shot.id,
        "lipsync_status": shot.lipsync_status,
        "lipsync_error": shot.lipsync_error,
        "lipsync_applied": shot.lipsync_applied,
        "hd_polished": shot.hd_polished,
        "clip_filename": shot.clip_filename,
        "clip_updated_at": shot.clip_updated_at,
    }


def _sharpen_local_shot_worker(
    project_name: str,
    shot_id: str,
    raise_on_error: bool = False,
) -> None:
    try:
        paths = ensure_project_dirs(project_name)
        state = load_project_state(project_name)
        _, shot = _find_shot(state.shots, shot_id)

        if not shot.clip_filename:
            raise RuntimeError("No video clip to sharpen.")

        shot.lipsync_status = "running"
        shot.lipsync_error = None
        save_project_state(state)

        clip_path = paths["clips"] / shot.clip_filename
        tmp_out = paths["clips"] / f".tmp_gfpgan_{shot.clip_filename}"
        sharpen_clip_local_gfpgan(clip_mp4_path=clip_path, output_mp4_path=tmp_out)

        archive_if_exists(clip_path, paths["clips_archive"])
        tmp_out.replace(clip_path)

        latest = load_project_state(project_name)
        _, updated_shot = _find_shot(latest.shots, shot_id)
        updated_shot.hd_polished = True
        updated_shot.lipsync_status = "completed"
        updated_shot.lipsync_error = None
        updated_shot.clip_updated_at = datetime.now().isoformat(timespec="seconds")
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        for s in latest.shots:
            if s.id == shot_id:
                s.lipsync_status = "failed"
                s.lipsync_error = str(err)
                break
        save_project_state(latest)
        if raise_on_error:
            raise
    finally:
        _LIPSYNC_THREADS.pop(f"{project_name}:{shot_id}", None)


@app.post("/api/shots/{shot_id}/sharpen-local")
def api_sharpen_local_shot(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)

    if not shot.clip_filename:
        raise HTTPException(status_code=400, detail="Generate and lip-sync a clip first.")

    key = f"{project_name}:{shot_id}"
    existing = _LIPSYNC_THREADS.get(key)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Lip-sync or sharpening is already running for this shot.")

    shot.lipsync_status = "running"
    shot.lipsync_error = None
    save_project_state(state)

    t = threading.Thread(target=_sharpen_local_shot_worker, args=(project_name, shot_id), daemon=True)
    _LIPSYNC_THREADS[key] = t
    t.start()
    return {"shot": shot.model_dump()}


def _polish_shot_worker(
    project_name: str,
    shot_id: str,
    service_tier: Optional[str] = None,
    raise_on_error: bool = False,
    cancel_event: Optional[threading.Event] = None,
    on_progress=None,
) -> None:
    try:
        paths = ensure_project_dirs(project_name)
        state = load_project_state(project_name)
        _, shot = _find_shot(state.shots, shot_id)

        if not shot.clip_filename:
            raise RuntimeError("No video clip to polish.")

        shot.lipsync_status = "running"
        shot.lipsync_error = None
        save_project_state(state)

        clip_path = paths["clips"] / shot.clip_filename
        kf_path = (paths["keyframes"] / shot.keyframe_filename) if shot.keyframe_filename else None

        tmp_out = paths["clips"] / f".tmp_polish_{shot.clip_filename}"
        polish_lipsync_video_omni(
            state=state,
            input_mp4_path=clip_path,
            output_mp4_path=tmp_out,
            keyframe_path=kf_path,
            lyrics=shot.lyrics,
            scene_direction=shot.scene_direction,
            service_tier=service_tier,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        archive_if_exists(clip_path, paths["clips_archive"])
        tmp_out.replace(clip_path)

        latest = load_project_state(project_name)
        _, updated_shot = _find_shot(latest.shots, shot_id)
        updated_shot.hd_polished = True
        updated_shot.lipsync_status = "completed"
        updated_shot.lipsync_error = None
        updated_shot.clip_updated_at = datetime.now().isoformat(timespec="seconds")
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        for s in latest.shots:
            if s.id == shot_id:
                s.lipsync_status = "failed"
                s.lipsync_error = str(err)
                break
        save_project_state(latest)
        if raise_on_error:
            raise
    finally:
        _LIPSYNC_THREADS.pop(f"{project_name}:{shot_id}", None)


@app.post("/api/shots/{shot_id}/polish")
def api_polish_shot(shot_id: str, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    _, shot = _find_shot(state.shots, shot_id)

    if not shot.clip_filename:
        raise HTTPException(status_code=400, detail="Generate and lip-sync a clip before running HD Polish.")

    key = f"{project_name}:{shot_id}"
    existing = _LIPSYNC_THREADS.get(key)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Lip-sync or HD polish is already running for this shot.")

    shot.lipsync_status = "running"
    shot.lipsync_error = None
    save_project_state(state)

    t = threading.Thread(target=_polish_shot_worker, args=(project_name, shot_id), daemon=True)
    _LIPSYNC_THREADS[key] = t
    t.start()
    return {"shot": shot.model_dump()}


# ---------------------------------------------------------------------------
# Step 5 — Lightweight Timeline Editor, OpenTimelineIO (.otio) & MP4 Export
# ---------------------------------------------------------------------------

@app.post("/api/timeline/sync")
def api_timeline_sync(
    auto_trim: bool = Query(default=False),
    project: Optional[str] = Query(default=None),
):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    state = load_project_state(project_name)
    sync_timeline_from_shots(state, paths["clips"], keyframes_dir=paths["keyframes"], auto_trim=auto_trim)
    write_otio_file(state, paths["export"])
    save_project_state(state)
    return _build_project_payload(project_name)


@app.put("/api/timeline")
def api_timeline_update(req: TimelineUpdateRequest, project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    state = load_project_state(project_name)
    if req.music_volume is not None:
        state.timeline.music_volume = max(0.0, min(1.5, float(req.music_volume)))
    if req.sfx_volume is not None:
        state.timeline.sfx_volume = max(0.0, min(1.5, float(req.sfx_volume)))
    if req.transition_type is not None:
        state.timeline.transition_type = str(req.transition_type).strip().lower()
    if req.transition_duration is not None:
        state.timeline.transition_duration = max(0.15, min(1.5, float(req.transition_duration)))
    if req.clips is not None:
        state.timeline.clips = req.clips
    write_otio_file(state, paths["export"])
    save_project_state(state)
    return _build_project_payload(project_name)


@app.get("/api/timeline/otio")
def api_export_otio(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    state = load_project_state(project_name)
    if not state.timeline.clips:
        sync_timeline_from_shots(state, paths["clips"])
        save_project_state(state)
    otio_path = write_otio_file(state, paths["export"])
    return Response(
        content=otio_path.read_text(encoding="utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{project_name}_timeline.otio"'},
    )


def _render_timeline_worker(project_name: str) -> None:
    try:
        paths = ensure_project_dirs(project_name)
        state = load_project_state(project_name)
        sync_timeline_from_shots(state, paths["clips"], keyframes_dir=paths["keyframes"], auto_trim=False)
        write_otio_file(state, paths["export"])

        out_name = "final_music_video.mp4"
        out_path = paths["export"] / out_name
        archive_if_exists(out_path, paths["export_archive"])

        render_timeline_mp4(
            state=state,
            clips_dir=paths["clips"],
            audio_dir=paths["audio"],
            output_mp4_path=out_path,
            keyframes_dir=paths["keyframes"],
        )

        latest = load_project_state(project_name)
        latest.timeline.export_filename = out_name
        latest.timeline.export_updated_at = datetime.now().isoformat(timespec="seconds")
        latest.timeline.render_status = "completed"
        latest.timeline.render_error = None
        save_project_state(latest)
    except Exception as err:
        latest = load_project_state(project_name)
        latest.timeline.render_status = "failed"
        latest.timeline.render_error = str(err)
        save_project_state(latest)
    finally:
        _RENDER_THREADS.pop(project_name, None)


@app.post("/api/timeline/render")
def api_timeline_render(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    paths = ensure_project_dirs(project_name)
    state = load_project_state(project_name)

    if not state.timeline.clips:
        sync_timeline_from_shots(state, paths["clips"])
    if not state.timeline.clips:
        raise HTTPException(status_code=400, detail="No animated clips on timeline. Animate shots in Step 4 first.")

    existing = _RENDER_THREADS.get(project_name)
    if existing and existing.is_alive():
        raise HTTPException(status_code=409, detail="Final video render is already running.")

    state.timeline.render_status = "running"
    state.timeline.render_error = None
    save_project_state(state)

    t = threading.Thread(target=_render_timeline_worker, args=(project_name,), daemon=True)
    _RENDER_THREADS[project_name] = t
    t.start()
    return _build_project_payload(project_name)


@app.get("/api/timeline/render-status")
def api_timeline_render_status(project: Optional[str] = Query(default=None)):
    project_name = _resolve_project(project)
    state = load_project_state(project_name)
    tl = state.timeline
    return {
        "render_status": tl.render_status,
        "render_error": tl.render_error,
        "export_filename": tl.export_filename,
        "export_updated_at": tl.export_updated_at,
        "export_url": f"/media/{project_name}/04_Export/{tl.export_filename}" if tl.export_filename else None,
    }


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "active_project": get_active_project_name(),
    }
