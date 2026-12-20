from __future__ import annotations

import csv
import io
import json
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from backend.models import ProjectState, Shot

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = WORKSPACE_ROOT / ".studio_config.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
IGNORED_TOP_DIRS = {
    "backend",
    "static",
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    "node_modules",
    "00_Audio",
    "01_References",
    "02_Keyframes",
    "03_Clips",
    "04_Export",
}

_STATE_LOCK = threading.RLock()


def sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._-")
    if not cleaned:
        raise ValueError("Project name must contain letters or numbers.")
    if cleaned in IGNORED_TOP_DIRS:
        raise ValueError(f"'{cleaned}' is a reserved folder name.")
    return cleaned


def list_projects() -> list[str]:
    projects: list[str] = []
    for entry in sorted(WORKSPACE_ROOT.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        if entry.name.startswith(".") or entry.name in IGNORED_TOP_DIRS:
            continue
        projects.append(entry.name)
    if not projects:
        ensure_project_dirs("DefaultProject")
        projects.append("DefaultProject")
    return projects


def get_active_project_name() -> str:
    projects = list_projects()
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            saved = data.get("active_project")
            if saved and saved in projects:
                return saved
        except Exception:
            pass
    return projects[0]


def set_active_project_name(project_name: str) -> str:
    safe_name = sanitize_project_name(project_name)
    ensure_project_dirs(safe_name)
    CONFIG_FILE.write_text(
        json.dumps({"active_project": safe_name}, indent=2),
        encoding="utf-8",
    )
    return safe_name


def get_project_paths(project_name: str) -> dict[str, Path]:
    safe_name = sanitize_project_name(project_name)
    root = (WORKSPACE_ROOT / safe_name).resolve()
    if root.parent != WORKSPACE_ROOT:
        raise ValueError("Invalid project path.")
    return {
        "root": root,
        "audio": root / "00_Audio",
        "audio_archive": root / "00_Audio" / "archive",
        "references": root / "01_References",
        "keyframes": root / "02_Keyframes",
        "keyframes_archive": root / "02_Keyframes" / "archive",
        "clips": root / "03_Clips",
        "clips_archive": root / "03_Clips" / "archive",
        "export": root / "04_Export",
        "export_archive": root / "04_Export" / "archive",
        "state": root / "project_state.json",
    }


def ensure_project_dirs(project_name: str) -> dict[str, Path]:
    paths = get_project_paths(project_name)
    for key in (
        "root",
        "audio",
        "audio_archive",
        "references",
        "keyframes",
        "keyframes_archive",
        "clips",
        "clips_archive",
        "export",
        "export_archive",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def list_reference_images(project_name: str) -> list[dict]:
    paths = ensure_project_dirs(project_name)
    refs_dir = paths["references"]
    items = []
    for f in sorted(refs_dir.iterdir(), key=lambda p: p.name.lower()):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("."):
            items.append(
                {
                    "filename": f.name,
                    "size_bytes": f.stat().st_size,
                    "url": f"/media/{project_name}/01_References/{f.name}",
                }
            )
    return items


def list_loose_root_images(project_name: str) -> list[str]:
    """Detect image files sitting directly in the project root (not yet in 01_References/)."""
    paths = ensure_project_dirs(project_name)
    root_dir = paths["root"]
    refs_dir = paths["references"]
    loose = []
    for f in sorted(root_dir.iterdir(), key=lambda p: p.name.lower()):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("."):
            if not (refs_dir / f.name).exists():
                loose.append(f.name)
    return loose


def copy_loose_images_to_references(project_name: str) -> list[str]:
    """Copy loose images from project root into 01_References/ (leaving originals untouched)."""
    paths = ensure_project_dirs(project_name)
    copied = []
    for fname in list_loose_root_images(project_name):
        src = paths["root"] / fname
        dst = paths["references"] / fname
        shutil.copy2(src, dst)
        copied.append(fname)
    return copied


def list_loose_root_audio(project_name: str) -> list[str]:
    """Detect audio files (.mp3/.wav/etc.) sitting in the project root."""
    paths = ensure_project_dirs(project_name)
    root_dir = paths["root"]
    loose = []
    for f in sorted(root_dir.iterdir(), key=lambda p: p.name.lower()):
        if f.is_file() and f.suffix.lower() in AUDIO_EXTS and not f.name.startswith("."):
            loose.append(f.name)
    return loose


def copy_loose_audio_to_project(project_name: str, filename: str) -> str:
    """Copy an audio file from project root into 00_Audio/ (archiving any existing file with same name)."""
    paths = ensure_project_dirs(project_name)
    safe_name = Path(filename).name
    src = paths["root"] / safe_name
    if not src.exists() or src.suffix.lower() not in AUDIO_EXTS:
        raise FileNotFoundError(f"Audio file '{safe_name}' not found in project root.")
    dst = paths["audio"] / safe_name
    archive_if_exists(dst, paths["audio_archive"])
    shutil.copy2(src, dst)
    return safe_name


def parse_time_to_seconds(token: str) -> int:
    token = token.strip().rstrip("sS")
    if ":" in token:
        parts = [p.strip() for p in token.split(":")]
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(float(parts[1]))
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(float(parts[2]))
    return int(float(token))


def parse_timestamp_range(raw: str) -> tuple[int, int, str]:
    cleaned = (raw or "").strip()
    match = re.search(
        r"(\d+(?::\d{1,2})?(?::\d{1,2})?)\s*[-–—to]+\s*(\d+(?::\d{1,2})?(?::\d{1,2})?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        start_s = parse_time_to_seconds(match.group(1))
        end_s = parse_time_to_seconds(match.group(2))
        if end_s < start_s:
            start_s, end_s = end_s, start_s
        return start_s, end_s, f"{format_mmss(start_s)}-{format_mmss(end_s)}"

    single = re.search(r"(\d+(?::\d{1,2})?)", cleaned)
    if single:
        start_s = parse_time_to_seconds(single.group(1))
        end_s = start_s + 6
        return start_s, end_s, f"{format_mmss(start_s)}-{format_mmss(end_s)}"

    return 0, 6, "0:00-0:06"


def format_mmss(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    return f"{mins}:{secs:02d}"


def format_time_token(seconds: int) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds:02d}"
    mins, secs = divmod(seconds, 60)
    return f"{mins}m{secs:02d}"


def build_shot_stem(shot_num: int, start_sec: int, end_sec: int) -> str:
    return f"{int(shot_num):02d}_{format_time_token(start_sec)}-{format_time_token(end_sec)}"


def archive_if_exists(file_path: Path, archive_dir: Path) -> Optional[Path]:
    if not file_path.exists():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived_name = f"{file_path.stem}_{stamp}{file_path.suffix}"
    archived_path = archive_dir / archived_name
    counter = 1
    while archived_path.exists():
        archived_path = archive_dir / f"{file_path.stem}_{stamp}_{counter}{file_path.suffix}"
        counter += 1
    shutil.move(str(file_path), str(archived_path))
    return archived_path


def load_project_state(project_name: str) -> ProjectState:
    with _STATE_LOCK:
        paths = ensure_project_dirs(project_name)
        state_file = paths["state"]
        available_refs = [r["filename"] for r in list_reference_images(project_name)]

        if state_file.exists():
            raw = json.loads(state_file.read_text(encoding="utf-8"))
            state = ProjectState.model_validate(raw)
            state.project_name = project_name

            # Auto-detect audio in 00_Audio if state lost track or validate existing
            if state.audio_filename and not (paths["audio"] / state.audio_filename).exists():
                state.audio_filename = None
            if not state.audio_filename:
                audio_files = sorted(
                    (f for f in paths["audio"].iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if audio_files:
                    state.audio_filename = audio_files[0].name

            # Sync keyframe & clip file existence checks
            for shot in state.shots:
                if shot.keyframe_filename and not (paths["keyframes"] / shot.keyframe_filename).exists():
                    shot.keyframe_filename = None
                    shot.keyframe_approved = False
                if shot.clip_filename and not (paths["clips"] / shot.clip_filename).exists():
                    shot.clip_filename = None
                    if shot.animation_status == "completed":
                        shot.animation_status = "idle"
            return state

        state = ProjectState(
            project_name=project_name,
            active_references=available_refs,
        )
        save_project_state(state)
        return state


def save_project_state(state: ProjectState) -> ProjectState:
    with _STATE_LOCK:
        paths = ensure_project_dirs(state.project_name)
        state_file = paths["state"]
        tmp_file = state_file.with_suffix(".json.tmp")
        tmp_file.write_text(
            state.model_dump_json(indent=2),
            encoding="utf-8",
        )
        tmp_file.replace(state_file)
        return state


def parse_shot_list_text(raw_text: str, starting_shot_num: int = 1, default_refs: Optional[list[str]] = None) -> list[Shot]:
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return []

    parsed_rows: list[tuple[str, str, str]] = []
    pipe_lines = [ln for ln in lines if "|" in ln]
    if len(pipe_lines) >= max(1, len(lines) // 2):
        for ln in lines:
            if re.match(r"^\|?\s*[-:]+\s*\|", ln):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if not cells:
                continue
            if (len(cells) >= 3 and re.search(r"timestamp|time", cells[0], re.I)) or (
                len(cells) >= 4 and re.search(r"timestamp|time", cells[1], re.I)
            ):
                continue
            if len(cells) >= 4 and re.match(r"^\d+$", cells[0]):
                parsed_rows.append((cells[1], cells[2], " | ".join(cells[3:])))
            elif len(cells) >= 3:
                parsed_rows.append((cells[0], cells[1], " | ".join(cells[2:])))
            elif len(cells) == 2:
                parsed_rows.append((cells[0], "Scene", cells[1]))
    else:
        sample = "\n".join(lines[:5])
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        for row in reader:
            cells = [c.strip() for c in row]
            if not any(cells):
                continue
            joined_head = " ".join(cells[:3]).lower()
            if "timestamp" in joined_head and ("section" in joined_head or "scene" in joined_head or "direction" in joined_head):
                continue
            if len(cells) >= 4 and re.match(r"^\d+$", cells[0]):
                parsed_rows.append((cells[1], cells[2], ", ".join(cells[3:]).strip()))
            elif len(cells) >= 3:
                parsed_rows.append((cells[0], cells[1], ", ".join(cells[2:]).strip()))
            elif len(cells) == 2:
                parsed_rows.append((cells[0], "Scene", cells[1]))
            elif len(cells) == 1:
                m = re.match(r"^(\d+:\d+\s*[-–—]\s*\d+:\d+|\d+\s*[-–—]\s*\d+)\s*[:\-–—]?\s*(.*)$", cells[0])
                if m:
                    rest = m.group(2).strip()
                    if ":" in rest and len(rest.split(":", 1)[0]) < 30:
                        sec, desc = rest.split(":", 1)
                        parsed_rows.append((m.group(1), sec.strip(), desc.strip()))
                    else:
                        parsed_rows.append((m.group(1), "Scene", rest))
                else:
                    parsed_rows.append(("0:00-0:06", "Scene", cells[0]))

    shots: list[Shot] = []
    next_num = starting_shot_num
    for ts_raw, section, direction in parsed_rows:
        if not direction and not section:
            continue
        start_s, end_s, norm_ts = parse_timestamp_range(ts_raw)
        shots.append(
            Shot(
                id=uuid.uuid4().hex[:10],
                shot_num=next_num,
                timestamp=norm_ts,
                start_sec=start_s,
                end_sec=end_s,
                section=section or "Scene",
                scene_direction=direction,
                selected_references=list(default_refs or []),
            )
        )
        next_num += 1
    return shots


def export_prompts_csv(state: ProjectState) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Shot #",
            "Timestamp",
            "Section",
            "Scene Direction",
            "Keyframe Prompt",
            "Recommended Mode",
            "Selected References",
            "Motion Prompt",
            "Keyframe File",
            "Approved",
            "Clip File",
        ]
    )
    for s in sorted(state.shots, key=lambda x: x.shot_num):
        writer.writerow(
            [
                f"{s.shot_num:02d}",
                s.timestamp,
                s.section,
                s.scene_direction,
                s.keyframe_prompt,
                s.recommended_veo_mode,
                "; ".join(s.selected_references),
                s.veo_motion_prompt,
                s.keyframe_filename or "",
                "Yes" if s.keyframe_approved else "No",
                s.clip_filename or "",
            ]
        )
    return output.getvalue()
