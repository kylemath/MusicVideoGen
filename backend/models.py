from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

VeoMode = Literal["photo_to_video", "ingredients_to_video", "frames_to_video"]

DEFAULT_STYLE_BIBLE = (
    "Cinematic 16:9 widescreen film still, rich natural textures, cohesive color grading, "
    "dramatic motivated lighting, shallow depth of field, single continuous full-bleed frame. "
    "No split screens, no collages, no borders, no subtitles or on-screen text."
)

REQUIRED_MOTION_SUFFIX = "no spoken dialogue, no singing, subtle natural ambient sound only"


class PlannedShotSchema(BaseModel):
    timestamp: str = Field(description="Timestamp range in M:SS-M:SS format, e.g. '0:00-0:06'.")
    section: str = Field(description="Musical section label, e.g. 'Intro', 'Verse 1', 'Chorus', 'Bridge', 'Outro'.")
    scene_direction: str = Field(
        description="Vivid visual scene direction describing subject, setting, action, and mood for this beat."
    )
    is_singing: bool = Field(
        default=False,
        description="True if an on-camera vocalist/narrator is singing or speaking lyrics directly in this shot.",
    )
    lyrics: str = Field(
        default="",
        description="Exact lyrics sung during this timestamp window (empty string if instrumental or B-roll).",
    )


class AudioStoryboardPlan(BaseModel):
    """Structured plan returned when Gemini listens to the uploaded/generated audio track."""

    style_bible: str = Field(
        description=(
            "Cohesive visual Style Bible for the entire music video (cinematography, color palette, "
            "film stock/lens aesthetic, lighting mood, strictly 16:9 single full-bleed frame)."
        )
    )
    character_bible: str = Field(
        description="Recurring characters, wardrobe, props, and primary locations to keep consistent across shots."
    )
    lyrics_or_summary: str = Field(
        description="Brief transcription of key lyrics or musical progression heard in the audio."
    )
    shots: list[PlannedShotSchema] = Field(
        description="Chronological timestamped shot list spanning the song without gaps or overlaps."
    )


class ShotPromptSchema(BaseModel):
    """Structured output schema returned by Gemini for each shot."""

    keyframe_prompt: str = Field(
        description=(
            "Detailed visual prompt for Nano Banana to generate a single 16:9 widescreen keyframe "
            "still. Must enforce the Style & Character Bible, describe framing/lighting/lens/composition, "
            "and explicitly avoid split screens, collages, or text overlays."
        )
    )
    recommended_veo_mode: VeoMode = Field(
        description=(
            "Best video animation mode for this shot: "
            "'photo_to_video' (animate single keyframe with camera/subject motion), "
            "'ingredients_to_video' (anchor with keyframe plus multiple character/location reference images), "
            "or 'frames_to_video' (smoothly interpolate from this shot's keyframe to the next shot's keyframe)."
        )
    )
    selected_references: list[str] = Field(
        default_factory=list,
        description=(
            "Exact filenames from the available 01_References/ list that should be attached when "
            "generating this shot's keyframe."
        ),
    )
    veo_motion_prompt: str = Field(
        description=(
            "Concise camera and subject motion prompt ONLY (do not repeat static appearance details). "
            f"Must end with: '{REQUIRED_MOTION_SUFFIX}'."
        )
    )


class Shot(BaseModel):
    id: str
    shot_num: int
    timestamp: str = ""
    start_sec: int = 0
    end_sec: int = 6
    section: str = ""
    scene_direction: str = ""
    is_singing: bool = False
    lyrics: str = ""

    # Prompting fields (Step 2)
    keyframe_prompt: str = ""
    recommended_veo_mode: VeoMode = "photo_to_video"
    selected_references: list[str] = Field(default_factory=list)
    veo_motion_prompt: str = ""

    # Keyframe fields (Step 3)
    keyframe_filename: Optional[str] = None
    keyframe_approved: bool = False
    keyframe_updated_at: Optional[str] = None

    # Video animation fields (Step 4)
    clip_filename: Optional[str] = None
    clip_updated_at: Optional[str] = None
    clip_interaction_id: Optional[str] = None
    clip_duration_sec: Optional[int] = None
    animation_status: str = "idle"  # idle | running | completed | failed
    animation_error: Optional[str] = None

    # Local MLX Lip-Sync & HD Polish fields (Step 5)
    lipsync_applied: bool = False
    hd_polished: bool = False
    lipsync_status: str = "idle"  # idle | running | completed | failed
    lipsync_error: Optional[str] = None


class ProjectSettings(BaseModel):
    music_model: str = "lyria-3.5"
    text_model: str = "gemini-4-hydrogen"
    image_model: str = "gemini-nano-banana-2.1"
    image_size: Literal["1K", "2K"] = "2K"
    video_model: str = "gemini-omni-1.2-flash"
    video_resolution: Literal["360p", "720p", "1080p"] = "720p"
    batch_service_tier: Literal["flex", "standard"] = "flex"


class TimelineClip(BaseModel):
    id: str
    shot_id: str
    shot_num: int
    clip_filename: Optional[str] = None
    keyframe_filename: Optional[str] = None
    is_still_placeholder: bool = False
    label: str = ""
    trim_start_sec: float = 0.0
    duration_sec: float = 6.0
    mute_sfx: bool = False


class TimelineState(BaseModel):
    fps: int = 24
    music_volume: float = 1.0  # 0.0 to 1.0
    sfx_volume: float = 0.15   # 0.0 to 1.0 (B-roll ambient audio)
    transition_type: str = "none"  # none | fade | fadeblack | fadewhite | smoothleft | smoothright | zoomin | circleopen | dissolve
    transition_duration: float = 0.5  # seconds (zero-drift overlap)
    clips: list[TimelineClip] = Field(default_factory=list)
    export_filename: Optional[str] = None
    export_updated_at: Optional[str] = None
    render_status: str = "idle"  # idle | running | completed | failed
    render_error: Optional[str] = None


class TimelineUpdateRequest(BaseModel):
    music_volume: Optional[float] = None
    sfx_volume: Optional[float] = None
    transition_type: Optional[str] = None
    transition_duration: Optional[float] = None
    clips: Optional[list[TimelineClip]] = None


class ProjectState(BaseModel):
    project_name: str

    # Step 0 — Track / Music
    audio_filename: Optional[str] = None
    audio_prompt: str = ""
    audio_lyrics: str = ""
    audio_updated_at: Optional[str] = None
    audio_gen_status: str = "idle"  # idle | running | completed | failed
    audio_gen_error: Optional[str] = None

    # Step 1 — Concept, Bible, References, Shots
    visual_concept: str = ""
    style_bible: str = DEFAULT_STYLE_BIBLE
    character_bible: str = ""
    active_references: list[str] = Field(default_factory=list)
    settings: ProjectSettings = Field(default_factory=ProjectSettings)
    shots: list[Shot] = Field(default_factory=list)

    # Step 5 — Lightweight Timeline Editor & Export
    timeline: TimelineState = Field(default_factory=TimelineState)


class ProjectUpdateRequest(BaseModel):
    visual_concept: Optional[str] = None
    audio_prompt: Optional[str] = None
    audio_lyrics: Optional[str] = None
    style_bible: Optional[str] = None
    character_bible: Optional[str] = None
    active_references: Optional[list[str]] = None
    settings: Optional[ProjectSettings] = None


class GenerateMusicRequest(BaseModel):
    prompt: str
    instrumental: bool = False


class ImportLooseAudioRequest(BaseModel):
    filename: str


class AnalyzeAudioRequest(BaseModel):
    visual_concept: str = ""
    target_clip_sec: int = 6
    replace_existing: bool = True


class ShotCreateRequest(BaseModel):
    shot_num: Optional[int] = None
    timestamp: str = "0:00-0:06"
    section: str = ""
    scene_direction: str = ""
    selected_references: Optional[list[str]] = None


class ShotUpdateRequest(BaseModel):
    shot_num: Optional[int] = None
    timestamp: Optional[str] = None
    section: Optional[str] = None
    scene_direction: Optional[str] = None
    is_singing: Optional[bool] = None
    lyrics: Optional[str] = None
    keyframe_prompt: Optional[str] = None
    recommended_veo_mode: Optional[VeoMode] = None
    selected_references: Optional[list[str]] = None
    veo_motion_prompt: Optional[str] = None
    keyframe_approved: Optional[bool] = None


class ShotImportRequest(BaseModel):
    raw_text: str
    replace_existing: bool = False


class CreateProjectRequest(BaseModel):
    name: str


class AnimateShotRequest(BaseModel):
    duration_sec: Optional[int] = None
    resolution: Optional[Literal["360p", "720p", "1080p"]] = None
    mode: Optional[VeoMode] = None


class BatchJobStatus(BaseModel):
    running: bool = False
    job_type: Optional[str] = None  # "prompts" | "keyframes"
    project_name: Optional[str] = None
    total: int = 0
    completed: int = 0
    failed: int = 0
    current_shot_num: Optional[int] = None
    current_message: str = ""
    stop_requested: bool = False
    errors: list[str] = Field(default_factory=list)
