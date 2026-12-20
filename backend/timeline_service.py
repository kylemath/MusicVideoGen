from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import imageio_ffmpeg

from backend.models import ProjectState, TimelineClip


def sync_timeline_from_shots(
    state: ProjectState,
    clips_dir: Path,
    keyframes_dir: Optional[Path] = None,
    auto_trim: bool = False,
) -> bool:
    """
    Syncs the timeline chronologically with all shots up through the last animated clip:
      - Every shot with a rendered MP4 in 03_Clips/ gets its live video clip.
      - Any intermediate shot that isn't animated yet (e.g., Shots 20-22 before Shot 23)
        is inserted as a held 16:9 keyframe still placeholder for its exact (end_sec - start_sec)
        duration so all downstream clips stay 100% locked to their true MP3 timestamps!
      - Preserves custom trim settings & mute_sfx flags on existing clips unless auto_trim=True.
    """
    existing_by_shot = {c.shot_id: c for c in state.timeline.clips}
    sorted_shots = sorted(state.shots, key=lambda s: s.shot_num)

    # Find highest shot index that actually has a rendered MP4 clip on disk
    last_clip_idx = -1
    for idx, s in enumerate(sorted_shots):
        if s.clip_filename and (clips_dir / s.clip_filename).exists():
            last_clip_idx = idx

    if last_clip_idx < 0:
        state.timeline.clips = []
        return True

    new_clips: list[TimelineClip] = []
    for s in sorted_shots[: last_clip_idx + 1]:
        seg_len = float(max(1, s.end_sec - s.start_sec))
        has_mp4 = bool(s.clip_filename and (clips_dir / s.clip_filename).exists())
        has_kf = bool(
            s.keyframe_filename
            and keyframes_dir is not None
            and (keyframes_dir / s.keyframe_filename).exists()
        )
        prev = existing_by_shot.get(s.id)

        if has_mp4:
            if prev and not prev.is_still_placeholder:
                prev.clip_filename = s.clip_filename
                prev.keyframe_filename = s.keyframe_filename
                prev.shot_num = s.shot_num
                prev.label = s.section or f"Shot #{s.shot_num:02d}"
                if s.lipsync_applied:
                    prev.mute_sfx = True
                if auto_trim:
                    prev.duration_sec = seg_len
                new_clips.append(prev)
            else:
                new_clips.append(
                    TimelineClip(
                        id=prev.id if prev else uuid.uuid4().hex[:10],
                        shot_id=s.id,
                        shot_num=s.shot_num,
                        clip_filename=s.clip_filename,
                        keyframe_filename=s.keyframe_filename,
                        is_still_placeholder=False,
                        label=s.section or f"Shot #{s.shot_num:02d}",
                        trim_start_sec=0.0,
                        duration_sec=seg_len,
                        mute_sfx=bool(s.lipsync_applied),
                    )
                )
        else:
            # Keep timeline locked to true song timestamps with a keyframe still (or black gap) placeholder
            new_clips.append(
                TimelineClip(
                    id=prev.id if prev else uuid.uuid4().hex[:10],
                    shot_id=s.id,
                    shot_num=s.shot_num,
                    clip_filename=None,
                    keyframe_filename=s.keyframe_filename if has_kf else None,
                    is_still_placeholder=True,
                    label=f"{s.section or 'Shot'} (Still)",
                    trim_start_sec=0.0,
                    duration_sec=seg_len,
                    mute_sfx=True,
                )
            )

    state.timeline.clips = new_clips
    return True


def build_otio_document(state: ProjectState) -> dict:
    """
    Builds a standards-compliant OpenTimelineIO (.otio) v1 JSON document
    representing V1 (Video Clips & Still Placeholders), A1 (Master Music Track),
    and A2 (Clip Ambient SFX).
    """
    fps = float(state.timeline.fps or 24)
    total_duration = sum(max(0.5, float(c.duration_sec)) for c in state.timeline.clips)

    video_children = []
    sfx_children = []

    for clip in state.timeline.clips:
        start_val = round(max(0.0, float(clip.trim_start_sec)) * fps, 3)
        dur_val = round(max(0.5, float(clip.duration_sec)) * fps, 3)
        source_range = {
            "OTIO_SCHEMA": "TimeRange.1",
            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": start_val},
            "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": dur_val},
        }
        clip_name = f"Shot_{clip.shot_num:02d}_{clip.label}".strip("_")

        if clip.clip_filename and not clip.is_still_placeholder:
            media_ref = {
                "OTIO_SCHEMA": "ExternalReference.1",
                "target_url": f"../03_Clips/{clip.clip_filename}",
                "metadata": {},
            }
            video_children.append(
                {
                    "OTIO_SCHEMA": "Clip.1",
                    "name": clip_name,
                    "source_range": source_range,
                    "media_reference": media_ref,
                    "metadata": {"storyboard_studio": {"shot_id": clip.shot_id, "shot_num": clip.shot_num}},
                }
            )
            if not clip.mute_sfx and state.timeline.sfx_volume > 0:
                sfx_children.append(
                    {
                        "OTIO_SCHEMA": "Clip.1",
                        "name": f"{clip_name}_SFX",
                        "source_range": source_range,
                        "media_reference": media_ref,
                        "metadata": {"storyboard_studio": {"volume": state.timeline.sfx_volume}},
                    }
                )
            else:
                sfx_children.append(
                    {
                        "OTIO_SCHEMA": "Gap.1",
                        "name": "Muted_SFX",
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
                            "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": dur_val},
                        },
                    }
                )
        else:
            # Keyframe still placeholder or blank gap
            if clip.keyframe_filename:
                video_children.append(
                    {
                        "OTIO_SCHEMA": "Clip.1",
                        "name": clip_name,
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
                            "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": dur_val},
                        },
                        "media_reference": {
                            "OTIO_SCHEMA": "ExternalReference.1",
                            "target_url": f"../02_Keyframes/{clip.keyframe_filename}",
                            "metadata": {},
                        },
                        "metadata": {"storyboard_studio": {"still_placeholder": True, "shot_num": clip.shot_num}},
                    }
                )
            else:
                video_children.append(
                    {
                        "OTIO_SCHEMA": "Gap.1",
                        "name": clip_name,
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
                            "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": dur_val},
                        },
                    }
                )
            sfx_children.append(
                {
                    "OTIO_SCHEMA": "Gap.1",
                    "name": "Placeholder_Silence",
                    "source_range": {
                        "OTIO_SCHEMA": "TimeRange.1",
                        "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
                        "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": dur_val},
                    },
                }
            )

    tracks = [
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "V1_Video",
            "kind": "Video",
            "children": video_children,
            "metadata": {},
        }
    ]

    if state.audio_filename and total_duration > 0:
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": "A1_Master_Music",
                "kind": "Audio",
                "children": [
                    {
                        "OTIO_SCHEMA": "Clip.1",
                        "name": state.audio_filename,
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
                            "duration": {
                                "OTIO_SCHEMA": "RationalTime.1",
                                "rate": fps,
                                "value": round(total_duration * fps, 3),
                            },
                        },
                        "media_reference": {
                            "OTIO_SCHEMA": "ExternalReference.1",
                            "target_url": f"../00_Audio/{state.audio_filename}",
                            "metadata": {},
                        },
                        "metadata": {"storyboard_studio": {"volume": state.timeline.music_volume}},
                    }
                ],
                "metadata": {},
            }
        )

    tracks.append(
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "A2_Ambient_SFX",
            "kind": "Audio",
            "children": sfx_children,
            "metadata": {"volume": state.timeline.sfx_volume},
        }
    )

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": f"{state.project_name}_Timeline",
        "global_start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": 0.0},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
            "metadata": {},
        },
        "metadata": {
            "storyboard_studio": {
                "project_name": state.project_name,
                "music_volume": state.timeline.music_volume,
                "sfx_volume": state.timeline.sfx_volume,
            }
        },
    }


def write_otio_file(state: ProjectState, export_dir: Path) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    otio_path = export_dir / "timeline.otio"
    doc = build_otio_document(state)
    otio_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return otio_path


def _has_audio_stream(ffmpeg_exe: str, media_path: Path) -> bool:
    proc = subprocess.run([ffmpeg_exe, "-i", str(media_path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return "Audio:" in (proc.stderr or "")


def render_timeline_mp4(
    state: ProjectState,
    clips_dir: Path,
    audio_dir: Path,
    output_mp4_path: Path,
    keyframes_dir: Optional[Path] = None,
) -> Path:
    """
    Renders the arranged timeline into a single 16:9 H.264/AAC MP4 using bundled ffmpeg:
      - Handles live MP4 clips AND held keyframe PNG still placeholders seamlessly
      - Normalizes every segment to 1280x720 24fps yuv420p and exact trimmed duration
      - Mixes continuous master music track (A1) at music_volume with clip ambient SFX (A2) at sfx_volume
    """
    if not state.timeline.clips:
        raise ValueError("No clips on the timeline to render.")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [ffmpeg_exe, "-y"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    sfx_vol = max(0.0, min(1.5, float(state.timeline.sfx_volume)))
    music_vol = max(0.0, min(1.5, float(state.timeline.music_volume)))

    allowed_transitions = {
        "none", "fade", "fadeblack", "fadewhite", "smoothleft", "smoothright",
        "zoomin", "circleopen", "dissolve", "wipeleft", "wiperight", "slideleft",
    }
    t_type = (getattr(state.timeline, "transition_type", "none") or "none").strip().lower()
    if t_type not in allowed_transitions:
        t_type = "none"
    t_dur = max(0.15, min(1.5, float(getattr(state.timeline, "transition_duration", 0.5) or 0.5)))

    total_clips = len(state.timeline.clips)
    use_xfade = t_type != "none" and total_clips > 1

    total_duration = 0.0
    seg_durations: list[float] = []
    input_idx = 0
    seg_count = 0

    for clip_idx, clip in enumerate(state.timeline.clips):
        dur = max(0.5, float(clip.duration_sec))
        trim_start = max(0.0, float(clip.trim_start_sec))
        is_last = clip_idx == (total_clips - 1)
        # Zero-drift xfade: pad non-final clips with t_dur tail so the next clip starts at its EXACT MP3 timestamp
        pad_tail = t_dur if (use_xfade and not is_last) else 0.0
        v_pad_filter = f",tpad=stop_mode=clone:stop_duration={pad_tail:.3f}" if pad_tail > 0 else ""

        has_mp4 = bool(clip.clip_filename and not clip.is_still_placeholder and (clips_dir / clip.clip_filename).exists())
        has_kf = bool(clip.keyframe_filename and keyframes_dir and (keyframes_dir / clip.keyframe_filename).exists())

        if has_mp4:
            clip_path = clips_dir / clip.clip_filename  # type: ignore[operator]
            has_aud = _has_audio_stream(ffmpeg_exe, clip_path)
            cmd.extend(["-ss", f"{trim_start:.3f}", "-t", f"{dur:.3f}", "-i", str(clip_path)])
            v_in = input_idx
            input_idx += 1

            filter_parts.append(
                f"[{v_in}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,settb=1/24,setpts=PTS-STARTPTS,"
                f"trim=duration={dur:.3f}{v_pad_filter},format=yuv420p[v{seg_count}]"
            )
            eff_vol = 0.0 if (clip.mute_sfx or sfx_vol <= 0.001) else sfx_vol
            if has_aud and eff_vol > 0.001:
                filter_parts.append(
                    f"[{v_in}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS,atrim=duration={dur:.3f},apad=whole_dur={dur:.3f},"
                    f"volume={eff_vol:.3f}[a{seg_count}]"
                )
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={dur:.3f}[a{seg_count}]"
                )
        elif has_kf:
            kf_path = keyframes_dir / clip.keyframe_filename  # type: ignore[operator]
            cmd.extend(["-loop", "1", "-t", f"{dur + pad_tail:.3f}", "-i", str(kf_path)])
            v_in = input_idx
            input_idx += 1
            filter_parts.append(
                f"[{v_in}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,settb=1/24,format=yuv420p[v{seg_count}]"
            )
            filter_parts.append(
                f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={dur:.3f}[a{seg_count}]"
            )
        else:
            # Blank black placeholder to keep song sync intact
            filter_parts.append(
                f"color=c=black:s=1280x720:r=24:d={dur + pad_tail:.3f},settb=1/24,format=yuv420p[v{seg_count}]"
            )
            filter_parts.append(
                f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={dur:.3f}[a{seg_count}]"
            )

        concat_inputs.append(f"[v{seg_count}][a{seg_count}]")
        seg_durations.append(dur)
        total_duration += dur
        seg_count += 1

    if seg_count == 0:
        raise ValueError("No valid video clips or placeholders on timeline.")

    if use_xfade and seg_count > 1:
        # Chain zero-drift xfade transitions for video
        prev_label = "[v0]"
        cum_offset = 0.0
        for i in range(seg_count - 1):
            cum_offset += seg_durations[i]
            out_label = "[vout]" if i == (seg_count - 2) else f"[vx{i + 1}]"
            filter_parts.append(
                f"{prev_label}[v{i + 1}]xfade=transition={t_type}:duration={t_dur:.3f}:offset={cum_offset:.3f}{out_label}"
            )
            prev_label = out_label
        # Concat A2 SFX audio with exact original durations (zero drift)
        a_inputs = "".join(f"[a{i}]" for i in range(seg_count))
        filter_parts.append(f"{a_inputs}concat=n={seg_count}:v=0:a=1[asfx]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={seg_count}:v=1:a=1[vout][asfx]")

    has_music = bool(state.audio_filename and (audio_dir / state.audio_filename).exists() and music_vol > 0.001)
    if has_music:
        music_path = audio_dir / state.audio_filename
        music_idx = input_idx
        cmd.extend(["-i", str(music_path)])
        filter_parts.append(
            f"[{music_idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={music_vol:.3f}[amusic]"
        )
        filter_parts.append(
            "[amusic][asfx]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        audio_map = "[aout]"
    else:
        audio_map = "[asfx]"

    filter_complex = ";".join(filter_parts)
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            audio_map,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
    )

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()[-8:]
        raise RuntimeError(f"ffmpeg render failed: {' | '.join(err_tail)}")

    return output_mp4_path
