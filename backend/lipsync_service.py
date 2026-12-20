from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

import cv2
import imageio_ffmpeg
import numpy as np

from backend.storage import WORKSPACE_ROOT

YUNET_PATH = WORKSPACE_ROOT / "backend" / "assets" / "face_detection_yunet_2023mar.onnx"
MUSETALK_REPO_ID = "mlx-community/MuseTalk-1.5-fp16"
GFPGAN_REPO_ID = "Meeperomi/GFPGANv1.4-onnx"
GFPGAN_FILENAME = "GFPGANv1.4.onnx"

_PIPE_LOCK = threading.Lock()
_MUSETALK_PIPE = None
_DEMUCS_LOCK = threading.Lock()
_DEMUCS_MODEL = None
_GFPGAN_LOCK = threading.Lock()
_GFPGAN_SESSION = None


def _get_gfpgan_session():
    """Lazy-loads GFPGAN v1.4 ONNX (512x512 face restoration) using Apple CoreML / CPU ($0 local)."""
    global _GFPGAN_SESSION
    with _GFPGAN_LOCK:
        if _GFPGAN_SESSION is not None:
            return _GFPGAN_SESSION
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(repo_id=GFPGAN_REPO_ID, filename=GFPGAN_FILENAME)
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        try:
            _GFPGAN_SESSION = ort.InferenceSession(model_path, providers=providers)
        except Exception:
            _GFPGAN_SESSION = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        return _GFPGAN_SESSION


def _restore_face_gfpgan(face_bgr: np.ndarray) -> np.ndarray:
    """Runs GFPGAN v1.4 ONNX to upscale & restore crisp 512x512 mouth/teeth/skin detail."""
    session = _get_gfpgan_session()
    inp_name = session.get_inputs()[0].name
    rgb = cv2.cvtColor(cv2.resize(face_bgr, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5  # [-1, 1]
    tensor = np.transpose(arr, (2, 0, 1))[None, :, :, :]  # (1, 3, 512, 512)
    out = session.run(None, {inp_name: tensor})[0][0]  # (3, 512, 512)
    out = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _get_demucs_model():
    global _DEMUCS_MODEL
    with _DEMUCS_LOCK:
        if _DEMUCS_MODEL is not None:
            return _DEMUCS_MODEL
        import mlx.core as mx
        from demucs_mlx.pretrained import load_model

        mx.set_default_device(mx.gpu)
        _DEMUCS_MODEL = load_model("htdemucs")
        return _DEMUCS_MODEL


def _get_musetalk_pipeline():
    global _MUSETALK_PIPE
    with _PIPE_LOCK:
        if _MUSETALK_PIPE is not None:
            return _MUSETALK_PIPE

        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from musetalk_mlx.pipeline_mlx import MuseTalkPipeline

        mx.set_default_device(mx.gpu)
        snapshot_dir = snapshot_download(repo_id=MUSETALK_REPO_ID)
        _MUSETALK_PIPE = MuseTalkPipeline.from_pretrained_mlx(snapshot_dir)
        return _MUSETALK_PIPE


def ensure_vocal_stem(audio_path: Path, audio_dir: Path) -> Path:
    """
    Separates clean vocals from the project's full song natively on Apple Silicon MLX
    using demucs_mlx (HTDemucs). Caches vocals.wav in 00_Audio/stems/ so it runs once per song.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Project audio file not found: {audio_path}")

    stems_root = audio_dir / "stems"
    stems_root.mkdir(parents=True, exist_ok=True)
    cached_vocals = stems_root / f"{audio_path.stem}_vocals.wav"

    if cached_vocals.exists() and cached_vocals.stat().st_mtime >= audio_path.stat().st_mtime:
        return cached_vocals

    import mlx.core as mx
    import soundfile as sf
    from demucs_mlx.apply import apply_model

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    model = _get_demucs_model()
    target_sr = int(getattr(model, "samplerate", 44100))

    with tempfile.TemporaryDirectory(prefix="demucs_mlx_") as tmpdir:
        input_wav = Path(tmpdir) / f"{audio_path.stem}.wav"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(audio_path),
                "-ar",
                str(target_sr),
                "-ac",
                "2",
                str(input_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        wav, sr = sf.read(str(input_wav), dtype="float32")
        if wav.ndim == 1:
            wav = np.stack([wav, wav], axis=-1)
        mix = mx.array(wav.T[None, :, :])  # [1, C, T]

        sources = apply_model(model, mix, shifts=1, split=True, overlap=0.25, progress=False)
        mx.eval(sources)
        sources_np = np.array(sources[0])  # [S, C, T]

        src_names = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
        if "vocals" not in src_names:
            raise RuntimeError(f"HTDemucs model sources did not include 'vocals': {src_names}")
        v_idx = src_names.index("vocals")
        vocals_stem = sources_np[v_idx].T  # [T, C]
        sf.write(str(cached_vocals), vocals_stem, sr, subtype="PCM_16")

    return cached_vocals


def slice_audio_window(
    source_audio: Path,
    start_sec: float,
    duration_sec: float,
    out_wav: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{max(0.0, float(start_sec)):.3f}",
            "-t",
            f"{max(0.5, float(duration_sec)):.3f}",
            "-i",
            str(source_audio),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(out_wav),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio slice failed: {(proc.stderr or '')[-300:]}")
    return out_wav


def _detect_face_boxes(
    frames: list[np.ndarray],
) -> tuple[list[Optional[tuple[int, int, int, int]]], list[Optional[tuple[float, float, float, float]]]]:
    """
    Detects the primary singing face + mouth landmarks in each frame using OpenCV YuNet,
    tracks the most consistent face across frames, fills gaps, and smooths boxes & mouth centers.
    Returns (boxes, mouth_regions) where mouth_region is (mx_center, my_center, mouth_w, mouth_h) in frame coords.
    """
    if not frames:
        return [], []

    h, w = frames[0].shape[:2]
    detector = None
    if YUNET_PATH.exists():
        detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (w, h),
            score_threshold=0.50,
            nms_threshold=0.3,
            top_k=5,
        )

    haar = None
    if detector is None:
        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        haar = cv2.CascadeClassifier(str(haar_path))

    raw_boxes: list[Optional[tuple[float, float, float, float]]] = []
    raw_mouths: list[Optional[tuple[float, float, float, float]]] = []
    prev_center: Optional[tuple[float, float]] = None

    for frame in frames:
        candidates: list[tuple[float, float, float, float, float, Optional[tuple[float, float, float, float]]]] = []
        if detector is not None:
            _, faces = detector.detect(frame)
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
                    if fw >= 32 and fh >= 32:
                        # YuNet landmarks: nose=(f[8],f[9]), r_mouth=(f[10],f[11]), l_mouth=(f[12],f[13])
                        nose_y = float(f[9])
                        rmx, rmy = float(f[10]), float(f[11])
                        lmx, lmy = float(f[12]), float(f[13])
                        mcx = (rmx + lmx) * 0.5
                        mcy = (rmy + lmy) * 0.5 + fh * 0.05
                        mw = max(abs(lmx - rmx) * 1.55, fw * 0.52)
                        mh = max((mcy - nose_y) * 1.45, fh * 0.34)
                        candidates.append((fx, fy, fw, fh, score, (mcx, mcy, mw, mh)))
        elif haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            for (fx, fy, fw, fh) in rects:
                mcx = float(fx + fw * 0.5)
                mcy = float(fy + fh * 0.74)
                candidates.append((float(fx), float(fy), float(fw), float(fh), 1.0, (mcx, mcy, fw * 0.55, fh * 0.34)))

        if not candidates:
            raw_boxes.append(None)
            raw_mouths.append(None)
            continue

        if prev_center is not None:
            px, py = prev_center
            best = min(
                candidates,
                key=lambda c: ((c[0] + c[2] * 0.5 - px) ** 2 + (c[1] + c[3] * 0.5 - py) ** 2)
                / max(1.0, (c[2] * c[3]) ** 0.5),
            )
        else:
            best = max(candidates, key=lambda c: c[2] * c[3] * c[4])

        fx, fy, fw, fh, _, mouth_info = best
        prev_center = (fx + fw * 0.5, fy + fh * 0.5)

        # Tighter MuseTalk face framing (maximizes effective mouth resolution inside 256x256!)
        side = max(fw, fh) * 1.02
        cx = fx + fw * 0.5
        cy = fy + fh * 0.53
        x1 = max(0.0, cx - side * 0.5)
        y1 = max(0.0, cy - side * 0.5)
        x2 = min(float(w), cx + side * 0.5)
        y2 = min(float(h), cy + side * 0.5)
        raw_boxes.append((x1, y1, x2, y2))
        raw_mouths.append(mouth_info)

    valid_indices = [i for i, b in enumerate(raw_boxes) if b is not None]
    if not valid_indices:
        return [None] * len(frames), [None] * len(frames)

    filled_boxes: list[tuple[float, float, float, float]] = []
    filled_mouths: list[tuple[float, float, float, float]] = []
    for i, b in enumerate(raw_boxes):
        if b is not None and raw_mouths[i] is not None:
            filled_boxes.append(b)
            filled_mouths.append(raw_mouths[i])  # type: ignore[arg-type]
        else:
            nearest = min(valid_indices, key=lambda vi: abs(vi - i))
            filled_boxes.append(raw_boxes[nearest])  # type: ignore[arg-type]
            filled_mouths.append(raw_mouths[nearest])  # type: ignore[arg-type]

    arr_b = np.array(filled_boxes, dtype=np.float32)
    arr_m = np.array(filled_mouths, dtype=np.float32)
    win = 5
    smoothed_boxes: list[Optional[tuple[int, int, int, int]]] = []
    smoothed_mouths: list[Optional[tuple[float, float, float, float]]] = []
    for i in range(len(arr_b)):
        lo = max(0, i - win // 2)
        hi = min(len(arr_b), i + win // 2 + 1)
        mb = arr_b[lo:hi].mean(axis=0)
        mm = arr_m[lo:hi].mean(axis=0)
        x1 = max(0, int(round(mb[0])))
        y1 = max(0, int(round(mb[1])))
        x2 = min(w, int(round(mb[2])))
        y2 = min(h, int(round(mb[3])))
        if x2 - x1 < 24 or y2 - y1 < 24:
            smoothed_boxes.append(None)
            smoothed_mouths.append(None)
        else:
            smoothed_boxes.append((x1, y1, x2, y2))
            smoothed_mouths.append((float(mm[0]), float(mm[1]), float(mm[2]), float(mm[3])))
    return smoothed_boxes, smoothed_mouths


def _blend_lower_face(
    ori_frame: np.ndarray,
    gen_crop_256: np.ndarray,
    box: tuple[int, int, int, int],
    mouth_region: Optional[tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """
    Precision-blends the lip-synced mouth/jaw region from MuseTalk back onto the original
    full-resolution frame, applying adaptive unsharp detail restoration, local tone matching,
    monochrome matching, and matched film-grain synthesis so the mouth stays crisp.
    """
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return ori_frame

    res = cv2.resize(gen_crop_256, (bw, bh), interpolation=cv2.INTER_CUBIC)
    ori_roi = ori_frame[y1:y2, x1:x2]

    # 1. Match monochrome/B&W footage cleanly if original ROI has near-zero chroma saturation
    hsv_ori = cv2.cvtColor(ori_roi, cv2.COLOR_BGR2HSV)
    is_mono = float(hsv_ori[:, :, 1].mean()) < 16.0
    if is_mono:
        gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
        res = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 2. Adaptive unsharp masking to recover crisp lip edges & teeth/stubble contrast after 256->ROI upscale
    res_f = res.astype(np.float32)
    sigma = max(1.0, min(bw, bh) / 140.0)
    blurred = cv2.GaussianBlur(res_f, (0, 0), sigmaX=sigma)
    sharpened = np.clip(res_f + 0.85 * (res_f - blurred), 0, 255)

    # 3. Match local luminance mean & contrast to original lower-face ROI
    ori_f = ori_roi.astype(np.float32)
    ori_low = ori_f[int(bh * 0.5):, :]
    sh_low = sharpened[int(bh * 0.5):, :]
    if ori_low.size > 0 and sh_low.size > 0:
        ori_mean = ori_low.mean(axis=(0, 1), keepdims=True)
        ori_std = np.maximum(ori_low.std(axis=(0, 1), keepdims=True), 1.0)
        sh_mean = sh_low.mean(axis=(0, 1), keepdims=True)
        sh_std = np.maximum(sh_low.std(axis=(0, 1), keepdims=True), 1.0)
        # Gentle 60% tone/contrast match so shadows/highlights stay consistent
        matched = (sharpened - sh_mean) * (0.4 + 0.6 * (ori_std / sh_std)) + (0.4 * sh_mean + 0.6 * ori_mean)
        sharpened = np.clip(matched, 0, 255)

    # 4. Inject subtle matched high-frequency film grain (measured from original upper face)
    ori_upper = ori_f[:max(4, int(bh * 0.4)), :]
    if ori_upper.size > 0:
        hp = ori_upper - cv2.GaussianBlur(ori_upper, (3, 3), 0)
        grain_std = float(np.clip(hp.std() * 0.65, 0.0, 9.0))
        if grain_std > 0.8:
            rng = np.random.default_rng()
            if is_mono:
                g = rng.normal(0.0, grain_std, size=(bh, bw, 1)).astype(np.float32)
                sharpened = np.clip(sharpened + g, 0, 255)
            else:
                g = rng.normal(0.0, grain_std, size=(bh, bw, 3)).astype(np.float32)
                sharpened = np.clip(sharpened + g, 0, 255)

    # 5. Tight landmark-anchored mouth+chin oval mask with crisp narrow feather (preserves sharp cheeks/nose!)
    mask = np.zeros((bh, bw), dtype=np.float32)
    if mouth_region is not None:
        mcx, mcy, mw, mh = mouth_region
        rel_cx = int(np.clip(mcx - x1, bw * 0.2, bw * 0.8))
        rel_cy = int(np.clip(mcy - y1, bh * 0.52, bh * 0.88))
        ax = max(12, int(min(mw * 0.52, bw * 0.34)))
        ay = max(10, int(min(mh * 0.56, bh * 0.22)))
        cv2.ellipse(mask, (rel_cx, rel_cy), (ax, ay), 0, 0, 360, 1.0, -1)
    else:
        center = (int(bw * 0.5), int(bh * 0.72))
        axes = (int(bw * 0.30), int(bh * 0.19))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

    k = max(5, int(min(bw, bh) * 0.07) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mask_3 = mask[:, :, None]

    blended_roi = (sharpened * mask_3 + ori_f * (1.0 - mask_3)).clip(0, 255).astype(np.uint8)
    out = ori_frame.copy()
    out[y1:y2, x1:x2] = blended_roi
    return out


def lipsync_clip_local_mlx(
    clip_mp4_path: Path,
    master_audio_path: Path,
    audio_dir: Path,
    start_sec: float,
    end_sec: float,
    output_mp4_path: Path,
    batch_size: int = 8,
) -> Path:
    """
    End-to-end local Apple Silicon MLX singing lip-sync:
      1. Extracts clean vocal stem via demucs-mlx (cached per song in 00_Audio/stems/)
      2. Slices exact shot window (start_sec..end_sec) from vocals.wav for driving MuseTalk,
         and slices the matching mixed song window for convenient clip preview playback
      3. Detects & smooths primary singer face bounding boxes across clip frames
      4. Runs MuseTalk 1.5 MLX (mlx-community/MuseTalk-1.5-fp16) on Metal GPU
      5. Feather-blends lower-face lip-sync back onto the original 16:9 frames and encodes MP4
    """
    import mlx.core as mx

    if not clip_mp4_path.exists():
        raise FileNotFoundError(f"Clip video not found: {clip_mp4_path}")
    if not master_audio_path.exists():
        raise FileNotFoundError(f"Master audio track not found: {master_audio_path}")

    # 1. Read video frames & FPS
    cap = cv2.VideoCapture(str(clip_mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video clip: {clip_mp4_path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if fps <= 1 or fps > 120:
        fps = 24.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No video frames read from {clip_mp4_path.name}")

    clip_dur = len(frames) / fps
    seg_dur = max(1.0, float(end_sec - start_sec))
    target_dur = min(clip_dur, seg_dur) if clip_dur >= seg_dur else clip_dur

    # 2. Extract clean vocals stem (cached) + slice matching vocal & mixed audio segments
    vocals_wav = ensure_vocal_stem(master_audio_path, audio_dir)
    slices_dir = audio_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)
    vocal_slice = slices_dir / f"{clip_mp4_path.stem}_vocals.wav"
    preview_mix_slice = slices_dir / f"{clip_mp4_path.stem}_mix.wav"

    slice_audio_window(vocals_wav, start_sec, target_dur, vocal_slice, sample_rate=16000, channels=1)
    slice_audio_window(master_audio_path, start_sec, target_dur, preview_mix_slice, sample_rate=44100, channels=2)

    # 3. Detect primary face boxes + mouth landmarks across frames
    boxes, mouths = _detect_face_boxes(frames)
    if not any(b is not None for b in boxes):
        raise RuntimeError(
            "No clear singer face detected in this clip. Lip-sync requires a visible front/3-quarter face."
        )

    # 4. Run MuseTalk 1.5 MLX neural core on Apple Silicon GPU
    pipe = _get_musetalk_pipeline()
    fps_int = max(12, int(round(fps)))
    audio_chunks = pipe.encode_audio_from_wav(str(vocal_slice), fps=fps_int)
    num_chunks = int(audio_chunks.shape[0])
    num_frames = min(len(frames), num_chunks)
    if num_frames <= 0:
        raise RuntimeError("Audio slice produced zero Whisper feature frames.")

    latents_list = []
    valid_indices: list[int] = []
    for i in range(num_frames):
        box = boxes[i]
        if box is None:
            continue
        x1, y1, x2, y2 = box
        crop = cv2.resize(frames[i][y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        latents_list.append(pipe.get_latents_for_unet(crop))
        valid_indices.append(i)

    if not latents_list:
        raise RuntimeError("No valid face crops available for lip-sync.")

    lat_stack = mx.concatenate(latents_list, axis=0).astype(mx.float16)
    idx_arr = mx.array(valid_indices)
    chunk_stack = audio_chunks[idx_arr].astype(mx.float16)

    recon_faces = pipe.run_batched(lat_stack, chunk_stack, batch_size=batch_size)
    # Upscale & sharpen each 256x256 MuseTalk face to 512x512 via local GFPGAN v1.4 ONNX ($0)
    recon_map = {}
    for k, frame_idx in enumerate(valid_indices):
        raw_face = recon_faces[k].astype(np.uint8)
        try:
            recon_map[frame_idx] = _restore_face_gfpgan(raw_face)
        except Exception:
            recon_map[frame_idx] = raw_face

    # 5. Blend back onto original frames and encode via bundled ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames[0].shape[:2]
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="musetalk_enc_") as tmpdir:
        silent_mp4 = Path(tmpdir) / "silent.mp4"
        enc = subprocess.Popen(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(silent_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert enc.stdin is not None
        for i in range(num_frames):
            out_frame = frames[i]
            if i in recon_map and boxes[i] is not None:
                out_frame = _blend_lower_face(frames[i], recon_map[i], boxes[i], mouths[i])  # type: ignore[arg-type]
            enc.stdin.write(out_frame.tobytes())
        enc.stdin.flush()
        enc.stdin.close()
        enc_err = enc.stderr.read() if enc.stderr else b""
        enc.wait()
        if enc.returncode != 0:
            raise RuntimeError(f"ffmpeg video encode failed: {enc_err.decode('utf-8', 'ignore')[-300:]}")

        # Mux with the matching mixed song audio slice so Step 4 preview plays in sync immediately
        mux = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(silent_mp4),
                "-i",
                str(preview_mix_slice),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if mux.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {(mux.stderr or '')[-300:]}")

    return output_mp4_path


def sharpen_clip_local_gfpgan(
    clip_mp4_path: Path,
    output_mp4_path: Path,
) -> Path:
    """
    100% Free Local HD Face/Mouth Sharpening Pass using GFPGAN v1.4 ONNX (512x512):
    Detects the singer's face + mouth landmarks in an existing lip-synced MP4, restores
    razor-sharp 512x512 detail to the mouth/jaw region, preserves monochrome & film grain,
    and re-muxes the original audio track untouched ($0 API cost).
    """
    if not clip_mp4_path.exists():
        raise FileNotFoundError(f"Clip video not found: {clip_mp4_path}")

    cap = cv2.VideoCapture(str(clip_mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video clip: {clip_mp4_path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if fps <= 1 or fps > 120:
        fps = 24.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from {clip_mp4_path.name}")

    boxes, mouths = _detect_face_boxes(frames)
    if not any(b is not None for b in boxes):
        raise RuntimeError("No face detected in this clip for local GFPGAN sharpening.")

    # Warm up GFPGAN session once before streaming to ffmpeg
    _get_gfpgan_session()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = frames[0].shape[:2]
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="gfpgan_enc_") as tmpdir:
        silent_mp4 = Path(tmpdir) / "silent.mp4"
        enc = subprocess.Popen(
            [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(silent_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert enc.stdin is not None
        for i, frame in enumerate(frames):
            out_frame = frame
            box = boxes[i]
            if box is not None:
                x1, y1, x2, y2 = box
                crop = frame[y1:y2, x1:x2]
                restored_512 = _restore_face_gfpgan(crop)
                out_frame = _blend_lower_face(frame, restored_512, box, mouths[i])
            enc.stdin.write(out_frame.tobytes())
        enc.stdin.flush()
        enc.stdin.close()
        enc_err = enc.stderr.read() if enc.stderr else b""
        enc.wait()
        if enc.returncode != 0:
            raise RuntimeError(f"ffmpeg video encode failed: {enc_err.decode('utf-8', 'ignore')[-300:]}")

        # Preserve original clip audio stream untouched
        mux = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(silent_mp4),
                "-i",
                str(clip_mp4_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_mp4_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if mux.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {(mux.stderr or '')[-300:]}")

    return output_mp4_path
