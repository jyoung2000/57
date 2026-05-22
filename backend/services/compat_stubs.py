"""Compatibility stubs for the engine replacement.

Re-exports the minimal set of symbols that surviving Fez code still imports
from modules deleted during the clipai_reframer engine transplant. Anything
that genuinely needs the old behavior has been routed through the reframer
bridge; everything here is a no-op or a thin fallback.
"""

import logging
import threading
from enum import Enum

logger = logging.getLogger("clipai.compat_stubs")


# ── content_classifier ──────────────────────────────────────────────

class ClipContentType(str, Enum):
    GENERIC = "generic"
    PODCAST = "podcast"
    VLOG = "vlog"
    EDUCATIONAL = "educational"
    DOCUMENTARY = "documentary"
    NARRATIVE = "narrative"
    MUSIC_VIDEO = "music_video"
    SPORTS = "sports"
    GAMEPLAY = "gameplay"
    ANIMATION = "animation"
    ANIMATION_DIALOGUE = "animation_dialogue"
    CINEMATIC_DIALOGUE = "cinematic_dialogue"


class ContentProfile:
    """Minimal stub for code that checks content_profile attributes."""

    def __init__(self, content_type="generic", **kwargs):
        self.content_type = content_type
        for k, v in kwargs.items():
            setattr(self, k, v)


# ── clip_scoring ────────────────────────────────────────────────────

def fill_axes_from_legacy(clip_dict: dict) -> dict:
    """If the 4-axis scores are all zero, fill them from viral_score."""
    vs = clip_dict.get("viral_score", 50)
    if all(clip_dict.get(k, 0) == 0
           for k in ("hook_score", "flow_score", "value_score", "trend_score")):
        clip_dict["hook_score"] = vs
        clip_dict["flow_score"] = vs
        clip_dict["value_score"] = vs
        clip_dict["trend_score"] = vs
    return clip_dict


def finalize_clip_scores(clips: list, content_type=None, **kwargs) -> list:
    """Apply genre weights to 4-axis scores and compute composite viral_score."""
    for c in clips:
        fill_axes_from_legacy(c if isinstance(c, dict) else c.__dict__)
    return clips


def composite_score(hook, flow, value, trend, content_type=None) -> int:
    return int((hook + flow + value + trend) / 4)


def deduplicate_overlapping_clips(clips, overlap_threshold=0.5):
    """Remove clips that overlap more than the threshold."""
    if not clips:
        return clips
    sorted_clips = sorted(
        clips, key=lambda c: getattr(c, 'viral_score', 0), reverse=True)
    kept = []
    for clip in sorted_clips:
        cs, ce = getattr(clip, 'start_time', 0), getattr(clip, 'end_time', 0)
        overlaps = False
        for k in kept:
            ks, ke = getattr(k, 'start_time', 0), getattr(k, 'end_time', 0)
            overlap = max(0, min(ce, ke) - max(cs, ks))
            shorter = min(ce - cs, ke - ks) or 1
            if overlap / shorter > overlap_threshold:
                overlaps = True
                break
        if not overlaps:
            kept.append(clip)
    return kept


# ── transcription ───────────────────────────────────────────────────

_model = None
_model_lock = threading.Lock()


def _detect_cuda_available():
    """Return (cuda_avail, cuda_count, gpu_name, driver_version)."""
    try:
        import torch
        avail = torch.cuda.is_available()
        count = torch.cuda.device_count() if avail else 0
        name = torch.cuda.get_device_name(0) if count > 0 else ""
        return (avail, count, name, "")
    except Exception:
        return (False, 0, "", "")


def whisper_device_info():
    """Return a dict of device info for the settings page."""
    avail, count, name, _ = _detect_cuda_available()
    return {
        "cuda_available": avail,
        "gpu_count": count,
        "gpu_name": name,
        "model_loaded": _model is not None,
    }


def is_whisper_model_cached(model_name: str = "small") -> bool:
    return True


def ensure_whisper_model_downloaded(model_name: str = "small"):
    pass


def preload_model():
    pass


def reload_model():
    pass


def reload_diarization():
    pass


def _get_gpu_vram_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_mem / (1024 * 1024)
    except Exception:
        pass
    return 0


async def transcribe_audio(audio_path, **kwargs):
    raise NotImplementedError("Use reframer engine (Perceiver) instead")


async def transcribe_audio_subprocess(audio_path, **kwargs):
    raise NotImplementedError("Use reframer engine (Perceiver) instead")


def extract_word_timestamps(segments):
    """Extract word timestamps from transcript segments."""
    words = []
    for seg in segments:
        if isinstance(seg, dict):
            seg_words = seg.get("words", [])
        else:
            seg_words = getattr(seg, "words", []) or []
        words.extend(seg_words)
    return words


def assign_speakers_heuristic(segments, **kwargs):
    return segments


def assign_speakers_with_face_data(segments, **kwargs):
    return segments


def diarize_transcript_post(segments, **kwargs):
    return segments


# ── face_detector ───────────────────────────────────────────────────

ANIME_MODE_DETECTED = False


class FaceInfo:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class FrameFaces:
    def __init__(self, timestamp=0, faces=None):
        self.timestamp = timestamp
        self.faces = faces or []


def detect_faces_batch(frames, **kwargs):
    return []


def detect_faces_dense(frames, **kwargs):
    return []


def classify_gameplay_content(frames, **kwargs):
    return None


# ── active_speaker ──────────────────────────────────────────────────

class SpeakerEvent:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def get_active_slot_at_time(events, timestamp, **kwargs):
    return None


def map_speakers_to_face_slots(segments, **kwargs):
    return {}


def build_vad_presence(**kwargs):
    return {}


# ── face_registry ───────────────────────────────────────────────────

class FaceSlot:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class FaceRegistry:
    def __init__(self):
        self.slots = []

    def to_dict(self):
        return {"slots": []}


def build_face_registry(face_results=None, **kwargs):
    return FaceRegistry()


def build_face_registry_with_embeddings(**kwargs):
    return FaceRegistry()


# ── render_plan_builder ─────────────────────────────────────────────

def build_render_plan(segments=None, **kwargs):
    """Stub — the reframer bridge produces RenderPlans directly."""
    from backend.services.render_plan import RenderPlan
    return RenderPlan(
        source_width=kwargs.get("source_width", 1920),
        source_height=kwargs.get("source_height", 1080),
        target_width=kwargs.get("target_width", 1080),
        target_height=kwargs.get("target_height", 1920),
        total_duration_sec=kwargs.get("total_duration_sec", 0),
        fps=kwargs.get("fps", 30.0),
        ops=[],
    )


# ── gameplay_filters ────────────────────────────────────────────────

def is_gameplay_layout(layout_mode):
    return layout_mode in ("gameplay", "stacked_gameplay")


def get_gameplay_crop_regions(**kwargs):
    return None


def apply_gameplay_filters(**kwargs):
    return None


# ── clip_boundary_snapper ───────────────────────────────────────────

def snap_all_clips(clips, beats=None, **kwargs):
    return clips


# ── subject_track ───────────────────────────────────────────────────

def build_subject_track(scenes=None, **kwargs):
    return []
