"""Bridge adapter: clipai_reframer engine output -> Fez data contracts.

Converts the reframer's internal formats (ReframerRenderPlan keyframes,
PerceptionResult, reframer ClipCandidate) into the exact Pydantic / dataclass
shapes the Fez frontend consumes. See backend/models.py and
backend/services/render_plan.py for the canonical contracts.
"""

import logging
import os
import subprocess

from backend.services.render_plan import (
    RenderPlan, RenderOp, RenderOpKind, Rect, MotionKeypoint,
)
from backend.services.reframer_models import interpolate_x

logger = logging.getLogger("clipai.reframer_bridge")


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _crop_w_px(reframer_plan, src_w: int, src_h: int,
               target_w: int, target_h: int) -> int:
    """Width of the crop window in source pixels."""
    cw = getattr(reframer_plan, "crop_w", 0) or 0
    if cw <= 0:
        cw = int(src_h * (target_w / target_h))
    return max(1, min(cw, src_w))


def _scenes_from_plan(reframer_plan):
    """Normalize the reframer plan's scene list to [(start_ms, end_ms, label)]."""
    scenes = []
    raw = getattr(reframer_plan, "scenes", None) or []
    for s in raw:
        scenes.append((
            int(s.get("start_ms", 0)),
            int(s.get("end_ms", 0)),
            s.get("strategy", ""),
        ))
    if not scenes:
        for s in getattr(reframer_plan, "strategy_log", []) or []:
            tr = s.get("time_range", [0, 0])
            scenes.append((int(tr[0]), int(tr[1]), s.get("strategy", "")))
    return sorted(scenes, key=lambda x: x[0])


def to_fez_render_plan(
    reframer_plan,
    perception,
    src_w: int,
    src_h: int,
    target_w: int = 1080,
    target_h: int = 1920,
    fps: float = 30.0,
    total_duration: float = 0.0,
) -> RenderPlan:
    """Convert a ReframerRenderPlan into a gap-free Fez RenderPlan."""
    src_w = int(src_w) or 1920
    src_h = int(src_h) or 1080
    keyframes = getattr(reframer_plan, "keyframes", []) or []
    crop_w = _crop_w_px(reframer_plan, src_w, src_h, target_w, target_h)
    crop_w_norm = _clamp01(crop_w / src_w)

    if total_duration <= 0:
        dur_ms = getattr(reframer_plan, "duration_ms", 0) or 0
        if dur_ms <= 0 and keyframes:
            dur_ms = keyframes[-1]["time_ms"]
        total_duration = dur_ms / 1000.0
    total_duration = max(total_duration, 0.001)

    def _rect_at(time_ms: float) -> Rect:
        x_px = interpolate_x(keyframes, time_ms) if keyframes else src_w // 2
        return Rect(
            x=_clamp01(x_px / src_w),
            y=0.0,
            w=crop_w_norm,
            h=1.0,
        )

    scenes = _scenes_from_plan(reframer_plan)
    if not scenes:
        scenes = [(0, int(total_duration * 1000), "adaptive_center")]

    ops = []
    for idx, (s_ms, e_ms, label) in enumerate(scenes):
        start_sec = s_ms / 1000.0
        end_sec = e_ms / 1000.0
        if end_sec <= start_sec:
            continue

        # Keyframes inside this scene, plus synthetic endpoints.
        scene_kf = [kf for kf in keyframes if s_ms <= kf["time_ms"] <= e_ms]
        path = []
        seen_t = set()
        for kf in scene_kf:
            t = round((kf["time_ms"] - s_ms) / 1000.0, 4)
            if t in seen_t:
                continue
            seen_t.add(t)
            path.append(MotionKeypoint(
                t=t,
                rect=Rect(x=_clamp01(kf["x"] / src_w), y=0.0,
                          w=crop_w_norm, h=1.0),
            ))
        # Guarantee at least 2 keypoints so the NLE crop editor has a path.
        if 0.0 not in seen_t:
            path.insert(0, MotionKeypoint(t=0.0, rect=_rect_at(s_ms)))
        end_t = round(end_sec - start_sec, 4)
        if end_t not in {kp.t for kp in path}:
            path.append(MotionKeypoint(t=end_t, rect=_rect_at(e_ms)))
        path.sort(key=lambda kp: kp.t)

        ops.append(RenderOp(
            kind=RenderOpKind.TRACKING_CROP,
            start_sec=start_sec,
            end_sec=end_sec,
            primary_rect=path[0].rect,
            motion_path=path,
            ease_in_ms=0,  # each reframer scene boundary is a hard cut
            strategy_label=label or "adaptive",
        ))

    # ── Enforce gap-free, contiguous timeline ──
    if not ops:
        ops = [RenderOp(
            kind=RenderOpKind.TRACKING_CROP,
            start_sec=0.0, end_sec=total_duration,
            primary_rect=_rect_at(0),
            motion_path=[
                MotionKeypoint(t=0.0, rect=_rect_at(0)),
                MotionKeypoint(t=total_duration, rect=_rect_at(total_duration * 1000)),
            ],
            strategy_label="adaptive_center",
        )]
    ops.sort(key=lambda o: o.start_sec)
    ops[0].start_sec = 0.0
    for i in range(len(ops) - 1):
        ops[i].end_sec = ops[i + 1].start_sec
    ops[-1].end_sec = total_duration
    # Drop any op that collapsed to zero/negative duration after snapping.
    ops = [o for o in ops if o.end_sec > o.start_sec]
    ops[0].start_sec = 0.0
    ops[-1].end_sec = total_duration

    plan = RenderPlan(
        source_width=src_w,
        source_height=src_h,
        target_width=target_w,
        target_height=target_h,
        total_duration_sec=total_duration,
        fps=fps or 30.0,
        ops=ops,
    )
    violations = plan.validate()
    if violations:
        for v in violations:
            logger.warning("RenderPlan violation: %s", v)
    return plan


def _faces_at(perception, time_ms: int, src_w: int, src_h: int):
    """Return (count, [face_position dicts]) nearest the given timestamp."""
    timeline = getattr(perception, "face_timeline", {}) or {}
    if not timeline:
        return 0, []
    keys = sorted(timeline.keys())
    nearest = min(keys, key=lambda k: abs(k - time_ms))
    faces = timeline.get(nearest, []) or []
    positions = []
    for i, f in enumerate(faces):
        positions.append({
            "slot_id": f.get("track_id", i),
            "x": int(_clamp01(f.get("x", 0) / src_w) * 100),
            "y": int(_clamp01(f.get("y", 0) / src_h) * 100),
            "w": int(_clamp01(f.get("w", 0) / src_w) * 100),
            "h": int(_clamp01(f.get("h", 0) / src_h) * 100),
            "is_speaking": bool(f.get("is_speaking", False)),
            "identity_id": f.get("track_id", i),
        })
    return len(faces), positions


def to_fez_scenes(
    perception,
    reframer_plan,
    video_path: str,
    frames_dir: str,
) -> list:
    """Convert reframer scenes into Fez SceneDescription dicts."""
    src_w = int(getattr(perception, "src_w", 0)) or 1920
    src_h = int(getattr(perception, "src_h", 0)) or 1080
    keyframes = getattr(reframer_plan, "keyframes", []) or []
    max_x = max(1, getattr(reframer_plan, "max_x", src_w))
    scenes = _scenes_from_plan(reframer_plan)
    os.makedirs(frames_dir, exist_ok=True)

    out = []
    for i, (s_ms, e_ms, label) in enumerate(scenes):
        ts = s_ms / 1000.0
        x_px = interpolate_x(keyframes, s_ms) if keyframes else src_w // 2
        subject_x = int(_clamp01(x_px / max_x) * 100)
        face_count, face_positions = _faces_at(perception, s_ms, src_w, src_h)

        active_x = None
        spk = getattr(perception, "speaker_timeline", {}) or {}
        if spk:
            active_x = subject_x

        thumb = os.path.join(frames_dir, f"scene_{i:04d}.jpg")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ts:.3f}",
                 "-i", video_path, "-frames:v", "1", "-q:v", "2", thumb],
                check=False, capture_output=True, timeout=30,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Thumbnail extraction failed at %.1fs: %s", ts, e)

        dur = max(0.0, (e_ms - s_ms) / 1000.0)
        importance = max(1, min(10, 4 + face_count + (1 if dur > 8 else 0)))

        out.append({
            "timestamp": ts,
            "description": f"{label or 'adaptive'} — {face_count} face(s)",
            "importance_score": importance,
            "thumbnail_path": thumb,
            "subject_x": subject_x,
            "face_count": face_count,
            "face_positions": face_positions,
            "active_speaker_x": active_x,
            "precise_x": float(subject_x),
            "precise_y": 50.0,
            "layout_mode": "single",
        })
    return out


def _speaker_label(speaker_id) -> str:
    """Map a reframer speaker id ('SPEAKER_00', 'left', 0) to 'Speaker N'."""
    if speaker_id is None:
        return "Speaker 1"
    s = str(speaker_id).strip().lower()
    if s in ("left", "speaker_00", "0"):
        return "Speaker 1"
    if s in ("right", "speaker_01", "1"):
        return "Speaker 2"
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        return f"Speaker {int(digits) + 1}"
    return "Speaker 1"


def to_fez_transcript(reframer_segments: list, speaker_timeline: dict = None) -> list:
    """Convert reframer transcript segments into Fez TranscriptSegment dicts."""
    speaker_timeline = speaker_timeline or {}
    spk_keys = sorted(speaker_timeline.keys()) if speaker_timeline else []
    out = []
    for seg in reframer_segments or []:
        start = float(seg.get("start_sec", seg.get("start", 0.0)))
        end = float(seg.get("end_sec", seg.get("end", start)))

        speaker = "Speaker 1"
        if spk_keys:
            t_ms = int(start * 1000)
            nearest = min(spk_keys, key=lambda k: abs(k - t_ms))
            speaker = _speaker_label(speaker_timeline.get(nearest))

        words = None
        raw_words = seg.get("words")
        if raw_words:
            words = [
                {"start": float(w.get("start", start)),
                 "end": float(w.get("end", end)),
                 "word": str(w.get("word", "")).strip()}
                for w in raw_words
            ]

        avg_logprob = seg.get("avg_logprob")
        if avg_logprob is not None:
            confidence = min(1.0, max(0.0, 1.0 + avg_logprob / 3.0))
        else:
            confidence = 0.9

        out.append({
            "start": start,
            "end": end,
            "text": str(seg.get("text", "")).strip(),
            "speaker": speaker,
            "words": words,
            "confidence": confidence,
            "avg_logprob": avg_logprob,
            "no_speech_prob": seg.get("no_speech_prob"),
        })
    return out


_CLIP_TYPES = ("hot_take", "reaction", "story", "highlight")


def to_fez_clips(clipper_candidates: list, editorial_results: list = None) -> list:
    """Convert reframer ClipCandidate objects into Fez ClipCandidate dicts."""
    out = []
    for i, cand in enumerate(clipper_candidates or [], start=1):
        start = float(getattr(cand, "start_s", 0.0))
        end = float(getattr(cand, "end_s", start))
        duration = float(getattr(cand, "duration_s", 0.0)) or max(0.0, end - start)

        judge = getattr(cand, "judge_scores", None) or {}
        signal = float(getattr(cand, "signal_score", 0.0) or 0.0)
        composite = float(getattr(cand, "composite_score", 0.0) or 0.0)

        if judge:
            hook = int(judge.get("hook_score", judge.get("hook", 0)) or 0)
            flow = int(judge.get("flow_score", judge.get("flow", 0)) or 0)
            value = int(judge.get("value_score", judge.get("value", 0)) or 0)
            trend = int(judge.get("trend_score", judge.get("trend", 0)) or 0)
            viral = int(judge.get("viral_score", 0) or 0)
        else:
            hook = flow = value = trend = viral = 0

        if viral <= 0:
            base = composite if composite > 0 else signal
            viral = max(1, min(100, int(base * 100) if base <= 1.0 else int(base)))
        if hook == 0 and flow == 0 and value == 0 and trend == 0:
            hook = flow = value = trend = viral

        slice_text = getattr(cand, "transcript_slice", "") or ""
        hook_text = (getattr(cand, "vlm_hook", "") or
                     judge.get("hook_text", "") or
                     slice_text[:80] or "Watch this moment")
        reason = (getattr(cand, "vlm_reason", "") or
                  judge.get("why_this_works", "") or
                  "High signal density and pacing make this a strong clip.")
        title = (getattr(cand, "judge_title", "") or
                 judge.get("title", "") or
                 (slice_text[:50].strip() or f"Clip {i}"))
        clip_type = judge.get("clip_type", "") or _CLIP_TYPES[i % len(_CLIP_TYPES)]

        out.append({
            "id": i,
            "title": title,
            "start_time": start,
            "end_time": end,
            "duration": duration,
            "viral_score": viral,
            "viral_score_reasoning": reason,
            "clip_type": clip_type,
            "platform": "both",
            "suggested_caption": judge.get("suggested_caption", "") or hook_text,
            "hook_text": hook_text,
            "why_this_works": reason,
            "hook_score": hook,
            "flow_score": flow,
            "value_score": value,
            "trend_score": trend,
            "hook_reason": judge.get("hook_reason", "") or "Strong opening beat.",
            "flow_reason": judge.get("flow_reason", "") or "Maintains momentum.",
            "value_reason": judge.get("value_reason", "") or "Delivers a clear payoff.",
            "trend_reason": judge.get("trend_reason", "") or "Fits short-form formats.",
        })
    return out
