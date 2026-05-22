import asyncio
import logging
import os
import shutil
import time as _time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx

from backend.config import settings
from backend.models import JobResult, JobStatus, FrameData, VideoSummary
from backend import database
from backend.services.frame_extractor import (
    get_video_metadata,
    extract_frames,
    extract_frames_at_timestamps,
    extract_audio,
    frame_to_base64,
)
from backend.services.ai_orchestrator import AIOrchestrator
from backend.services.prompts import load_prompts
from backend.services.providers.base import build_summary_from_transcript, has_real_summary_content, AllProvidersFailedError

# ── Reframer engine (clipai_reframer transplant) ──
from backend.services.reframer_planner import ReframeEngine
from backend.services.reframer_clipper import ClipExtractor, ClipperConfig
from backend.services.reframer_bridge import (
    to_fez_render_plan, to_fez_scenes, to_fez_transcript, to_fez_clips,
)

logger = logging.getLogger(__name__)


def _log_gpu_memory(job_id: str, label: str):
    """Log current GPU memory state for VRAM debugging."""
    try:
        import torch
        if torch.cuda.is_available():
            free_mb, total_mb = [x / (1024 * 1024) for x in torch.cuda.mem_get_info()]
            used_mb = total_mb - free_mb
            logger.info(
                "[%s] GPU VRAM [%s]: %.0f MB used / %.0f MB total (%.0f MB free)",
                job_id, label, used_mb, total_mb, free_mb,
            )
    except Exception:
        pass  # Non-critical — don't break pipeline if GPU query fails


async def _release_whisper_vram(job_id: str):
    """Aggressively release Whisper VRAM so Ollama CLIP can use GPU.

    On a 4GB GTX 1650, Whisper occupies 1-3GB VRAM depending on model.
    Without explicit release + verification, Ollama sees residual VRAM
    and falls CLIP back to CPU — making vision analysis 100x slower.
    """
    try:
        import gc

        # Step 1: Drop the reframer engine's class-level Whisper cache.
        try:
            from backend.services.reframer_audio import AudioIntelligence
            if AudioIntelligence._cached_engine is not None:
                AudioIntelligence._cached_engine = None
                AudioIntelligence._cached_model_name = None
                AudioIntelligence._cached_device = None
                logger.info("[%s] Reframer Whisper cache released", job_id)
            else:
                logger.debug("[%s] Whisper model not loaded — nothing to release", job_id)
                return
        except Exception as e:  # noqa: BLE001
            logger.debug("[%s] Whisper cache release skipped: %s", job_id, e)

        # Step 2: Force Python garbage collection (releases CTranslate2 C++ objects)
        gc.collect()
        gc.collect()  # Second pass catches ref cycles

        # Step 3: Force PyTorch CUDA cache release
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)

                # Log VRAM state using PyTorch (works inside Docker without nvidia-smi)
                allocated = torch.cuda.memory_allocated() / 1024 / 1024
                reserved = torch.cuda.memory_reserved() / 1024 / 1024
                free_mb, total_mb = [x / (1024 * 1024) for x in torch.cuda.mem_get_info()]
                logger.info(
                    "[%s] Whisper VRAM released — %.0f MB free / %.0f MB total "
                    "(PyTorch: %.0fMB allocated, %.0fMB reserved)",
                    job_id, free_mb, total_mb, allocated, reserved,
                )

                # If PyTorch still holds reserved memory, force aggressive release.
                # PYTORCH_CUDA_ALLOC_CONF helps but doesn't guarantee full release.
                # The nuclear option is resetting the allocator settings.
                if reserved > 100:
                    logger.warning(
                        "[%s] PyTorch still reserving %.0fMB — forcing aggressive release",
                        job_id, reserved,
                    )
                    torch.cuda.empty_cache()
                    gc.collect()
                    torch.cuda.empty_cache()

                    # Try resetting the CUDA memory allocator (torch >= 2.0)
                    if reserved > 200:
                        try:
                            if hasattr(torch.cuda, 'memory') and hasattr(torch.cuda.memory, '_set_allocator_settings'):
                                torch.cuda.memory._set_allocator_settings("")
                                gc.collect()
                                torch.cuda.empty_cache()
                        except Exception as e:
                            logger.debug("[%s] Allocator reset unavailable: %s", job_id, e)

                    allocated = torch.cuda.memory_allocated() / 1024 / 1024
                    reserved = torch.cuda.memory_reserved() / 1024 / 1024
                    logger.info(
                        "[%s] After aggressive release: %.0fMB allocated, %.0fMB reserved",
                        job_id, allocated, reserved,
                    )
        except ImportError:
            pass
        except Exception as e:
            logger.debug("[%s] PyTorch cleanup skipped: %s", job_id, e)

        # Step 4: Final GC sweep
        gc.collect()

        logger.info("[%s] Whisper model unloaded from VRAM for Ollama", job_id)

    except Exception as e:
        logger.warning("[%s] VRAM release error: %s", job_id, e)


def release_torch_gpu_memory():
    """Release all torch GPU memory. Safe to call multiple times, even if torch not loaded."""
    try:
        import gc
        import torch
        if not torch.cuda.is_available():
            return
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        # Try allocator reset for stubborn cached memory
        try:
            if hasattr(torch.cuda, 'memory') and hasattr(torch.cuda.memory, '_set_allocator_settings'):
                torch.cuda.memory._set_allocator_settings("")
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass
        reserved = torch.cuda.memory_reserved() / 1024 / 1024
        logger.info("Torch GPU memory released: %.0fMB still reserved", reserved)
    except ImportError:
        pass
    except Exception as e:
        logger.debug("Torch GPU release error: %s", e)


async def _trigger_ollama_gpu_rediscovery(job_id: str, provider):
    """After releasing torch VRAM, force Ollama to re-discover GPU.

    Ollama caches GPU state from startup. If discovery failed (timeout) or
    the GPU was full (torch hogging VRAM), all subsequent loads use CPU.
    Loading a model with num_gpu=99 AND a vision request triggers a fresh
    GPU scan for both the LLM and the CLIP vision encoder.
    """
    if not hasattr(provider, '_host'):
        return False
    try:
        host = provider._host
        vision_model = provider._vision_model
        logger.info("[%s] Triggering Ollama GPU re-discovery after VRAM release...", job_id)

        # First clear any CPU-loaded models
        if hasattr(provider, 'clear_vram'):
            await provider.clear_vram()
        await asyncio.sleep(2)

        # Generate a tiny 1x1 test image for vision probe
        import base64 as _b64
        _tiny_img = _b64.b64encode(
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
            b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
            b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
            b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
        ).decode()

        # Load vision model with GPU forced AND an image to trigger CLIP GPU allocation
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{host}/api/chat",
                json={
                    "model": vision_model,
                    "messages": [{"role": "user", "content": "test", "images": [_tiny_img]}],
                    "stream": False,
                    "options": {"num_gpu": 99, "num_predict": 1},
                },
                timeout=120,
            )
            if resp.status_code == 200:
                ps = await client.get(f"{host}/api/ps", timeout=10)
                if ps.status_code == 200:
                    for m in ps.json().get("models", []):
                        if m.get("size_vram", 0) > 0:
                            logger.info(
                                "[%s] Ollama GPU re-discovery succeeded — %s on GPU (%.0fMB VRAM)",
                                job_id, m.get("name", ""), m.get("size_vram", 0) / 1024 / 1024,
                            )
                            # Don't clear — leave model loaded so scene analysis uses GPU
                            if hasattr(provider, '_force_cpu'):
                                provider._force_cpu = False
                            return True
                logger.warning("[%s] Ollama GPU re-discovery: model still on CPU", job_id)
                # Unload CPU model so scene analysis can retry on GPU
                if hasattr(provider, 'clear_vram'):
                    await provider.clear_vram()
                return False
            elif resp.status_code == 500:
                # OOM during GPU load — model won't fit. Let scene analysis handle CPU fallback
                logger.warning("[%s] Ollama GPU re-discovery: vision model OOM on GPU (HTTP 500)", job_id)
                if hasattr(provider, 'clear_vram'):
                    await provider.clear_vram()
                return False
            else:
                logger.warning("[%s] Ollama GPU re-discovery failed: HTTP %d", job_id, resp.status_code)
                return False
    except Exception as e:
        logger.warning("[%s] Ollama GPU re-discovery error: %s", job_id, e)
        return False


# Dedicated thread pool for base64 frame encoding so it never competes
# with the default executor or the Whisper transcription pool.
_b64_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="b64enc")

# ── Pipeline stage timeouts ──────────────────────────────────────────
_METADATA_TIMEOUT = 120            # 2 min for FFprobe metadata
_EXTRACTION_TIMEOUT = 600          # 10 min for frame + audio extraction
_SUMMARY_CLIP_TIMEOUT = 900        # 15 min for summary + clip detection
_B64_ENCODE_TIMEOUT = 300          # 5 min for base64 frame encoding


# Pure-Python helpers live in pipeline_helpers so unit tests can import
# them without pulling in the full LLM provider stack. Re-export the
# public names so existing pipeline.py call sites keep working.
from backend.services.pipeline_helpers import (  # noqa: E402
    _hash_file_sha256,
    _maybe_use_cached_extraction,
    _write_extraction_manifest,
    _stage_timer,
    _record_pipeline_warning,
    _drain_pipeline_telemetry,
    is_synthetic_scene,
)

# ── Pipeline heartbeat — prevents >15s gaps in progress updates ──────
class _PipelineHeartbeat:
    """Emits keepalive messages when no real progress update has been sent."""

    def __init__(self, job_id: str, interval: float = 15.0):
        self.job_id = job_id
        self.interval = interval
        self.last_emit = _time.monotonic()
        self.current_stage = ""
        self.stage_start = _time.monotonic()
        self._task: asyncio.Task | None = None

    def touch(self, stage: str = ""):
        """Call whenever a real progress event is emitted."""
        self.last_emit = _time.monotonic()
        if stage and stage != self.current_stage:
            self.current_stage = stage
            self.stage_start = _time.monotonic()

    async def _run(self):
        """Background loop that checks for staleness every 5 seconds."""
        try:
            while True:
                await asyncio.sleep(5.0)
                elapsed_since_emit = _time.monotonic() - self.last_emit
                if elapsed_since_emit >= self.interval and self.current_stage:
                    stage_elapsed = int(_time.monotonic() - self.stage_start)
                    mins, secs = divmod(stage_elapsed, 60)
                    msg = f"Still processing... ({self.current_stage} \u2014 {mins}m {secs}s elapsed)"
                    # Only broadcast via WebSocket — don't update DB to avoid
                    # overwriting real progress values with heartbeat messages.
                    await broadcast_ws(self.job_id, {
                        "type": "heartbeat",
                        "message": msg,
                    })
                    self.last_emit = _time.monotonic()
        except asyncio.CancelledError:
            pass

    def start(self):
        self._task = asyncio.create_task(self._run())

    def stop(self):
        if self._task:
            self._task.cancel()
            self._task = None


# Active heartbeats per job
_heartbeats: dict[str, _PipelineHeartbeat] = {}

# Semaphore to limit concurrent analyses
_analysis_semaphore: asyncio.Semaphore | None = None

# WebSocket broadcast registry
_ws_subscribers: dict[str, list] = {}

# Cancellation events — set() means "please cancel"
_cancel_events: dict[str, asyncio.Event] = {}


class CancelledError(Exception):
    """Raised when a job is cancelled by the user."""


def request_cancel(job_id: str):
    """Signal a running job to stop at the next checkpoint."""
    ev = _cancel_events.get(job_id)
    if ev:
        ev.set()
        logger.info(f"Cancellation requested for job {job_id}")


def is_cancel_requested(job_id: str) -> bool:
    ev = _cancel_events.get(job_id)
    return ev.is_set() if ev else False


def _check_cancelled(job_id: str):
    """Raise CancelledError if the job has been cancelled."""
    if is_cancel_requested(job_id):
        raise CancelledError(f"Job {job_id} was cancelled by user")


def get_semaphore() -> asyncio.Semaphore:
    global _analysis_semaphore
    if _analysis_semaphore is None:
        _analysis_semaphore = asyncio.Semaphore(settings.CONCURRENT_ANALYSES)
    return _analysis_semaphore


def register_ws_subscriber(job_id: str, ws):
    if job_id not in _ws_subscribers:
        _ws_subscribers[job_id] = []
    _ws_subscribers[job_id].append(ws)


def unregister_ws_subscriber(job_id: str, ws):
    if job_id in _ws_subscribers:
        _ws_subscribers[job_id] = [w for w in _ws_subscribers[job_id] if w is not ws]
        if not _ws_subscribers[job_id]:
            del _ws_subscribers[job_id]


async def broadcast_ws(job_id: str, message: dict):
    """Broadcast a message to all WebSocket subscribers for a job."""
    from enum import Enum
    # Pre-sanitize: ensure all values are JSON-safe primitives (no Enum remnants)
    safe_message = {}
    for k, v in message.items():
        if isinstance(v, Enum):
            safe_message[k] = str(v.value) if hasattr(v, 'value') else str(v)
        else:
            safe_message[k] = v
    subscribers = _ws_subscribers.get(job_id, [])
    dead = []
    for ws in subscribers:
        try:
            await ws.send_json(safe_message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        unregister_ws_subscriber(job_id, ws)


async def _update_progress(job_id: str, status: str, progress: int, message: str):
    """Update job progress in DB and broadcast via WebSocket.
    If a cancel has been requested, raises CancelledError instead of
    writing a stale progress update that would overwrite the 'cancelled' status."""
    if is_cancel_requested(job_id):
        raise CancelledError(f"Job {job_id} was cancelled by user")
    await database.update_job_status(
        job_id,
        status=status,
        progress=progress,
        progress_message=message,
    )
    await broadcast_ws(job_id, {
        "type": "status",
        "status": status,
        "progress": progress,
        "message": message,
    })
    # Touch heartbeat so it knows we just emitted a real update.
    # Use human-friendly stage names for heartbeat messages.
    hb = _heartbeats.get(job_id)
    if hb:
        _stage_labels = {
            "extracting_frames": "frame extraction",
            "transcribing": "transcription",
            "analyzing_scenes": "scene analysis",
            "generating_summary": "summary generation",
            "detecting_clips": "clip detection",
        }
        stage_label = _stage_labels.get(status, status) if isinstance(status, str) else str(status)
        hb.touch(stage_label)


async def _background_post_processing(job_id: str, transcript: list, orchestrator, job):
    """Run transcript polishing and subtitle translation in background after analysis.

    These are quality-of-life improvements that don't affect clip detection.
    Running them after COMPLETE status saves ~5+ minutes on the critical path.
    """
    # ── Transcript polishing ──
    if settings.AI_TRANSCRIPT_CORRECTION and transcript:
        try:
            from backend.services.transcript_corrector import correct_transcript, _adaptive_batch_size
            logger.info("[%s] Background transcript polishing started (%d segments)", job_id, len(transcript))

            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "transcript_polishing",
                "status": "running",
                "message": "Polishing transcript in background...",
            })

            _polish_info = orchestrator.get_text_model_info()
            _batch_size = _adaptive_batch_size(len(transcript))
            _total_batches = -(-len(transcript) // _batch_size)
            _remaining_waves = -(- max(0, _total_batches - 1) // 3)
            _per_batch = 150 if _polish_info.get("is_thinking") else 90
            # Scale timeout with segment count — 955 segments at ~7s/batch of 8 = ~835s
            _estimated_time = (_total_batches * _per_batch) * 1.5
            _correction_timeout = max(180, min(1800, int(_estimated_time) + 60))
            logger.info(
                "[%s] Polishing timeout: %ds (segments=%d, batches=%d, per_batch=%ds)",
                job_id, _correction_timeout, len(transcript), _total_batches, _per_batch,
            )

            # Reframer engine auto-detects language; corrector re-detects.
            whisper_lang = ""

            # If Whisper used task="translate", the transcript is already English
            # regardless of the source language. Tell the corrector it's English
            # so it doesn't apply Japanese-specific corrections to English text.
            _source = job.language.strip().lower() if job.language else ""
            if not _source:
                _source = whisper_lang
            _whisper_translated = (
                job.subtitle_language
                and job.subtitle_language.strip().lower() == "en"
                and _source and _source != "en"
            )
            correction_lang = "en" if _whisper_translated else whisper_lang

            polished = await asyncio.wait_for(
                correct_transcript(transcript, orchestrator, job_id=job_id, language=correction_lang),
                timeout=_correction_timeout,
            )
            await database.update_job_status(job_id, transcript=list(polished))
            transcript = polished  # Use polished version for translation below

            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "transcript_polishing",
                "status": "complete",
                "message": "Transcript polished",
            })
            logger.info("[%s] Background transcript polishing complete", job_id)
        except Exception as e:
            logger.warning("[%s] Background transcript polishing failed: %s", job_id, e)
            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "transcript_polishing",
                "status": "failed",
                "message": f"Polishing skipped: {str(e)[:80]}",
            })

    # ── Subtitle translation ──
    if job.subtitle_language and transcript:
        source_lang = job.language or ""
        target_lang = job.subtitle_language.strip().lower()

        # Source language is auto-detected by the translator when empty.

        # If Whisper used task="translate", the transcript is already in English.
        # Store it as translated_transcript and skip LLM translation.
        whisper_did_translate = (
            target_lang == "en"
            and source_lang
            and source_lang != "en"
        )

        if whisper_did_translate:
            logger.info(
                "[%s] Whisper native translate produced English text — "
                "storing as translated_transcript (skipping LLM translation)",
                job_id,
            )
            await database.update_job_status(
                job_id,
                translated_transcript=list(transcript),
            )
            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "subtitle_translation",
                "status": "complete",
                "message": "English subtitles ready (Whisper native translation)",
            })
        elif target_lang and target_lang != source_lang:
            from backend.services.translator import translate_segments_with_fallback, SUPPORTED_LANGUAGES
            target_name = SUPPORTED_LANGUAGES.get(target_lang, target_lang)
            source_name = SUPPORTED_LANGUAGES.get(source_lang, source_lang) if source_lang else "auto-detected"
            logger.info("[%s] Background subtitle translation: %s → %s (%d segments)",
                        job_id, source_name, target_name, len(transcript))

            await broadcast_ws(job_id, {
                "type": "background_task",
                "task": "subtitle_translation",
                "status": "running",
                "message": f"Translating subtitles to {target_name}...",
            })

            # Scale timeout with segment count — allow extra time for model pull + fallback
            _trans_timeout = max(600, len(transcript) * 4)
            try:
                orchestrator.reset_circuit_breaker()
                translated = await asyncio.wait_for(
                    translate_segments_with_fallback(
                        transcript,
                        source_language=source_lang if source_lang else "auto",
                        target_language=target_lang,
                        orchestrator=orchestrator,
                    ),
                    timeout=_trans_timeout,
                )

                changed = sum(1 for t, o in zip(translated, transcript) if t.text != o.text)
                await database.update_job_status(
                    job_id,
                    translated_transcript=list(translated),
                )

                await broadcast_ws(job_id, {
                    "type": "background_task",
                    "task": "subtitle_translation",
                    "status": "complete",
                    "message": f"Subtitles translated to {target_name} ({changed}/{len(translated)} segments)",
                })
                logger.info("[%s] Translated %d/%d segments to %s",
                            job_id, changed, len(translated), target_lang)

            except Exception as e:
                logger.error("[%s] Translation failed: %s", job_id, e)
                await broadcast_ws(job_id, {
                    "type": "background_task",
                    "task": "subtitle_translation",
                    "status": "failed",
                    "message": f"Translation failed: {str(e)[:80]}",
                })


async def run_analysis(job_id: str):
    """Execute the full analysis pipeline for a video job."""
    # Set up cancellation event for this job
    _cancel_events[job_id] = asyncio.Event()
    sem = get_semaphore()

    # Broadcast immediately so the Analysis page shows status while waiting
    # for the semaphore (especially when another analysis is already running)
    await _update_progress(
        job_id, JobStatus.QUEUED, 1,
        "Preparing analysis pipeline...",
    )

    async with sem:
        # Start heartbeat for this job
        hb = _PipelineHeartbeat(job_id, interval=15.0)
        _heartbeats[job_id] = hb
        hb.start()
        # Resolve the job's owner so we can apply their per-user
        # settings (API keys + model picks + whisper choices) over the
        # global config for the lifetime of this analysis. Falls back
        # to a no-op overlay when the job has no owner (legacy data).
        from backend.app.auth.settings_overlay import overlay_user_settings
        _job_for_owner = await database.load_job(job_id)
        _owner_id = getattr(_job_for_owner, "owner_user_id", "") if _job_for_owner else ""
        try:
            async with overlay_user_settings(_owner_id) as _overlay:
                if _overlay:
                    logger.info(
                        "[%s] applied per-user settings overlay: %d keys (owner=%s)",
                        job_id,
                        sum(1 for k, v in _overlay.items() if v),
                        (_owner_id or "")[:8],
                    )
                await _run_analysis_inner(job_id)
        except CancelledError:
            logger.info(f"Job {job_id} cancelled by user")
            await database.update_job_status(
                job_id,
                status=JobStatus.CANCELLED,
                progress_message="Cancelled by user",
            )
            await broadcast_ws(job_id, {
                "type": "cancelled",
                "message": "Job cancelled by user",
            })
        except Exception as e:
            logger.exception(f"Analysis pipeline failed for {job_id}")
            # Preserve last known progress so the frontend can show where it
            # failed instead of the bar collapsing to 0%.
            current = await database.load_job(job_id)
            last_pct = current.progress if current and current.progress else 0
            await database.update_job_status(
                job_id,
                status=JobStatus.FAILED,
                progress=last_pct,
                progress_message=f"Failed at {last_pct}%: {str(e)[:120]}",
                error=str(e),
            )
            await broadcast_ws(job_id, {
                "type": "error",
                "message": f"Analysis failed: {str(e)}",
            })
        finally:
            # Stop heartbeat and clean up
            hb.stop()
            _heartbeats.pop(job_id, None)
            _cancel_events.pop(job_id, None)
            # Even when the job didn't finish cleanly, persist whatever
            # stage timings + warnings we collected so the UI can show
            # where it died. Best-effort: any DB error is logged but
            # never re-raised from the cleanup path.
            try:
                _t, _w = _drain_pipeline_telemetry(job_id)
                if _t or _w:
                    await database.update_job_status(
                        job_id,
                        timings=_t,
                        pipeline_warnings=_w,
                    )
            except Exception as _te:
                logger.info("[%s] telemetry drain failed: %s", job_id, _te)


def _select_dominant_face(faces, last_x=None):
    """Pick the most prominent face from a list of FaceInfo objects.

    Scoring:
      - 35% face size (larger = closer to camera = more important)
      - 25% lip motion (speaking subject is usually the focus)
      - 15% centeredness (cinematographers frame subjects near center)
      - 25% continuity (prefer tracking the same subject as last frame)

    Returns the winning FaceInfo, or None if faces is empty.
    """
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    best = None
    best_score = -1.0
    for f in faces:
        # Size score — larger face area = more prominent (max at 5% of frame)
        area = f.width * f.height / 10000.0  # normalize: 100*100=10000
        size_score = min(1.0, area / 0.05)

        # Lip motion score — speaking subjects are the focus
        lip_score = min(1.0, f.lip_aperture / 0.05) if f.lip_aperture > 0 else 0.0

        # Centeredness — subjects near frame center are typically the focus
        center_dist = abs(f.nose_x - 50) / 50.0
        center_score = 1.0 - center_dist

        # Continuity — prefer the subject we were already tracking
        continuity_score = 0.0
        if last_x is not None:
            x_dist = abs(f.nose_x - last_x)
            if x_dist < 15:
                continuity_score = 1.0 - (x_dist / 15.0)

        total = (
            0.35 * size_score
            + 0.25 * lip_score
            + 0.15 * center_score
            + 0.25 * continuity_score
        )
        if total > best_score:
            best_score = total
            best = f

    return best


async def _run_analysis_inner(job_id: str):
    """Analysis pipeline driven by the clipai_reframer engine transplant.

    Stages: frame/audio extraction -> ReframeEngine (Perceiver -> Planner ->
    Smoother) -> bridge conversion -> VLM summary -> clip extraction -> save.
    """
    from backend.models import TranscriptSegment, SceneDescription, ClipCandidate

    job = await database.load_job(job_id)
    if not job:
        raise RuntimeError(f"Job {job_id} not found")

    video_path = job.file_path
    job_dir = f"/data/uploads/{job_id}"
    frames_dir = os.path.join(job_dir, "frames")
    audio_path = os.path.join(job_dir, "audio.wav")
    os.makedirs(frames_dir, exist_ok=True)

    _pipeline_start = _time.monotonic()
    _pipeline_start_iso = datetime.now(timezone.utc).isoformat()
    await database.update_job_status(job_id, analysis_started_at=_pipeline_start_iso)

    def cancel_check():
        _check_cancelled(job_id)

    custom_prompts = load_prompts()
    orchestrator = AIOrchestrator(
        ws_broadcast=broadcast_ws,
        custom_prompts=custom_prompts,
    )

    loop = asyncio.get_event_loop()

    # ── Stage 1: probe + audio extraction ──────────────────────────
    await _update_progress(job_id, JobStatus.EXTRACTING_FRAMES, 3,
                           "Reading video metadata...")
    async with _stage_timer(job_id, "metadata"):
        metadata = await get_video_metadata(video_path)

    source_width = int(metadata.get("width") or 1920)
    source_height = int(metadata.get("height") or 1080)
    video_duration = float(metadata.get("duration") or 0.0)
    video_fps = float(metadata.get("fps") or 30.0)

    await database.update_job_status(
        job_id,
        duration=video_duration,
        resolution=metadata.get("resolution", ""),
        fps=video_fps,
        file_size_mb=metadata.get("file_size_mb", 0.0),
    )

    await _update_progress(job_id, JobStatus.EXTRACTING_FRAMES, 5,
                           "Extracting audio track...")
    try:
        async with _stage_timer(job_id, "audio extraction"):
            await extract_audio(video_path, audio_path, cancel_check=cancel_check,
                                precondition=True)
    except Exception as e:  # noqa: BLE001 — audio is read directly by the engine too
        logger.warning("[%s] audio extraction failed (non-fatal): %s", job_id, e)

    cancel_check()

    # ── Stage 2: ReframeEngine analysis (Perceiver -> Planner -> Smoother) ──
    _log_gpu_memory(job_id, "pre-engine")
    await _update_progress(job_id, JobStatus.ANALYZING_SCENES, 8,
                           "Analyzing video (faces, motion, scenes)...")

    def _engine_progress(pct: float):
        try:
            asyncio.run_coroutine_threadsafe(
                _update_progress(
                    job_id, JobStatus.ANALYZING_SCENES,
                    int(8 + max(0.0, min(1.0, pct)) * 42),
                    f"Analyzing video... {int(max(0.0, min(1.0, pct)) * 100)}%",
                ),
                loop,
            )
        except Exception:  # noqa: BLE001
            pass

    engine = ReframeEngine(
        video_path,
        sample_fps=5.0,
        aspect_ratio="9:16",
        source_language="auto",
    )
    async with _stage_timer(job_id, "reframer_engine"):
        reframer_plan = await asyncio.to_thread(engine.analyze, _engine_progress)
    perception = engine.perception

    # Whisper ran inside the Perceiver — free its VRAM before the VLM stage.
    await _release_whisper_vram(job_id)
    _log_gpu_memory(job_id, "post-engine")

    n_faces = sum(1 for v in perception.face_timeline.values() if v) if perception else 0
    logger.info(
        "[%s] Engine complete: %d face samples, %d scene cuts, %d strategies",
        job_id, n_faces, len(getattr(perception, "scene_cuts", []) or []),
        len(getattr(reframer_plan, "strategy_log", []) or []),
    )

    # ── Stage 3: bridge conversion to Fez data contracts ───────────
    await _update_progress(job_id, JobStatus.ANALYZING_SCENES, 53,
                           "Converting analysis to render plan...")
    async with _stage_timer(job_id, "bridge_conversion"):
        render_plan = to_fez_render_plan(
            reframer_plan, perception,
            src_w=source_width, src_h=source_height,
            target_w=1080, target_h=1920,
            fps=video_fps, total_duration=video_duration,
        )
        violations = render_plan.validate()
        if violations:
            for v in violations:
                logger.warning("[%s] RenderPlan violation: %s", job_id, v)
        else:
            logger.info("[%s] RenderPlan valid: %d ops", job_id, len(render_plan.ops))

        scene_dicts = to_fez_scenes(
            perception, reframer_plan,
            video_path=video_path, frames_dir=frames_dir,
        )
        transcript_dicts = to_fez_transcript(
            getattr(perception, "transcript_segments", []) or [],
            getattr(perception, "speaker_timeline", {}) or {},
        )

    scenes = [SceneDescription(**s) for s in scene_dicts]
    transcript = [TranscriptSegment(**t) for t in transcript_dicts]

    await database.update_job_status(
        job_id,
        render_plan=render_plan.to_dict(),
        scenes=scenes,
        transcript=transcript,
        scene_cut_timestamps=[c / 1000.0 for c in
                              getattr(perception, "scene_cuts", []) or []],
    )
    await _update_progress(
        job_id, JobStatus.ANALYZING_SCENES, 56,
        f"Analysis complete: {len(scenes)} scenes, {len(transcript)} segments",
    )
    cancel_check()

    # ── Stage 4: VLM summary ───────────────────────────────────────
    await _update_progress(job_id, JobStatus.GENERATING_SUMMARY, 60,
                           "Generating video summary...")
    summary = None
    provider_used = {}
    try:
        async with _stage_timer(job_id, "summary"):
            summary, summary_provider = await orchestrator.generate_summary(
                transcript, scenes, job_id,
            )
            provider_used["summary"] = summary_provider
    except Exception as e:  # noqa: BLE001
        logger.warning("[%s] VLM summary failed, using transcript fallback: %s",
                        job_id, e)
        try:
            summary = VideoSummary(**build_summary_from_transcript(transcript, scenes))
        except Exception as e2:  # noqa: BLE001
            logger.warning("[%s] summary fallback failed: %s", job_id, e2)
            summary = VideoSummary(
                overview="Summary unavailable.",
                key_topics=[],
                tone="unknown",
                estimated_audience="general",
                content_category="generic",
            )

    await _release_whisper_vram(job_id)
    cancel_check()

    # ── Stage 5: clip extraction ───────────────────────────────────
    await _update_progress(job_id, JobStatus.DETECTING_CLIPS, 78,
                           "Detecting viral clips...")
    clips = []
    try:
        config_path = os.path.join(settings.BASE_DIR, "clipper_config.json") \
            if hasattr(settings, "BASE_DIR") else "clipper_config.json"
        clipper_config = ClipperConfig.load(config_path)

        def _clip_progress(pct: float):
            try:
                asyncio.run_coroutine_threadsafe(
                    _update_progress(
                        job_id, JobStatus.DETECTING_CLIPS,
                        int(78 + max(0.0, min(1.0, pct)) * 17),
                        f"Detecting clips... {int(max(0.0, min(1.0, pct)) * 100)}%",
                    ),
                    loop,
                )
            except Exception:  # noqa: BLE001
                pass

        clip_extractor = ClipExtractor(
            video_path=video_path,
            perception=perception,
            plan=reframer_plan,
            config=clipper_config,
            transcript_segments=getattr(perception, "transcript_segments", []) or [],
        )
        async with _stage_timer(job_id, "clip_extraction"):
            raw_clips = await asyncio.to_thread(clip_extractor.run, _clip_progress)
        clips = [ClipCandidate(**c) for c in to_fez_clips(raw_clips)]
        provider_used["clips"] = "clipai_reframer"
    except Exception as e:  # noqa: BLE001
        logger.warning("[%s] clip extraction failed (non-fatal): %s", job_id, e)

    # ── Stage 6: persist + complete ────────────────────────────────
    await _update_progress(job_id, JobStatus.DETECTING_CLIPS, 96,
                           "Saving analysis results...")

    perception_summary = {
        "engine": "clipai_reframer",
        "face_samples": n_faces,
        "scene_cuts": len(getattr(perception, "scene_cuts", []) or []),
        "strategies": [s.get("strategy", "")
                       for s in getattr(reframer_plan, "strategy_log", []) or []],
        "detected_language": getattr(perception, "detected_language", ""),
    }

    _elapsed = _time.monotonic() - _pipeline_start
    await database.update_job_status(
        job_id,
        summary=summary,
        clips=clips,
        provider_used=provider_used,
        dense_tracking_summary=perception_summary,
        analysis_duration_seconds=_elapsed,
        status=JobStatus.COMPLETE,
        progress=100,
        progress_message="Analysis complete",
    )
    await broadcast_ws(job_id, {"type": "complete", "message": "Analysis complete"})
    logger.info("[%s] Analysis complete in %.1fs (%d clips, %d scenes)",
                job_id, _elapsed, len(clips), len(scenes))

    # Background quality-of-life work (transcript polish + translation).
    try:
        asyncio.create_task(
            _background_post_processing(job_id, transcript, orchestrator, job)
        )
    except Exception as e:  # noqa: BLE001
        logger.info("[%s] background post-processing not started: %s", job_id, e)
