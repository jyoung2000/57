"""Extracted from clipai_reframer.py — ClipAI Reframer engine."""
import cv2
import numpy as np
import json
import subprocess
import threading
import os
import sys
import math
import logging
import time as _time
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Callable, Dict
from pathlib import Path

logger = logging.getLogger("clipai.reframer_planner")

from backend.services.reframer_models import (
    ReframeLogger, get_logger, reset_logger, RenderPlan, ReframerRenderPlan,
    interpolate_x, clamp_x, _face_overlaps_person, LedgerBin, CoverageLedger,
    PerceptionResult, SceneSignals, AdaptiveParams,
)

class Planner:
    """Route scenes to strategies, emit keyframed RenderPlan."""

    def __init__(self, perc: PerceptionResult, ar_w: int = 9, ar_h: int = 16):
        self.p = perc
        self.ar_w = ar_w
        self.ar_h = ar_h

        # Compute crop dimensions from aspect ratio
        # Key insight: we're cropping FROM a 16:9 source.
        # For any target ratio narrower than source: crop width (full height)
        # For any target ratio wider/equal to source: crop height (full width)
        src_ratio = perc.src_w / perc.src_h  # e.g. 1.778 for 16:9
        target_ratio = ar_w / ar_h

        if target_ratio < src_ratio:
            # Target is narrower/taller than source → crop width, keep full height
            self.crop_h = perc.src_h
            self.crop_w = round(perc.src_h * ar_w / ar_h)
            self.crop_y = 0
        else:
            # Target is wider/same as source → crop height, keep full width
            self.crop_w = perc.src_w
            self.crop_h = round(perc.src_w * ar_h / ar_w)
            self.crop_y = max(0, (perc.src_h - self.crop_h) // 2)

        self.crop_w = min(self.crop_w, perc.src_w)
        self.crop_h = min(self.crop_h, perc.src_h)
        self.max_x = max(0, perc.src_w - self.crop_w)
        self.is_live_action = perc.is_live_action

        # Target output resolution (scale to common sizes)
        if ar_h >= ar_w:
            self.target_h = 1920
            self.target_w = round(1920 * ar_w / ar_h)
        else:
            self.target_w = 1920
            self.target_h = round(1920 * ar_h / ar_w)

        self.sample_times = sorted(perc.face_timeline.keys())

    def generate(self) -> RenderPlan:
        log = get_logger()
        log.start_timer('plan')
        log.log_stage('CLASSIFY', 'Segmenting scenes and routing strategies',
                       crop_w=self.crop_w, crop_h=self.crop_h,
                       crop_y=self.crop_y, max_x=self.max_x,
                       target=f'{self.target_w}x{self.target_h}',
                       aspect=f'{self.ar_w}:{self.ar_h}')

        plan = RenderPlan(
            source_width=self.p.src_w,
            source_height=self.p.src_h,
            target_width=self.target_w,
            target_height=self.target_h,
            fps=self.p.fps,
            duration_ms=self.p.duration_ms,
            crop_w=self.crop_w,
            crop_h=self.crop_h,
            crop_y=self.crop_y,
        )

        scenes = self._segment_scenes()
        log.log_stage('CLASSIFY', f'Segmented into {len(scenes)} scenes')

        # Log what audio intelligence data is available for reframing
        n_speech = len(self.p.speech_active)
        n_transcript = len(self.p.transcript_segments)
        n_speaker_map = len(self.p.track_speaker_map)
        if n_speech > 0:
            log.log_stage('CLASSIFY',
                f'Using Whisper speech data for reframing: '
                f'{n_speech} speech timestamps, {n_transcript} segments, '
                f'{n_speaker_map} track-speaker links')
        else:
            log.log_stage('CLASSIFY',
                'No audio data available — reframing uses visual-only face scoring')

        # ── REAL TRACKS FILTER ──
        # A "real" track is one that has accumulated enough samples across the
        # whole video to be plausibly a person, not a phantom. With 5 fps
        # sampling and many short-lived ghost tracks, anything under ~25
        # samples (5 seconds of cumulative screen time) is almost certainly
        # noise — toys, posters, art, edge artifacts, or briefly-glimpsed
        # background figures. Both the classifier and the safety pass use
        # this gate so phantom tracks don't drive strategy or corrective cuts.
        global_track_counts = {}
        for faces in self.p.face_timeline.values():
            seen_tracks = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen_tracks.add(tid)
            for tid in seen_tracks:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        self._real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}
        log.log_stage('CLASSIFY',
            f'Real-track filter: {len(self._real_tracks)}/{len(global_track_counts)} '
            f'tracks have ≥25 samples (≥5s of screen time)')

        # ── SPEAKER LOCK ──
        # Use Whisper transcript segments as natural utterance boundaries.
        # For each segment, find the real track with the most mouth motion
        # during that segment — that's the active speaker. Build a map
        # of (segment_start_ms, segment_end_ms) → locked_track_id.
        # Both S1 and S2 consult this map and snap the crop to the locked
        # track for the duration of the segment, producing crisp
        # speaker-locked cuts instead of frame-by-frame drift.
        self._speaker_lock = self._build_speaker_lock()
        # Count words that have timestamps
        total_words = sum(len(seg.get('words', [])) for seg in self.p.transcript_segments)
        log.log_stage('CLASSIFY',
            f'Speaker lock: {len(self._speaker_lock)} locks '
            f'({"word-level" if total_words > 0 else "segment-level"}, '
            f'{total_words} words, {len(self.p.transcript_segments)} segments)')

        all_kf = []
        # Measure global content signals once for parameter derivation context
        global_signals = self._measure_global_signals()
        log.log_stage('CLASSIFY',
            f'Global signals: face_density={global_signals.face_density:.2f}, '
            f'motion_energy={global_signals.motion_energy:.2f}, '
            f'speech_density={global_signals.speech_density:.2f}, '
            f'face_persistence={global_signals.face_persistence:.2f}')
        log.log_stage('CLASSIFY',
            f'Content type: {"LIVE-ACTION (face-priority mode)" if self.is_live_action else "animated/other (standard mode)"}')

        # ── TACT: Log coverage ledger report ──
        if self.p.coverage_ledger:
            report = self.p.coverage_ledger.coverage_report()
            status_str = ', '.join(f'{k}: {v}%' for k, v in report['status_pct'].items())
            log.log_stage('CLASSIFY',
                f'TACT coverage: {report["coverage_ratio"]:.1%} '
                f'({report["total_bins"]} bins) — {status_str}')
            if global_signals.quarantine_ratio > 0:
                log.log_stage('CLASSIFY',
                    f'TACT events: music={global_signals.music_density:.1%}, '
                    f'crowd={global_signals.crowd_density:.1%}, '
                    f'silence={global_signals.silence_density:.1%}, '
                    f'quarantined={global_signals.quarantine_ratio:.1%}, '
                    f'confidence_mean={global_signals.confidence_mean:.2f}')

        for i, (s_start, s_end) in enumerate(scenes):
            signals = self._measure_scene_signals(s_start, s_end, global_signals)
            params = self._derive_params(signals)
            kfs = self._decide_adaptive(s_start, s_end, params)
            all_kf.extend(kfs)
            plan.strategy_log.append({
                'time_range': [s_start, s_end],
                'strategy': params.strategy_label,
            })
            plan.scenes.append({
                'start_ms': s_start, 'end_ms': s_end, 'strategy': params.strategy_label
            })
            dur_sec = (s_end - s_start) / 1000
            log.log_stage('DECIDE',
                f'Scene {i+1}/{len(scenes)}: '
                f'{s_start/1000:.1f}-{s_end/1000:.1f}s ({dur_sec:.1f}s) → '
                f'{params.strategy_label} ({len(kfs)} keyframes)')

        # Sort and deduplicate by time
        all_kf.sort(key=lambda k: k['time_ms'])
        deduped = []
        seen = set()
        for kf in all_kf:
            if kf['time_ms'] not in seen:
                seen.add(kf['time_ms'])
                deduped.append(kf)
        plan.keyframes = deduped

        # ── SPEAKER LOCK APPLICATION ──
        # Walk the keyframes and override positions inside speaker-locked
        # utterance segments. For each lock, we:
        #   1. Insert a hard-cut keyframe at the lock's start_ms snapping to
        #      the locked anchor_x (the median position of the active speaker
        #      during this utterance).
        #   2. Replace the x-position of every existing keyframe inside the
        #      lock window with the locked anchor_x.
        #   3. Remove keyframes that would jitter the position within the lock.
        #
        # The result: the crop sits on the active speaker for the duration
        # of their utterance, then cuts cleanly to the next speaker on the
        # next lock boundary. No drift, no per-sample reactions to fidgety
        # listeners.
        if self._speaker_lock:
            locked_count = 0
            inserted_anchors = 0

            # Build a fast lookup: for each kf, find which lock (if any) covers it
            new_kfs = []
            for kf in plan.keyframes:
                t = kf['time_ms']
                lock = self._get_speaker_lock_at(t)
                if lock is not None:
                    # Override the kf's x position with the speaker anchor.
                    # Keep its time and transition style so we don't mess up
                    # transition timing across non-locked → locked boundaries.
                    if kf['x'] != lock['anchor_x']:
                        kf = {**kf, 'x': lock['anchor_x']}
                        locked_count += 1
                new_kfs.append(kf)

            # Insert a hard-cut anchor at the start of each speaker lock that
            # doesn't already have a keyframe within ±50ms. This guarantees
            # the lock activates cleanly.
            existing_times = {kf['time_ms'] for kf in new_kfs}
            for lock in self._speaker_lock:
                anchor_t = lock['start_ms']
                # Skip if a kf already exists very near this time
                if any(abs(t - anchor_t) < 50 for t in existing_times):
                    continue
                new_kfs.append({
                    'time_ms': anchor_t,
                    'x': lock['anchor_x'],
                    'transition': 'cut',
                    'transition_ms': 0,
                })
                existing_times.add(anchor_t)
                inserted_anchors += 1

            new_kfs.sort(key=lambda k: k['time_ms'])
            plan.keyframes = new_kfs

            log.log_stage('DECIDE',
                f'Speaker lock applied: {locked_count} keyframes overridden, '
                f'{inserted_anchors} segment-start anchors inserted')

        # ── FINAL SAFETY: Scan every sample, insert corrections where faces are missed ──
        # The strategies may leave gaps where the interpolated crop doesn't cover faces.
        # This pass walks every sample time, checks the interpolated crop, and inserts
        # a correction keyframe whenever a face is detected but not in the crop.
        # Only acts on real tracks (precomputed above) — phantoms are ignored.
        corrected = 0
        inserted = 0

        def _real_faces_at(t):
            """Return only faces from real tracks at time t."""
            return [f for f in self.p.face_timeline.get(t, [])
                    if f.get('track_id', -1) in self._real_tracks]

        # Pass 1: Fix existing keyframes
        for kf in plan.keyframes:
            t = kf['time_ms']
            x = kf['x']

            # Speaker-locked keyframes: only correct if face is completely
            # outside the crop (HIGH severity). Don't correct off-center
            # positioning within speaker locks — the lock knows who to show.
            is_speaker_locked = self._get_speaker_lock_at(t) is not None

            best_face = None
            best_score = -1
            speech_at_t = self.p.speech_active.get(t, False)
            if not speech_at_t:
                for dt2 in [-100, 100, -200, 200]:
                    if self.p.speech_active.get(t + dt2, False):
                        speech_at_t = True
                        break

            for dt in [0, -100, 100, -200, 200]:
                faces = _real_faces_at(t + dt)
                for f in faces:
                    conf_w = max(0.15, f.get('confidence', 0.5))
                    if speech_at_t:
                        # Hybrid (Option B): mouth-first, motion as tiebreaker
                        score = (f.get('mouth_motion', 0) * 15.0 +
                                 f.get('motion', 0) * 2.0 +
                                 f.get('area', 0) * 0.0001) * conf_w
                    else:
                        score = (f.get('saliency', 0) +
                                 f.get('mouth_motion', 0) * 2 +
                                 f.get('area', 0) * 0.0001) * conf_w
                    if score > best_score:
                        best_score = score
                        best_face = f

            if best_face is None:
                continue

            face_cx = best_face['cx']
            # Check if face is in the crop at all
            if not (x <= face_cx <= x + self.crop_w):
                # Face completely outside crop — always correct, even speaker-locked
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                kf['x'] = new_x
                corrected += 1
            elif not is_speaker_locked:
                # Check centering (center half) — only for non-locked keyframes
                center_left = x + self.crop_w // 4
                center_right = x + (3 * self.crop_w) // 4
                if not (center_left <= face_cx <= center_right):
                    kf['x'] = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                    corrected += 1

        # Pass 2: Check interpolated positions at every sample time
        # and insert new keyframes where faces are missed.
        # Only consider real-track faces here too — phantom detections
        # shouldn't trigger corrective cuts.
        existing_times = {kf['time_ms'] for kf in plan.keyframes}
        new_kfs = []

        for t in self.sample_times:
            if t in existing_times:
                continue  # already has a keyframe

            faces = _real_faces_at(t)
            if not faces:
                continue

            # What would the interpolated crop position be at this time?
            interp_x = clamp_x(interpolate_x(plan.keyframes, t), self.max_x)

            # Is the best face in the interpolated crop?
            speech_at_t = self.p.speech_active.get(t, False)
            if speech_at_t:
                # Hybrid (Option B): mouth-first, motion as tiebreaker
                best_face = max(faces, key=lambda f: (
                    f.get('mouth_motion', 0) * 15.0 +
                    f.get('motion', 0) * 2.0 +
                    f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
            else:
                best_face = max(faces, key=lambda f: (
                    f.get('saliency', 0) + f.get('mouth_motion', 0) * 2 +
                    f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
            face_cx = best_face['cx']

            if not (interp_x <= face_cx <= interp_x + self.crop_w):
                # Face completely outside the interpolated crop — insert correction
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                new_kfs.append({
                    'time_ms': t, 'x': new_x,
                    'transition': 'cut', 'transition_ms': 0
                })
                inserted += 1

        if new_kfs:
            plan.keyframes.extend(new_kfs)
            plan.keyframes.sort(key=lambda k: k['time_ms'])
            # Dedupe
            seen = set()
            deduped2 = []
            for kf in plan.keyframes:
                if kf['time_ms'] not in seen:
                    seen.add(kf['time_ms'])
                    deduped2.append(kf)
            plan.keyframes = deduped2

        if corrected > 0 or inserted > 0:
            log.log_stage('DECIDE',
                f'Safety pass: corrected {corrected} keyframes, '
                f'inserted {inserted} new corrections '
                f'(total: {len(plan.keyframes)} keyframes)')

        elapsed = log.stop_timer('plan')
        log.log_stage('DECIDE', f'RenderPlan complete: {len(deduped)} keyframes, '
                       f'{len(plan.scenes)} scenes in {elapsed:.2f}s',
                       strategies=[s['strategy'] for s in plan.strategy_log])

        return plan

    # ── Scene segmentation ──

    def _segment_scenes(self) -> List[Tuple[int, int]]:
        """Segment based on visual cuts only — NOT face count changes.
        Face count changes are too noisy for real content (detections flicker)."""
        raw_cuts = sorted(set([0] + self.p.scene_cuts + [self.p.duration_ms]))

        # Deduplicate cuts within 1 second
        deduped = [raw_cuts[0]]
        for c in raw_cuts[1:]:
            if c - deduped[-1] >= 1000:
                deduped.append(c)
        if deduped[-1] != self.p.duration_ms:
            deduped.append(self.p.duration_ms)

        scenes = []
        for i in range(len(deduped) - 1):
            if deduped[i+1] - deduped[i] >= 500:
                scenes.append((deduped[i], deduped[i+1]))

        if not scenes:
            scenes = [(0, self.p.duration_ms)]

        # Merge tiny scenes (< 3s) into neighbors — real podcast scenes are longer
        merged = [scenes[0]]
        for i in range(1, len(scenes)):
            s, e = scenes[i]
            if e - s < 3000 and merged:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))

        return merged if merged else [(0, self.p.duration_ms)]

    def _build_speaker_lock(self) -> List[dict]:
        """Build speaker-locked segments using word-level timestamps.

        Instead of one lock per transcript segment (which can span 30+
        seconds), this uses per-word timing to identify speaker changes
        mid-sentence. For each word's time window, the track with the most
        mouth motion is the speaker. Consecutive words with the same speaker
        are grouped into a single lock.

        This means if speaker A talks for 5 seconds then speaker B
        interrupts, the lock switches to B within 200ms of the interruption
        — not after 30 seconds when the segment ends.

        When word-level data isn't available, falls back to segment-level
        locks (same as before).
        """
        if not self.p.transcript_segments:
            return []

        real_tracks = getattr(self, '_real_tracks', set())
        log = get_logger()

        # Collect all words across all segments
        all_words = []
        for seg in self.p.transcript_segments:
            if seg.get('words'):
                for w in seg['words']:
                    all_words.append(w)

        if all_words:
            return self._build_word_level_locks(all_words, real_tracks, log)
        else:
            return self._build_segment_level_locks(real_tracks)

    def _build_word_level_locks(self, all_words, real_tracks, log) -> List[dict]:
        """Build locks from word-level timestamps — sub-second speaker tracking.

        TACT enhancements:
          - Quarantined words (hallucinations) are skipped entirely
          - Mouth motion is weighted by word confidence (high conf = strong signal)
          - Speaker switches require minimum confidence (prevents noisy switches)
        """
        locks = []
        ledger = self.p.coverage_ledger  # may be None for non-TACT runs

        # For each word, find which track has the most mouth motion during
        # that word's time window. This identifies the speaker per word.
        word_speakers = []  # [{start, end, track_id, anchor_cx, confidence}, ...]
        quarantined_skipped = 0

        for w in all_words:
            w_start_ms = int(w['start'] * 1000)
            w_end_ms = int(w['end'] * 1000)
            if w_end_ms - w_start_ms < 50:
                w_end_ms = w_start_ms + 200  # minimum 200ms window

            # ── TACT: Skip quarantined words (hallucinations) ──
            if ledger:
                bin_key = (w_start_ms // ledger.bin_width_ms) * ledger.bin_width_ms
                b = ledger.bins.get(bin_key)
                if b and b.status == 'quarantined':
                    quarantined_skipped += 1
                    continue

            # ── TACT: Get word confidence for weighting ──
            word_confidence = w.get('confidence', 1.0)
            if ledger:
                bin_key = (w_start_ms // ledger.bin_width_ms) * ledger.bin_width_ms
                b = ledger.bins.get(bin_key)
                if b and b.confidence > 0:
                    word_confidence = b.confidence

            # Find track with most mouth motion during this word,
            # weighted by word confidence
            track_mouth = {}
            track_cx = {}
            for t in self.sample_times:
                if t < w_start_ms - 100 or t > w_end_ms + 100:
                    continue
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid < 0 or (real_tracks and tid not in real_tracks):
                        continue
                    # Weight mouth motion by word confidence
                    weighted_motion = f.get('mouth_motion', 0) * word_confidence
                    track_mouth[tid] = track_mouth.get(tid, 0) + weighted_motion
                    track_cx.setdefault(tid, []).append(f['cx'])

            if not track_mouth:
                continue

            best_tid = max(track_mouth, key=track_mouth.get)
            if track_cx.get(best_tid):
                # Use position clustering for the anchor
                cxs = track_cx[best_tid]
                if len(cxs) >= 2:
                    bucket_size = max(100, self.crop_w // 3)
                    buckets = {}
                    for cx in cxs:
                        buckets.setdefault(cx // bucket_size, []).append(cx)
                    best_bucket = max(buckets.values(), key=len)
                    anchor_cx = int(np.median(best_bucket))
                else:
                    anchor_cx = cxs[0]
            else:
                continue

            word_speakers.append({
                'start': w['start'],
                'end': w['end'],
                'track_id': best_tid,
                'anchor_cx': anchor_cx,
                'confidence': word_confidence,
                'mouth_score': track_mouth.get(best_tid, 0),
            })

        if not word_speakers:
            return []

        # Pre-compute scene cut set for fast lookup
        scene_cuts_set = set(self.p.scene_cuts)

        # ── Majority-vote smoothing: 3-word sliding window ──
        # Instead of trusting per-word speaker attribution (noisy),
        # take the majority track over a 3-word window. This prevents
        # single-frame mouth-motion spikes from switching the speaker.
        if len(word_speakers) >= 3:
            smoothed = []
            for i in range(len(word_speakers)):
                window_start = max(0, i - 1)
                window_end = min(len(word_speakers), i + 2)
                window = word_speakers[window_start:window_end]
                # Count track_id votes in the window
                vote_counts = {}
                for ws in window:
                    tid = ws['track_id']
                    vote_counts[tid] = vote_counts.get(tid, 0) + 1
                majority_tid = max(vote_counts, key=vote_counts.get)
                ws_copy = dict(word_speakers[i])
                ws_copy['track_id'] = majority_tid
                smoothed.append(ws_copy)
            word_speakers = smoothed

        # Group consecutive words with the same speaker into locks
        # Each lock accumulates evidence: mouth scores, confidences, word count
        current_lock = {
            'start_ms': int(word_speakers[0]['start'] * 1000),
            'end_ms': int(word_speakers[0]['end'] * 1000),
            'track_id': word_speakers[0]['track_id'],
            'anchor_cxs': [word_speakers[0]['anchor_cx']],
            'mouth_scores': [word_speakers[0].get('mouth_score', 0)],
            'confidences': [word_speakers[0].get('confidence', 1.0)],
            'word_count': 1,
        }

        for ws in word_speakers[1:]:
            ws_start = int(ws['start'] * 1000)
            ws_end = int(ws['end'] * 1000)

            # ── Scene-cut awareness: break locks at shot boundaries ──
            # A scene cut means a new camera angle — the speaker lock from
            # the previous shot shouldn't carry over because face positions
            # change completely. Check if any scene cut falls between the
            # current lock's end and this word's start.
            crosses_cut = False
            for cut_ms in scene_cuts_set:
                if current_lock['end_ms'] < cut_ms <= ws_start:
                    crosses_cut = True
                    break

            # Same speaker, close in time, no scene cut → extend current lock
            if (ws['track_id'] == current_lock['track_id']
                    and ws_start - current_lock['end_ms'] < 1000
                    and not crosses_cut):
                current_lock['end_ms'] = ws_end
                current_lock['anchor_cxs'].append(ws['anchor_cx'])
                current_lock['mouth_scores'].append(ws.get('mouth_score', 0))
                current_lock['confidences'].append(ws.get('confidence', 1.0))
                current_lock['word_count'] += 1
            else:
                # ── TACT: Require minimum confidence for speaker switches ──
                # Low-confidence words shouldn't trigger camera jumps
                if ws.get('confidence', 1.0) < 0.6 and not crosses_cut:
                    # Extend current lock instead of switching
                    current_lock['end_ms'] = ws_end
                    current_lock['word_count'] += 1
                    continue

                # Speaker changed (or scene cut) → finalize and switch
                self._finalize_lock(current_lock, locks)
                current_lock = {
                    'start_ms': ws_start,
                    'end_ms': ws_end,
                    'track_id': ws['track_id'],
                    'anchor_cxs': [ws['anchor_cx']],
                    'mouth_scores': [ws.get('mouth_score', 0)],
                    'confidences': [ws.get('confidence', 1.0)],
                    'word_count': 1,
                }

        self._finalize_lock(current_lock, locks)

        log.log_stage('CLASSIFY',
            f'Word-level speaker lock: {len(locks)} locks from '
            f'{len(word_speakers)} word-speaker pairs'
            + (f' ({quarantined_skipped} hallucinated words skipped)'
               if quarantined_skipped > 0 else ''))

        return locks

    def _finalize_lock(self, current_lock, locks):
        """Convert a raw lock dict into a finalized speaker lock entry.

        Evidence-based validation — a lock is valid when the accumulated
        evidence proves this face IS the active speaker, regardless of how
        long they appear on screen. A speaker on camera for 100ms with clear
        mouth motion during a high-confidence word is a legitimate lock.
        A face visible for 3 seconds with zero mouth motion is noise.

        Evidence score = accumulated_mouth_motion × mean_confidence × word_count_factor
          - mouth_motion: sum of per-word mouth motion scores (from face timeline)
          - confidence: mean TACT word confidence (0–1)
          - word_count_factor: log(1 + word_count) — one word can be enough,
            but more words increase confidence
        """
        duration_ms = current_lock['end_ms'] - current_lock['start_ms']
        mouth_scores = current_lock.get('mouth_scores', [])
        confidences = current_lock.get('confidences', [])
        word_count = current_lock.get('word_count', len(mouth_scores))

        # Compute evidence score
        total_mouth = sum(mouth_scores) if mouth_scores else 0
        mean_conf = float(np.mean(confidences)) if confidences else 0.5
        word_factor = float(np.log1p(word_count))  # log(1 + n): 1 word → 0.69, 3 → 1.39, 10 → 2.4

        evidence = total_mouth * mean_conf * word_factor

        # Minimum evidence threshold:
        #   - 1 word with strong mouth motion (0.5) and high confidence (0.9):
        #     evidence = 0.5 * 0.9 * 0.69 = 0.31 → VALID
        #   - 1 word with weak mouth motion (0.05) and low confidence (0.3):
        #     evidence = 0.05 * 0.3 * 0.69 = 0.01 → INVALID (noise)
        #   - 5 words with moderate mouth motion (0.2 each) and decent confidence (0.7):
        #     evidence = 1.0 * 0.7 * 1.79 = 1.25 → VALID
        min_evidence = 0.15

        if evidence < min_evidence:
            return  # insufficient evidence — this lock is noise

        # Use clustered position for the anchor
        cxs = current_lock['anchor_cxs']
        if len(cxs) >= 2:
            bucket_size = max(100, self.crop_w // 3)
            buckets = {}
            for cx in cxs:
                buckets.setdefault(cx // bucket_size, []).append(cx)
            best_bucket = max(buckets.values(), key=len)
            anchor_cx = int(np.median(best_bucket))
        else:
            anchor_cx = cxs[0]

        locks.append({
            'start_ms': current_lock['start_ms'],
            'end_ms': current_lock['end_ms'],
            'track_id': current_lock['track_id'],
            'anchor_x': clamp_x(anchor_cx - self.crop_w // 2, self.max_x),
            'mouth_score': round(evidence, 3),
            'word_count': word_count,
        })

    def _build_segment_level_locks(self, real_tracks) -> List[dict]:
        """Fallback: segment-level locks when word timestamps unavailable."""
        locks = []
        for seg in self.p.transcript_segments:
            seg_start_ms = int(seg['start_sec'] * 1000)
            seg_end_ms = int(seg['end_sec'] * 1000)
            if seg_end_ms - seg_start_ms < 300:
                continue

            track_mouth_total = {}
            track_positions = {}
            for t in self.sample_times:
                if t < seg_start_ms or t > seg_end_ms:
                    continue
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid < 0 or (real_tracks and tid not in real_tracks):
                        continue
                    track_mouth_total[tid] = (
                        track_mouth_total.get(tid, 0) + f.get('mouth_motion', 0))
                    track_positions.setdefault(tid, []).append(f['cx'])

            if not track_mouth_total:
                continue

            speaker_tid = max(track_mouth_total, key=track_mouth_total.get)
            speaker_score = track_mouth_total[speaker_tid]
            seg_dur_sec = (seg_end_ms - seg_start_ms) / 1000.0
            if speaker_score < 0.02 * max(1.0, seg_dur_sec):
                continue

            if speaker_tid in track_positions and track_positions[speaker_tid]:
                cxs = track_positions[speaker_tid]
                if len(cxs) >= 3:
                    bucket_size = max(100, self.crop_w // 3)
                    buckets = {}
                    for cx in cxs:
                        buckets.setdefault(cx // bucket_size, []).append(cx)
                    best_bucket = max(buckets.values(), key=len)
                    anchor_cx = int(np.median(best_bucket))
                else:
                    anchor_cx = int(np.median(cxs))
                anchor_x = clamp_x(anchor_cx - self.crop_w // 2, self.max_x)
            else:
                anchor_x = self.max_x // 2

            locks.append({
                'start_ms': seg_start_ms,
                'end_ms': seg_end_ms,
                'track_id': speaker_tid,
                'anchor_x': anchor_x,
                'mouth_score': round(speaker_score, 4),
            })

        return locks

    def _get_speaker_lock_at(self, time_ms: int) -> Optional[dict]:
        """Return the speaker lock active at time_ms, or None."""
        for lock in self._speaker_lock:
            if lock['start_ms'] <= time_ms <= lock['end_ms']:
                return lock
        return None

    # ═══════════════════════════════════════════════════════════════════════
    #  SIGNAL MEASUREMENT — Content tells us how to reframe it
    # ═══════════════════════════════════════════════════════════════════════

    def _is_speech_active(self, t: int) -> bool:
        """Check if speech is active at time t.
        Uses TACT coverage ledger when available (confidence-gated),
        falls back to boolean speech_active with ±200ms tolerance."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b:
                return b.status == 'covered_speech' and b.confidence > 0.4
            return False
        # Fallback: existing boolean speech_active (±200ms tolerance)
        if self.p.speech_active.get(t, False):
            return True
        for dt in [-100, 100, -200, 200]:
            if self.p.speech_active.get(t + dt, False):
                return True
        return False

    def _speech_confidence_at(self, t: int) -> float:
        """Return ASR confidence at time t (0.0–1.0).
        Returns 1.0 for non-TACT runs where speech is active, 0.0 otherwise."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b and b.status in ('covered_speech', 'low_confidence'):
                return b.confidence
            return 0.0
        return 1.0 if self._is_speech_active(t) else 0.0

    def _audio_event_at(self, t: int) -> Optional[str]:
        """Return the audio event type at time t (music/applause/laughter/etc).
        Returns None if no event or TACT not available."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b and b.event_type:
                return b.event_type
        return self.p.audio_events.get(t)

    def _is_quarantined_at(self, t: int) -> bool:
        """Check if audio at time t is quarantined (hallucination)."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b:
                return b.status == 'quarantined'
        return False

    def _measure_global_signals(self) -> SceneSignals:
        """Measure content-wide signal characteristics."""
        s = SceneSignals()
        total = len(self.sample_times) or 1

        face_counts = [len(self.p.face_timeline.get(t, [])) for t in self.sample_times]
        s.face_density = float(np.mean(face_counts)) if face_counts else 0

        track_counts = {}
        for t in self.sample_times:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and tid in self._real_tracks:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        if track_counts:
            s.face_persistence = float(np.mean([c / total for c in track_counts.values()]))
            s.dominant_track_share = max(track_counts.values()) / total
        else:
            s.face_persistence = 0
            s.dominant_track_share = 0

        motions = [self.p.motion_timeline.get(t, 0) for t in self.sample_times]
        s.motion_energy = float(np.mean(motions)) if motions else 0

        speech_count = sum(1 for t in self.sample_times if self._is_speech_active(t))
        s.speech_density = speech_count / total

        # ── TACT: Populate event-based signal densities ──
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            all_bins = list(ledger.bins.values())
            n_bins = max(1, len(all_bins))
            s.music_density = sum(1 for b in all_bins
                                  if b.event_type == 'music') / n_bins
            s.silence_density = sum(1 for b in all_bins
                                    if b.status == 'covered_silence') / n_bins
            s.crowd_density = sum(1 for b in all_bins
                                  if b.event_type in ('applause', 'crowd', 'laughter')) / n_bins
            speech_bins = [b for b in all_bins if b.status == 'covered_speech']
            s.confidence_mean = (float(np.mean([b.confidence for b in speech_bins]))
                                 if speech_bins else 0.0)
            s.quarantine_ratio = sum(1 for b in all_bins
                                     if b.status == 'quarantined') / n_bins

        areas = []
        frame_area = max(1, self.p.src_w * self.p.src_h)
        for t in self.sample_times:
            for f in self.p.face_timeline.get(t, []):
                areas.append(f.get('area', 0) / frame_area)
        s.face_area_ratio = float(np.mean(areas)) if areas else 0

        dur_min = max(0.01, self.p.duration_ms / 60000.0)
        s.cut_rate_per_min = len(self.p.scene_cuts) / dur_min

        # ── Universal subject signals ──
        person_count = sum(1 for t in self.sample_times
                          if self.p.person_timeline.get(t))
        s.person_density = person_count / total

        sal_intensities = [self.p.saliency_hotspot[t]['intensity']
                          for t in self.sample_times
                          if t in self.p.saliency_hotspot]
        s.saliency_strength = float(np.mean(sal_intensities)) if sal_intensities else 0

        return s

    def _measure_scene_signals(self, start: int, end: int,
                                global_sig: SceneSignals) -> SceneSignals:
        """Measure signal characteristics for a specific scene."""
        s = SceneSignals()
        samples = [t for t in self.sample_times if start <= t < end]
        n = len(samples) or 1

        face_counts = [len(self.p.face_timeline.get(t, [])) for t in samples]
        s.face_density = float(np.mean(face_counts)) if face_counts else 0

        scene_tracks = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and tid in self._real_tracks:
                    scene_tracks[tid] = scene_tracks.get(tid, 0) + 1
        if scene_tracks:
            s.face_persistence = float(np.mean([c / n for c in scene_tracks.values()]))
            s.dominant_track_share = max(scene_tracks.values()) / n
        else:
            s.face_persistence = 0
            s.dominant_track_share = 0

        # Spatial spread
        if len(scene_tracks) >= 2:
            track_medians = {}
            for t in samples:
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid in scene_tracks:
                        track_medians.setdefault(tid, []).append(f['cx'])
            if len(track_medians) >= 2:
                medians = [int(np.median(cxs)) for cxs in track_medians.values()]
                s.spatial_spread = (max(medians) - min(medians)) / max(1, self.crop_w)

        motions = [self.p.motion_timeline.get(t, 0) for t in samples]
        s.motion_energy = float(np.mean(motions)) if motions else 0

        speech_count = sum(1 for t in samples if self._is_speech_active(t))
        s.speech_density = speech_count / n

        # ── TACT: Populate event-based signal densities for this scene ──
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            scene_bins = [ledger.bins.get((t // ledger.bin_width_ms) * ledger.bin_width_ms)
                          for t in samples]
            scene_bins = [b for b in scene_bins if b is not None]
            n_bins = max(1, len(scene_bins))
            s.music_density = sum(1 for b in scene_bins
                                  if b.event_type == 'music') / n_bins
            s.silence_density = sum(1 for b in scene_bins
                                    if b.status == 'covered_silence') / n_bins
            s.crowd_density = sum(1 for b in scene_bins
                                  if b.event_type in ('applause', 'crowd', 'laughter')) / n_bins
            speech_bins = [b for b in scene_bins if b.status == 'covered_speech']
            s.confidence_mean = (float(np.mean([b.confidence for b in speech_bins]))
                                 if speech_bins else 0.0)
            s.quarantine_ratio = sum(1 for b in scene_bins
                                     if b.status == 'quarantined') / n_bins

        # Speaker alternation
        if len(scene_tracks) >= 2 and speech_count > 0:
            prev_best = None
            switches = 0
            for t in samples:
                if not self._is_speech_active(t):
                    continue
                best_tid = None
                best_mouth = 0.0
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid in scene_tracks:
                        m = f.get('mouth_motion', 0)
                        if m > best_mouth:
                            best_mouth = m
                            best_tid = tid
                if best_tid is not None and best_mouth > 0.005:
                    if prev_best is not None and best_tid != prev_best:
                        switches += 1
                    prev_best = best_tid
            s.speaker_alternation = switches / max(1, speech_count)

        areas = []
        frame_area = max(1, self.p.src_w * self.p.src_h)
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                areas.append(f.get('area', 0) / frame_area)
        s.face_area_ratio = float(np.mean(areas)) if areas else 0

        hotspots = [self.p.motion_hotspot.get(t) for t in samples]
        active_hs = [h for h in hotspots if h and h['intensity'] > 0.02]
        if len(active_hs) >= 2:
            hxs = [h['cx'] for h in active_hs]
            spread = max(hxs) - min(hxs)
            s.motion_concentration = 1.0 - min(1.0, spread / max(1, self.p.src_w))
        else:
            s.motion_concentration = 0.5

        scene_cuts = [c for c in self.p.scene_cuts if start <= c <= end]
        scene_dur_min = max(0.01, (end - start) / 60000.0)
        s.cut_rate_per_min = len(scene_cuts) / scene_dur_min

        # ── Universal subject signals ──
        person_count = sum(1 for t in samples if self.p.person_timeline.get(t))
        s.person_density = person_count / n

        sal_intensities = [self.p.saliency_hotspot[t]['intensity']
                          for t in samples if t in self.p.saliency_hotspot]
        s.saliency_strength = float(np.mean(sal_intensities)) if sal_intensities else 0

        return s

    def _derive_params(self, s: SceneSignals) -> AdaptiveParams:
        """Derive continuous adaptive parameters from measured signals.

        NO genre labels, NO strategy strings. Just continuous functions
        mapping signal measurements to behavior parameters.

        stability_demand = how much the content wants the crop to hold still
        speaker_demand = how much the content is speech-driven
        action_demand = how much the content wants responsive tracking
        """
        p = AdaptiveParams()

        inv_motion = 1.0 - min(1.0, s.motion_energy / 5.0)
        stability_demand = (s.face_persistence * 0.35
                            + s.speech_density * 0.35
                            + inv_motion * 0.30)

        speaker_demand = (s.speech_density * 0.40
                          + s.speaker_alternation * 0.35
                          + min(1.0, s.spatial_spread) * 0.25)

        inv_face = 1.0 - min(1.0, s.face_density / 3.0)
        action_demand = (min(1.0, s.motion_energy / 5.0) * 0.50
                         + inv_face * 0.25
                         + min(1.0, s.cut_rate_per_min / 30.0) * 0.25)

        # Deadzone
        # Deadzone — minimum movement to trigger a crop update.
        # PROPORTIONAL to crop width so it works on all resolutions:
        #   640px source (crop_w=202): deadzone = 6–16px (3–8%)
        #   3840px source (crop_w=1215): deadzone = 36–97px (3–8%)
        base_dz = 0.03 + stability_demand * 0.04 - action_demand * 0.02
        base_dz = max(0.03, min(0.08, base_dz))
        p.deadzone_px = max(8, int(self.crop_w * base_dz))

        # Hold time
        p.hold_ms = int(200 + stability_demand * 600 - action_demand * 200)
        p.hold_ms = max(100, min(1000, p.hold_ms))

        # ── Fast-cut damper ──
        # When the source has rapid cuts (>10/min), increase hold time and
        # deadzone so the camera doesn't chase every split-second appearance.
        # Proportional to crop width so it works on all resolutions.
        if s.cut_rate_per_min > 10:
            cut_damper = min(1.0, (s.cut_rate_per_min - 10) / 20.0)
            p.hold_ms = max(p.hold_ms, int(400 + cut_damper * 400))
            p.deadzone_px = max(p.deadzone_px, int(self.crop_w * (0.03 + cut_damper * 0.03)))

        # Transition style
        if speaker_demand > 0.4 and s.spatial_spread > 0.3:
            p.use_cut = True
            p.transition_ms = 0
        elif action_demand > 0.6:
            p.use_cut = False
            p.transition_ms = int(100 + (1.0 - action_demand) * 300)
        else:
            p.use_cut = False
            p.transition_ms = int(150 + stability_demand * 200)

        # Speaker weight
        p.speaker_weight = min(1.0, s.speech_density * 0.8 + s.speaker_alternation * 0.4)

        # Anchor blend (0=live, 1=home) — keep moderate to follow face
        # through camera angle changes within a scene. Deadzone handles
        # frame-to-frame noise; anchor_blend just adds gentle stabilization.
        # After SFace consolidation, tracks can span multiple camera angles,
        # so high anchor_blend would fight the face's actual position.
        p.anchor_blend = min(0.40, stability_demand * 0.35 + speaker_demand * 0.15)

        # Responsiveness
        p.responsiveness = max(0.2, min(1.0, 0.3 + action_demand * 0.5 +
                                         (1.0 - stability_demand) * 0.3))

        # ── Universal subject tracking: motion_weight ──
        # How much to trust motion/saliency signals when no face is detected.
        # Derived from signal measurements, not genre labels.
        #   High motion + low faces → follow motion strongly
        #   High person density → follow persons (YOLO), less motion chasing
        #   High saliency → stable anchor on visually important region
        #   Low everything → hold center / last good position
        if s.face_density < 0.1:
            # No faces: signal-derive the motion weight
            motion_factor = min(1.0, s.motion_energy / 5.0)
            # Persons (YOLO) reduce motion_weight because we have a better signal
            person_dampening = s.person_density * 0.4
            p.motion_weight = max(0.1, min(0.9,
                motion_factor * 0.6 + (1.0 - s.motion_concentration) * 0.2
                - person_dampening))
        else:
            # Faces present: motion is barely used (face scoring dominates)
            p.motion_weight = 0.1

        # Label for logging only
        if s.face_density < 0.1 and s.person_density > 0.3:
            p.strategy_label = 'adaptive_person'
        elif s.face_density < 0.1 and action_demand > 0.5:
            p.strategy_label = 'adaptive_motion'
        elif s.face_density < 0.1 and s.saliency_strength > 0.3:
            p.strategy_label = 'adaptive_saliency'
        elif speaker_demand > 0.4 and s.spatial_spread > 0.3:
            p.strategy_label = 'adaptive_speaker'
        elif s.face_density > 0.05:
            p.strategy_label = 'adaptive_face'
        else:
            p.strategy_label = 'adaptive_center'

        # ── TACT: Event-aware strategy modifiers ──
        # Override strategy when the coverage ledger reveals non-speech events.
        # These modifiers only activate when the ledger provides event data.

        # MUSIC SCENE: de-prioritize mouth-motion, follow movement/saliency
        if s.music_density > 0.5:
            p.speaker_weight = min(p.speaker_weight, 0.1)
            p.responsiveness = max(p.responsiveness, 0.6)
            p.strategy_label = 'tact_music_follow'

        # CROWD/APPLAUSE: hold steady, don't chase individual faces
        elif s.crowd_density > 0.4:
            p.speaker_weight = 0.0
            p.deadzone_px = max(p.deadzone_px, int(self.crop_w * 0.12))
            p.hold_ms = max(p.hold_ms, 800)
            p.strategy_label = 'tact_crowd_hold'

        # HIGH-CONFIDENCE DIALOGUE: trust speaker lock fully
        elif s.speech_density > 0.6 and s.confidence_mean > 0.8:
            p.speaker_weight = min(1.0, s.speech_density * 0.9 +
                                    s.speaker_alternation * 0.4)
            p.strategy_label = 'tact_speaker_high_conf'

        # LOW-CONFIDENCE SPEECH: blend speaker lock with face heuristics
        elif s.speech_density > 0.3 and s.confidence_mean < 0.5:
            p.speaker_weight = min(0.6, s.speech_density * 0.4)
            p.strategy_label = 'tact_speaker_low_conf'

        # QUARANTINE-HEAVY: this scene has hallucination issues
        # Discount speaker lock to avoid ghost-lock camera snaps
        if s.quarantine_ratio > 0.15:
            p.speaker_weight *= 0.3
            if 'tact' not in p.strategy_label:
                p.strategy_label = 'tact_quarantine_discount'

        return p

    # ═══════════════════════════════════════════════════════════════════════
    #  UNIVERSAL DECIDE — One function for all content types
    # ═══════════════════════════════════════════════════════════════════════

    def _decide_adaptive(self, start: int, end: int, params: AdaptiveParams) -> List[dict]:
        """Universal keyframe generator — snappy, locked on the active subject.

        Core behavior:
          - LOCK: crop dead-centers on the active face at all times
          - SNAP: when the active subject changes, hard cut instantly
          - HOLD: resist switching targets for hold_ms to prevent flicker
          - ANCHOR: while holding on a target, blend toward home position
                    for stability (no drift from small head movements)
          - PROTECT: ensure face edges aren't clipped at crop boundaries
        """
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            x = clamp_x(self.max_x // 2, self.max_x)
            return [{'time_ms': start, 'x': x, 'transition': 'cut', 'transition_ms': 0}]

        # Reset EMA target at scene boundary (each scene starts fresh)
        if hasattr(self, '_ema_target'):
            del self._ema_target

        # Build per-track home positions (median cx → crop position)
        track_cxs = {}
        track_widths = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and (not self._real_tracks or tid in self._real_tracks):
                    track_cxs.setdefault(tid, []).append(f['cx'])
                    track_widths.setdefault(tid, []).append(f.get('w', 0))

        track_homes = {}
        for tid, cxs in track_cxs.items():
            # Cluster positions to avoid averaging across camera angles
            if len(cxs) >= 3:
                bucket_size = max(100, self.crop_w // 3)
                buckets = {}
                for cx in cxs:
                    key = cx // bucket_size
                    buckets.setdefault(key, []).append(cx)
                best_bucket = max(buckets.values(), key=len)
                home_cx = int(np.median(best_bucket))
            else:
                home_cx = int(np.median(cxs))
            track_homes[tid] = clamp_x(home_cx - self.crop_w // 2, self.max_x)

        kfs = []
        prev_x = None
        prev_target_tid = None
        last_switch_ms = start
        last_face_x = self.max_x // 2
        last_face_seen_ms = start - 10000  # long ago (no face seen yet)
        samples_holding = 0  # how many consecutive samples the camera has held position
        # ── Margin-based hysteresis state ──
        challenger_tid = None
        challenger_wins = 0

        # ── Temporal mouth motion accumulator ──
        # Track accumulated mouth motion per track over a sliding window.
        # This separates "has been speaking for the last second" (sustained
        # high mouth motion) from "smiled once" (single-frame spike).
        # At 5fps, window_size=5 = 1 second lookback.
        window_size = 5
        # Pre-build per-track mouth motion history for the entire scene
        track_mouth_history: Dict[int, List[float]] = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and (not self._real_tracks or tid in self._real_tracks):
                    track_mouth_history.setdefault(tid, []).append(
                        f.get('mouth_motion', 0))

        # Pre-compute per-sample accumulated mouth motion for each track
        # accumulated_mouth[sample_index] = {track_id: accumulated_value}
        accumulated_mouth: List[Dict[int, float]] = []
        for si, t in enumerate(samples):
            acc = {}
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid < 0 or (self._real_tracks and tid not in self._real_tracks):
                    continue
                # Look back up to window_size samples for this track
                history = track_mouth_history.get(tid, [])
                if not history:
                    acc[tid] = f.get('mouth_motion', 0)
                    continue
                # Find how far into this track's history we are
                # Count how many times this track has appeared up to sample si
                count = 0
                for prev_si in range(max(0, si - window_size), si + 1):
                    prev_t = samples[prev_si]
                    for pf in self.p.face_timeline.get(prev_t, []):
                        if pf.get('track_id', -1) == tid:
                            count += 1
                            acc[tid] = acc.get(tid, 0) + pf.get('mouth_motion', 0)
                            break
                # Normalize by window count so the value is an average, not a sum
                if tid in acc and count > 0:
                    acc[tid] = acc[tid] / count
            accumulated_mouth.append(acc)

        for si, t in enumerate(samples):
            faces = self.p.face_timeline.get(t, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not self._real_tracks
                               or f.get('track_id', -1) in self._real_tracks)]

            # Filter out non-human faces (figurines, artwork, logos)
            # by requiring overlap with a YOLO person detection
            persons_at_t = self.p.person_timeline.get(t, [])
            if persons_at_t and real_faces:
                human_faces = [f for f in real_faces
                               if _face_overlaps_person(f, persons_at_t)]
                if human_faces:  # only filter if we'd keep at least one
                    real_faces = human_faces

            speech_active = self._is_speech_active(t)
            switching = False
            subject_source = None  # reset each sample

            if real_faces:
                # Score faces using ACCUMULATED mouth motion (who's BEEN speaking)
                # instead of instantaneous mouth motion (who moved their mouth THIS frame)
                sw = params.speaker_weight if speech_active else params.speaker_weight * 0.2
                acc_mouth = accumulated_mouth[si] if si < len(accumulated_mouth) else {}

                # Compute mouth motion dominance: what fraction of total mouth
                # motion does each face have? If one face has 90% of the
                # accumulated mouth motion, it's clearly the speaker.
                total_acc_mouth = sum(acc_mouth.get(f.get('track_id', -1), 0)
                                     for f in real_faces) or 0.001

                # When speech is not active: face AREA is the primary signal.
                # The bigger face (closer to camera) is the subject to frame.
                # Without this, two similar-sized faces produce near-equal scores
                # and the camera sits between them, framing neither.
                area_weight = 8.0 if not speech_active else 2.0

                def face_score(f):
                    tid = f.get('track_id', -1)
                    # Use accumulated mouth motion (sustained speaking signal)
                    mouth_acc = acc_mouth.get(tid, f.get('mouth_motion', 0))
                    # Also keep instantaneous for responsiveness
                    mouth_inst = f.get('mouth_motion', 0)
                    # Blend: 70% accumulated (stability), 30% instantaneous (responsiveness)
                    mouth = mouth_acc * 0.7 + mouth_inst * 0.3

                    # Dominance bonus: if this face has most of the mouth motion,
                    # boost it further. This is the "who's the speaker" signal.
                    dominance = acc_mouth.get(tid, 0) / total_acc_mouth
                    dominance_bonus = dominance * 8.0  # strong bonus for dominant speaker

                    motion = f.get('motion', 0)
                    area_norm = f.get('area', 0) * 0.0001
                    saliency = f.get('saliency', 0)
                    speech_s = mouth * 20.0 + dominance_bonus
                    visual_s = motion * 3.0 + area_norm * area_weight + saliency
                    raw_score = sw * speech_s + (1 - sw) * visual_s
                    # Weight by detection confidence — validated false positives
                    # (background artwork, posters) have reduced confidence and
                    # should not compete with real human faces.
                    conf_weight = max(0.15, f.get('confidence', 0.5))
                    return raw_score * conf_weight

                # Score all faces
                scored = [(f, face_score(f)) for f in real_faces]
                scored.sort(key=lambda x: -x[1])
                best_face, best_score = scored[0]
                best_tid = best_face.get('track_id', -1)

                # ── Margin-based hysteresis ──
                # When speech is active, a small margin is enough to switch
                # (speaker changes are meaningful). When speech is NOT active,
                # require a much larger margin — visual-only differences between
                # similar faces are noise, not a reason to move the camera.
                margin_threshold = 5.0 if speech_active else 12.0

                if best_tid != prev_target_tid and prev_target_tid is not None:
                    # Check if the current target is still visible
                    incumbent_faces = [(f, s) for f, s in scored
                                       if f.get('track_id', -1) == prev_target_tid]

                    if not incumbent_faces:
                        # Current target LEFT THE FRAME → switch immediately
                        challenger_tid = None
                        challenger_wins = 0
                        # Allow the switch to proceed
                    else:
                        incumbent_score = incumbent_faces[0][1]
                        margin = best_score - incumbent_score

                        if margin > margin_threshold:
                            # LARGE margin → clear change, switch NOW
                            challenger_tid = None
                            challenger_wins = 0
                        else:
                            # SMALL margin → ambiguous, require confirmation
                            if best_tid == challenger_tid:
                                challenger_wins += 1
                            else:
                                challenger_tid = best_tid
                                challenger_wins = 1

                            if challenger_wins < 2:
                                # Not enough confirmation — keep incumbent
                                best_face = incumbent_faces[0][0]
                                best_tid = prev_target_tid
                                best_score = incumbent_score
                else:
                    # Same target as before — reset challenger
                    challenger_tid = None
                    challenger_wins = 0

                face_w = best_face.get('w', 0)
                face_h = best_face.get('h', 0)

                # ── True-center targeting with full-face containment ──
                # Goal: the ENTIRE face (plus breathing room) must be inside
                # the crop. Not just the face center — the full bounding box
                # including forehead and chin.
                #
                # Edge margin = half the face width + 15% padding. This ensures
                # the face is never clipped by the crop boundary, even when the
                # face is near the edge of the source frame.
                edge_margin = max(20, int(face_w * 0.65))

                # Start by centering the crop on the face center
                center_x = clamp_x(best_face['cx'] - self.crop_w // 2, self.max_x)

                # Compute face edges in source coordinates
                face_left = best_face['cx'] - face_w // 2
                face_right = best_face['cx'] + face_w // 2
                crop_left = center_x
                crop_right = center_x + self.crop_w

                # Full-face containment: if the face bbox + margin extends
                # beyond the crop boundary, shift the crop to contain it.
                if face_left < crop_left + edge_margin:
                    # Face is being clipped on the left side of the crop
                    center_x = clamp_x(face_left - edge_margin, self.max_x)
                elif face_right > crop_right - edge_margin:
                    # Face is being clipped on the right side of the crop
                    center_x = clamp_x(face_right + edge_margin - self.crop_w, self.max_x)

                # ── Hold enforcement ──
                if best_tid != prev_target_tid:
                    if (prev_x is not None
                            and t - last_switch_ms < params.hold_ms
                            and prev_target_tid is not None):
                        # Still in hold period — keep previous position
                        target_x = prev_x
                    else:
                        # Hold expired — SWITCH to new target with hard cut
                        switching = True
                        last_switch_ms = t
                        prev_target_tid = best_tid
                        # On switch: go directly to face center (no blending)
                        target_x = center_x
                else:
                    # Same target as before — blend home vs live
                    ab = params.anchor_blend * 0.5  # moderate reduction
                    if best_tid in track_homes:
                        home_x = track_homes[best_tid]
                        target_x = clamp_x(int(home_x * ab + center_x * (1 - ab)),
                                           self.max_x)
                    else:
                        target_x = center_x

                    # ── Post-blend face containment check ──
                    # The anchor_blend can pull the crop away from the face.
                    # Re-verify the face is fully inside the crop after blending.
                    blended_left = target_x
                    blended_right = target_x + self.crop_w
                    if face_left < blended_left + edge_margin:
                        target_x = clamp_x(face_left - edge_margin, self.max_x)
                    elif face_right > blended_right - edge_margin:
                        target_x = clamp_x(face_right + edge_margin - self.crop_w,
                                           self.max_x)

                last_face_x = target_x
                last_face_seen_ms = t  # remember when we last had a face
            else:
                # ── UNIVERSAL SUBJECT TRACKING (no face detected) ──
                subject_x = None
                subject_source = None

                # 1. YOLO person detection — best non-face signal.
                #    Only used when no face signal is available.
                persons = self.p.person_timeline.get(t, [])
                if subject_x is None and persons:
                    # ── Face proxy: if faces are visible, use the face
                    # position instead of person-box centroid ──
                    # Person boxes cover head-to-toe, so their cx may be
                    # offset from the face by 40-80px in dynamic poses.
                    all_faces_here = self.p.face_timeline.get(t, [])
                    high_conf = [f for f in all_faces_here
                                 if f.get('confidence', 0) >= 0.5
                                 and f.get('area', 0) > 400]
                    # Filter non-human faces using person overlap
                    if high_conf and persons:
                        human_hc = [f for f in high_conf
                                    if _face_overlaps_person(f, persons)]
                        if human_hc:
                            high_conf = human_hc
                    if high_conf:
                        # Use face position as proxy for person centering
                        proxy_face = max(high_conf, key=lambda f: f.get('area', 0))
                        person_cx = proxy_face['cx']
                    else:
                        # No face visible — use largest/most central person box
                        def person_score(p):
                            center_dist = abs(p['cx'] - self.p.src_w / 2) / max(1, self.p.src_w)
                            area_norm = p['area'] / max(1, self.p.src_w * self.p.src_h)
                            return area_norm * 3.0 + (1.0 - center_dist) * 1.0
                        best_person = max(persons, key=person_score)
                        person_cx = best_person['cx']

                    raw_x = clamp_x(person_cx - self.crop_w // 2, self.max_x)

                    # Person containment (only when using person box, not face proxy)
                    if not high_conf:
                        person_margin = max(20, int(best_person['w'] * 0.3))
                        person_left = best_person['x']
                        person_right = best_person['x'] + best_person['w']
                        if person_left < raw_x + person_margin:
                            raw_x = clamp_x(person_left - person_margin, self.max_x)
                        elif person_right > raw_x + self.crop_w - person_margin:
                            raw_x = clamp_x(person_right + person_margin - self.crop_w,
                                           self.max_x)

                    subject_x = raw_x
                    subject_source = 'person'

                # 2. Spectral saliency — finds visually important regions.
                #    Handles: static anime shots, text overlays, game HUDs,
                #    bright subjects on dark backgrounds.
                if subject_x is None:
                    sal = self.p.saliency_hotspot.get(t)
                    if sal and sal['intensity'] > 0.15:
                        subject_x = clamp_x(sal['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'saliency'

                # 3. Motion centroid — follows where the action is.
                #    Handles: racing, sports wide shots, anime fights,
                #    explosions, any fast-moving content.
                if subject_x is None:
                    hs = self.p.motion_hotspot.get(t)
                    if hs and hs['intensity'] > 0.02:
                        # Blend with hold position using motion_weight
                        mw = params.motion_weight
                        hotspot_x = clamp_x(hs['cx'] - self.crop_w // 2, self.max_x)
                        hold_x = prev_x if prev_x is not None else last_face_x
                        subject_x = clamp_x(int(mw * hotspot_x + (1 - mw) * hold_x),
                                           self.max_x)
                        subject_source = 'motion'

                # 4. Brightness/contrast center — when nothing else works,
                #    center on the brightest region of the frame.
                #    Handles: dark scenes with one bright element, explosions,
                #    energy beams, UI elements, any content where the "subject"
                #    is simply what stands out visually.
                if subject_x is None:
                    # Use the motion hotspot as a proxy for brightness center
                    # (the motion grid's cell_means correlate with visual activity)
                    hs = self.p.motion_hotspot.get(t)
                    sal = self.p.saliency_hotspot.get(t)
                    if sal and sal['intensity'] > 0.08:
                        subject_x = clamp_x(sal['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'brightness'
                    elif hs:
                        subject_x = clamp_x(hs['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'brightness'

                # 5. Hold — absolute last resort
                if subject_x is None:
                    subject_x = prev_x if prev_x is not None else last_face_x
                    subject_source = 'hold'

                # ═══════════════════════════════════════════════════════
                # FACE ALWAYS WINS: even when the strategy is non-face
                # (adaptive_saliency, adaptive_person, adaptive_motion),
                # if a face is clearly visible RIGHT NOW, center on it.
                # A camera operator ALWAYS frames the face — saliency,
                # person boxes, and motion are fallbacks for faceless frames.
                # ═══════════════════════════════════════════════════════
                all_faces_at_t = self.p.face_timeline.get(t, [])
                high_conf_faces = [f for f in all_faces_at_t
                                   if f.get('confidence', 0) >= 0.5
                                   and f.get('area', 0) > 400]
                # Filter non-human faces using YOLO person overlap
                if high_conf_faces and persons_at_t:
                    human_hc = [f for f in high_conf_faces
                                if _face_overlaps_person(f, persons_at_t)]
                    if human_hc:
                        high_conf_faces = human_hc
                if high_conf_faces:
                    # PICK ONE: largest face (most prominent in frame)
                    winner = max(high_conf_faces, key=lambda f: f.get('area', 0))
                    face_cx = winner['cx']
                    face_w = winner.get('w', 0)
                    # Center crop on this face with containment
                    override_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                    # Containment check
                    face_left = face_cx - face_w // 2
                    face_right = face_cx + face_w // 2
                    edge_m = max(15, int(face_w * 0.5))
                    if face_left < override_x + edge_m:
                        override_x = clamp_x(face_left - edge_m, self.max_x)
                    elif face_right > override_x + self.crop_w - edge_m:
                        override_x = clamp_x(face_right + edge_m - self.crop_w,
                                            self.max_x)
                    subject_x = override_x
                    subject_source = 'face_override'
                    last_face_x = override_x
                    last_face_seen_ms = t  # face override counts as face seen

                target_x = subject_x

            # ════════════════════════════════════════════════════════════════
            #  SNAP-OR-LOCK: the camera either moves decisively or holds
            #  perfectly still. No micro-adjustments, no gradual drift.
            #
            #  This is how professional editors work:
            #    - Small difference from current position → LOCK (hold still)
            #    - Large difference → SNAP (move decisively with eased transition)
            #    - Speaker switch → CUT (instant snap, intentional)
            #
            #  Thresholds are proportional to crop width:
            #    Lock zone:  < 8% of crop width → hold completely still
            #    Snap zone:  > 8% of crop width → move to target with ease
            #    Cut zone:   > 30% of crop width → hard cut (scene change)
            # ════════════════════════════════════════════════════════════════

            # ── Human-editor-style thresholds ──
            # Live-action: smaller lock zone so face corrections are applied.
            # Animated: wider lock zone for stability (less critical to center faces).
            if self.is_live_action:
                lock_threshold = max(12, int(self.crop_w * 0.15))   # 15% = hold unless face moves significantly
            else:
                lock_threshold = max(12, int(self.crop_w * 0.20))   # 20% = stable for non-face

            # ── Low-pass EMA on target position ──
            if not switching:
                if not hasattr(self, '_ema_target'):
                    self._ema_target = target_x
                else:
                    # Live-action: faster EMA to track face movement.
                    # Animated: slower EMA for smooth panning.
                    ema_alpha = 0.30 if self.is_live_action else 0.25
                    self._ema_target = clamp_x(
                        int(ema_alpha * target_x + (1 - ema_alpha) * self._ema_target),
                        self.max_x)
                target_x = self._ema_target
            else:
                # On speaker switch: reset EMA to snap immediately
                self._ema_target = target_x

            # ═══════════════════════════════════════════════════════
            # POST-EMA CENTERING CONSTRAINT
            # If the best face is outside the center 60% of the crop,
            # pull the crop toward the face. This prevents the EMA
            # from leaving faces at the edge of frame.
            # ═══════════════════════════════════════════════════════
            if real_faces:
                face_cx_now = best_face['cx']
                crop_center = target_x + self.crop_w // 2
                face_offset = abs(face_cx_now - crop_center)
                # Live-action: tighter centering (face must be within center 50%).
                # Animated: looser centering (face can be at edge 60%).
                max_offset_pct = 0.28 if self.is_live_action else 0.30
                max_offset = int(self.crop_w * max_offset_pct)

                if face_offset > max_offset:
                    centered_x = clamp_x(face_cx_now - self.crop_w // 2, self.max_x)
                    # Live-action: stronger pull toward face (80% vs 70%)
                    blend = 0.80 if self.is_live_action else 0.70
                    target_x = clamp_x(
                        int(blend * centered_x + (1 - blend) * target_x), self.max_x)
                    self._ema_target = target_x

            if prev_x is None:
                # First keyframe — just set it
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': 'cut', 'transition_ms': 0})
                prev_x = target_x
            elif switching:
                # Speaker switch — always a deliberate hard cut
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': 'cut', 'transition_ms': 0})
                prev_x = target_x
            else:
                delta = abs(target_x - prev_x)

                if delta <= lock_threshold:
                    # ── LOCK: hold completely still ──
                    # The target is close enough. Don't move at all.
                    pass  # prev_x stays exactly where it is

                else:
                    # ── PAN or CUT: distance-based transition ──
                    dist_ratio = delta / max(1, self.crop_w)

                    # Live-action: large movements should be CUTS, not eases.
                    # A human editor either holds still or cuts decisively.
                    # Slowly drifting across the frame looks indecisive.
                    if self.is_live_action and dist_ratio > 0.20:
                        kfs.append({'time_ms': t, 'x': target_x,
                                    'transition': 'cut', 'transition_ms': 0})
                        prev_x = target_x
                    else:
                        # Small/medium moves: smooth cubic bezier ease.
                        # Duration scales with distance.
                        if dist_ratio < 0.15:
                            trans_ms = 300
                        elif dist_ratio < 0.30:
                            trans_ms = 500
                        elif dist_ratio < 0.50:
                            trans_ms = 700
                        else:
                            trans_ms = 800

                        kfs.append({'time_ms': t, 'x': target_x,
                                    'transition': 'ease_in_out',
                                    'transition_ms': trans_ms})
                        prev_x = target_x

        if not kfs:
            if track_homes:
                best_tid = max(track_cxs.keys(), key=lambda t: len(track_cxs[t]))
                x = track_homes[best_tid]
            else:
                x = clamp_x(self.max_x // 2, self.max_x)
            kfs.append({'time_ms': start, 'x': x,
                        'transition': 'cut', 'transition_ms': 0})

        kfs = self._validate_face_in_crop(kfs, start, end)
        return kfs


    def _validate_face_in_crop(self, kfs: List[dict], start: int, end: int) -> List[dict]:
        """Safety net: ensure faces are FULLY inside the crop, not clipped.

        Two-level check:
          Level 1: If a face CENTER is completely outside the crop → snap to it
          Level 2: If a face is IN the crop but its edges are CLIPPED by the
                   crop boundary → shift the crop to contain the full face

        This catches:
          - Faces that drifted outside due to EMA smoothing or anchor blending
          - Faces partially clipped at the crop edge (forehead or chin cut off)
          - New faces that appeared after the keyframe was generated
        """
        if not kfs:
            return kfs

        for kf in kfs:
            t = kf['time_ms']
            x = kf['x']

            # Find faces near this keyframe time
            nearby_faces = []
            for sample_t in self.sample_times:
                if abs(sample_t - t) <= 400:
                    faces = self.p.face_timeline.get(sample_t, [])
                    nearby_faces.extend(faces)

            if not nearby_faces:
                continue

            crop_left = x
            crop_right = x + self.crop_w

            # Level 1: Check if ANY face center is inside the crop
            faces_in_crop = [f for f in nearby_faces
                            if crop_left <= f['cx'] <= crop_right]

            if not faces_in_crop:
                # No face in crop at all — snap to the best face
                best_face = max(nearby_faces,
                                key=lambda f: (f.get('mouth_motion', 0) * 10.0 +
                                               f.get('area', 0) * 0.0001
                                              ) * max(0.15, f.get('confidence', 0.5)))
                face_w = best_face.get('w', 0)
                margin = max(20, int(face_w * 0.65))
                new_x = clamp_x(best_face['cx'] - self.crop_w // 2, self.max_x)
                # Containment check
                face_left = best_face['cx'] - face_w // 2
                face_right = best_face['cx'] + face_w // 2
                if face_left < new_x + margin:
                    new_x = clamp_x(face_left - margin, self.max_x)
                elif face_right > new_x + self.crop_w - margin:
                    new_x = clamp_x(face_right + margin - self.crop_w, self.max_x)
                kf['x'] = new_x
                continue

            # Level 2: Check if any face in the crop is partially clipped
            # Find the most important face in the crop (highest score)
            best_in_crop = max(faces_in_crop,
                              key=lambda f: (f.get('mouth_motion', 0) * 10.0 +
                                             f.get('area', 0) * 0.0001))
            face_w = best_in_crop.get('w', 0)
            if face_w < 10:
                continue  # Too small to worry about clipping

            margin = max(20, int(face_w * 0.5))
            face_left = best_in_crop['cx'] - face_w // 2
            face_right = best_in_crop['cx'] + face_w // 2

            # Is the face clipped on either side?
            needs_shift = False
            new_x = x

            if face_left < crop_left + margin:
                # Face clipped on the left — shift crop left
                new_x = clamp_x(face_left - margin, self.max_x)
                needs_shift = True
            elif face_right > crop_right - margin:
                # Face clipped on the right — shift crop right
                new_x = clamp_x(face_right + margin - self.crop_w, self.max_x)
                needs_shift = True

            if needs_shift:
                # Only shift if the correction is small (< 15% of crop width)
                # Large corrections likely mean a different scene — don't fight
                if abs(new_x - x) < self.crop_w * 0.15:
                    kf['x'] = new_x

        return kfs



# ── Orchestration: ReframeEngine + Evaluator (extracted from clipai_reframer.py) ──
from backend.services.reframer_perceiver import Perceiver
from backend.services.reframer_smoother import Smoother


class Exporter:  # stub — export handled by Fez clip_exporter.py
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('Export handled by Fez clip_exporter')


class ReframeEngine:
    """
    Single entry point for the full pipeline.
    Use this in ClipAI container code.

    Example:
        engine = ReframeEngine("input.mp4")
        engine.analyze(on_progress=print)
        engine.plan.save("renderplan.json")
        engine.export("output_9x16.mp4", on_progress=print)

    Supported aspect ratios: '9:16', '1:1', '4:5', '4:3', '3:4', '16:9'
    """

    ASPECT_RATIOS = {
        '9:16': (9, 16),
        '1:1': (1, 1),
        '4:5': (4, 5),
        '4:3': (4, 3),
        '3:4': (3, 4),
        '16:9': (16, 9),
    }

    def __init__(self, video_path: str, sample_fps: float = 5.0,
                 log_dir: str = None, aspect_ratio: str = '9:16',
                 source_language: str = 'auto'):
        self.video_path = video_path
        self.sample_fps = sample_fps
        self.aspect_ratio = aspect_ratio
        self.source_language = source_language
        self.perception: Optional[PerceptionResult] = None
        self.plan: Optional[RenderPlan] = None
        self.log = reset_logger(log_dir)

        # Parse aspect ratio
        if aspect_ratio in self.ASPECT_RATIOS:
            self.ar_w, self.ar_h = self.ASPECT_RATIOS[aspect_ratio]
        else:
            # Try parsing "W:H" format
            try:
                parts = aspect_ratio.split(':')
                self.ar_w, self.ar_h = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                self.ar_w, self.ar_h = 9, 16

    def analyze(self, on_progress: Callable = None) -> RenderPlan:
        """Run stages 1-4: perceive → classify → decide → smooth."""
        self.log.log_stage('ENGINE', f'Pipeline start: {os.path.basename(self.video_path)}',
                           aspect_ratio=f'{self.ar_w}:{self.ar_h}',
                           sample_fps=self.sample_fps,
                           source_language=self.source_language)
        self.log.start_timer('total_pipeline')

        # Stage 1: Perception (faces + audio + motion)
        self.log.log_stage('ENGINE', '═══ STAGE 1: PERCEIVE (faces, audio, motion) ═══')
        perceiver = Perceiver(self.video_path, self.sample_fps,
                              source_language=self.source_language)
        self.perception = perceiver.run(on_progress=on_progress)

        # Store audio device info for GUI display
        if hasattr(perceiver, 'audio_intel') and perceiver.audio_intel.available:
            self._perceiver_audio_device = getattr(
                perceiver.audio_intel, 'device_used', 'unknown')

        # Stage 2+3: Classify + Decide
        self.log.log_stage('ENGINE', '═══ STAGE 2+3: CLASSIFY + DECIDE ═══')
        planner = Planner(self.perception, self.ar_w, self.ar_h)
        self.plan = planner.generate()

        # Stage 3.5: Gradient centering for stuck title-card scenes
        self._fix_gradient_centering()

        # Stage 3.6: Predictive anchoring — collapse jittery keyframes
        self._stabilize_keyframes()

        # Stage 4: Smooth
        self.log.log_stage('ENGINE', '═══ STAGE 4: SMOOTH ═══')
        self.log.start_timer('smooth')
        smoother = Smoother()
        self.plan = smoother.smooth(self.plan)
        self.log.stop_timer('smooth')

        # Stage 4.5: Live-action face enforcement
        # In live-action content, EVERY keyframe must have a face in crop.
        # This is the hard constraint that distinguishes live-action behavior.
        if self.perception.is_live_action:
            self._enforce_live_action_faces()

        total_elapsed = self.log.stop_timer('total_pipeline')

        # Final summary
        perc = self.perception
        n_faces = sum(1 for v in perc.face_timeline.values() if v) if perc else 0
        n_segs = len(perc.transcript_segments) if perc else 0
        lang = perc.detected_language if perc else ''
        self.log.log_stage('ENGINE',
            f'═══ PIPELINE COMPLETE ({total_elapsed:.1f}s) ═══\n'
            f'  Face samples with detections: {n_faces}\n'
            f'  Transcript segments: {n_segs} (lang={lang})\n'
            f'  Scenes: {len(self.plan.scenes)}\n'
            f'  Keyframes: {len(self.plan.keyframes)}\n'
            f'  Strategies: {[s["strategy"] for s in self.plan.strategy_log]}')

        return self.plan

    def _final_face_centering(self):
        """Final pass: correct keyframes where the best face is not in crop or off-center.

        This runs AFTER the post-pass and smoother, on the FINAL keyframes.
        It only adjusts x positions — no new keyframes are added, so stability
        is preserved. This catches issues where the predictive anchoring or
        smoother removed safety corrections that were keeping faces in frame.
        """
        if not self.perception or not self.plan:
            return

        log = self.log
        crop_w = self.plan.crop_w
        max_x = self.plan.max_x

        # Build real-track set (tracks with ≥25 samples = ≥5s screen time)
        track_counts = {}
        for faces in self.perception.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, cnt in track_counts.items() if cnt >= 25}

        corrected = 0
        for kf in self.plan.keyframes:
            t = kf['time_ms']
            x = kf['x']

            # Find best face at this time (±200ms window)
            best_face = None
            best_score = 0
            for dt in [0, -200, 200, -400, 400]:
                faces = self.perception.face_timeline.get(t + dt, [])
                for f in faces:
                    if f.get('track_id', -1) not in real_tracks:
                        continue
                    # Match evaluator: saliency + mouth_motion, weighted by confidence
                    score = (f.get('saliency', 0) + f.get('mouth_motion', 0)
                            ) * max(0.15, f.get('confidence', 0.5))
                    if score > best_score:
                        best_score = score
                        best_face = f

            if best_face is None:
                continue

            face_cx = best_face['cx']

            # Check 1: face completely outside crop → hard correction
            if face_cx < x or face_cx > x + crop_w:
                kf['x'] = max(0, min(max_x, face_cx - crop_w // 2))
                corrected += 1
                continue

            # Check 2: face in crop but off-center (outside center 50%)
            crop_center = x + crop_w // 2
            offset = abs(face_cx - crop_center)
            if offset > crop_w * 0.25:
                # Blend 75% toward centered — aggressive correction
                centered_x = max(0, min(max_x, face_cx - crop_w // 2))
                kf['x'] = max(0, min(max_x, int(0.75 * centered_x + 0.25 * x)))
                corrected += 1

        if corrected > 0:
            log.log_stage('SMOOTH',
                f'Final face-centering: corrected {corrected} keyframes')

    def _enforce_live_action_faces(self):
        """Hard constraint: in live-action content, ensure every keyframe
        interval has a face in the crop.

        Unlike the predictive anchoring's face inclusion check (which runs
        before smoothing and gets its corrections smoothed away), this runs
        AFTER smoothing as a final guarantee. It checks every 500ms of the
        video, and if the interpolated crop position has no face, it inserts
        a correction keyframe.

        This is what makes live-action reframing behave like a human camera
        operator who ALWAYS keeps a face in frame."""
        if not self.perception or not self.plan:
            return

        log = self.log
        crop_w = self.plan.crop_w
        max_x = self.plan.max_x
        kfs = self.plan.keyframes

        if len(kfs) < 2:
            return

        # Build real-track set
        track_counts = {}
        for faces in self.perception.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, cnt in track_counts.items() if cnt >= 25}

        # Sample times from face_timeline
        sample_times = sorted(self.perception.face_timeline.keys())

        def interpolate_x(t_ms):
            """Interpolate crop x at time t_ms from keyframes."""
            if t_ms <= kfs[0]['time_ms']:
                return kfs[0]['x']
            if t_ms >= kfs[-1]['time_ms']:
                return kfs[-1]['x']
            for i in range(len(kfs) - 1):
                if kfs[i]['time_ms'] <= t_ms <= kfs[i + 1]['time_ms']:
                    t0, t1 = kfs[i]['time_ms'], kfs[i + 1]['time_ms']
                    if t1 == t0:
                        return kfs[i]['x']
                    frac = (t_ms - t0) / (t1 - t0)
                    return int(kfs[i]['x'] + frac * (kfs[i + 1]['x'] - kfs[i]['x']))
            return kfs[-1]['x']

        corrections = []
        last_correction_t = -2000  # prevent corrections too close together

        for st in sample_times:
            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            crop_x = interpolate_x(st)
            crop_left = crop_x
            crop_right = crop_x + crop_w

            # Check if ANY face center is in crop
            any_in_crop = any(crop_left <= f['cx'] <= crop_right for f in real_faces)

            if not any_in_crop and (st - last_correction_t) >= 800:
                # No face in crop — snap to the best face
                best = max(real_faces, key=lambda f: (
                    f.get('mouth_motion', 0) * 10.0 + f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
                new_x = clamp_x(best['cx'] - crop_w // 2, max_x)

                # Use cut for large corrections (>20% crop_w) — decisive, not drifty
                dx = abs(new_x - crop_x)
                if dx > crop_w * 0.20:
                    trans_type = 'cut'
                    trans_ms = 0
                else:
                    trans_type = 'ease_in_out'
                    trans_ms = 350

                corrections.append({
                    'time_ms': st,
                    'x': new_x,
                    'transition': trans_type,
                    'transition_ms': trans_ms,
                })
                last_correction_t = st

        if corrections:
            self.plan.keyframes.extend(corrections)
            self.plan.keyframes.sort(key=lambda k: k['time_ms'])
            log.log_stage('SMOOTH',
                f'Live-action face enforcement: inserted {len(corrections)} corrections')

    def _fix_gradient_centering(self):
        """Post-pass: fix stuck-at-left scenes using Sobel gradient centering.

        Title cards, logos, and text overlays often have no face/person detections,
        so the planner's EMA tracker starts near x=0 and never finds the content.
        This pass detects scenes where all keyframes are stuck at the far left
        and uses pixel-level gradient analysis to find where the visual content
        actually is, then recenters the keyframes.

        Conditions (ALL must be true for a scene to be fixed):
          1. Strategy is adaptive_saliency or adaptive_motion (non-face scenes)
          2. Scene has zero face detections from real tracks
          3. Scene has zero YOLO person detections
          4. Maximum keyframe x in the scene is < max_x * 0.30 (stuck at left)
        """
        if not self.plan or not self.perception or not self.video_path:
            return

        log = get_logger()
        max_x = self.plan.max_x
        if max_x <= 0:
            return

        # Threshold: if all keyframes are below this x, the scene is "stuck"
        stuck_threshold = int(max_x * 0.30)
        crop_w = self.plan.crop_w

        # Build real-track set (same logic as Planner)
        global_track_counts = {}
        for faces in self.perception.face_timeline.values():
            seen = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen.add(tid)
            for tid in seen:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}

        fixed_scenes = []
        cap = None

        try:
            for scene in self.plan.scenes:
                strategy = scene.get('strategy', '')
                if strategy not in ('adaptive_saliency', 'adaptive_motion'):
                    continue

                s_start = scene['start_ms']
                s_end = scene['end_ms']

                # Check: does this scene have any real face detections?
                scene_has_faces = False
                for t_ms, faces in self.perception.face_timeline.items():
                    if s_start <= t_ms < s_end:
                        for f in faces:
                            tid = f.get('track_id', -1)
                            if tid >= 0 and (not real_tracks or tid in real_tracks):
                                scene_has_faces = True
                                break
                    if scene_has_faces:
                        break

                if scene_has_faces:
                    continue

                # Check: does this scene have YOLO person detections?
                scene_has_persons = False
                for t_ms, persons in self.perception.person_timeline.items():
                    if s_start <= t_ms < s_end and persons:
                        scene_has_persons = True
                        break

                if scene_has_persons:
                    continue

                # Find keyframes in this scene
                scene_kf_indices = []
                for idx, kf in enumerate(self.plan.keyframes):
                    if s_start <= kf['time_ms'] < s_end:
                        scene_kf_indices.append(idx)

                if not scene_kf_indices:
                    continue

                # Check if keyframes are stuck at far left
                kf_max_x = max(self.plan.keyframes[i]['x'] for i in scene_kf_indices)
                if kf_max_x > stuck_threshold:
                    continue

                # ── This scene qualifies for gradient centering ──
                # Read a frame from the middle of the scene
                mid_ms = (s_start + s_end) / 2
                mid_frame_num = int(mid_ms / 1000.0 * self.perception.fps)

                if cap is None:
                    cap = cv2.VideoCapture(self.video_path)
                    if not cap.isOpened():
                        log.log_stage('SMOOTH',
                            '[GRADIENT] Cannot open video for gradient centering')
                        return

                cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_num)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                # Compute Sobel gradient magnitude per column
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape

                # ── Corner exclusion: mask out edges where watermarks/ads live ──
                # Typical watermark locations: corners, top/bottom strips.
                # Zero out a margin around the frame edges so gradient energy
                # from TV station logos, social handles, and ad text doesn't
                # pull the centroid to the wrong position.
                edge_margin_x = max(30, int(w * 0.12))   # ~12% horizontal edges
                edge_margin_y = max(20, int(h * 0.15))   # ~15% vertical edges
                mask = np.ones_like(gray, dtype=np.float64)
                # Top-left, top-right corners
                mask[:edge_margin_y, :edge_margin_x] = 0
                mask[:edge_margin_y, w - edge_margin_x:] = 0
                # Bottom-left, bottom-right corners
                mask[h - edge_margin_y:, :edge_margin_x] = 0
                mask[h - edge_margin_y:, w - edge_margin_x:] = 0

                # Horizontal and vertical Sobel
                sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                magnitude = np.sqrt(sobel_x**2 + sobel_y**2) * mask

                # Sum gradient magnitude per column → 1D energy profile
                col_energy = magnitude.sum(axis=0)  # shape: (width,)

                # Find energy-weighted centroid (center of visual content)
                total_energy = col_energy.sum()
                if total_energy < 1.0:
                    continue  # blank or uniform frame

                cols = np.arange(len(col_energy))
                centroid_x = int(np.sum(cols * col_energy) / total_energy)

                # Convert centroid to crop position (center crop on centroid)
                gradient_crop_x = clamp_x(centroid_x - crop_w // 2, max_x)

                # Override all keyframes in this scene
                for idx in scene_kf_indices:
                    old_x = self.plan.keyframes[idx]['x']
                    self.plan.keyframes[idx]['x'] = gradient_crop_x

                fixed_scenes.append({
                    'scene_range': f'{s_start/1000:.1f}-{s_end/1000:.1f}s',
                    'strategy': strategy,
                    'old_x': kf_max_x,
                    'gradient_centroid': centroid_x,
                    'new_crop_x': gradient_crop_x,
                })

        finally:
            if cap is not None:
                cap.release()

        if fixed_scenes:
            for fs in fixed_scenes:
                log.log_stage('SMOOTH',
                    f'[GRADIENT] Recentered {fs["scene_range"]} ({fs["strategy"]}): '
                    f'x={fs["old_x"]}→{fs["new_crop_x"]} '
                    f'(gradient centroid={fs["gradient_centroid"]})')
            log.log_stage('SMOOTH',
                f'[GRADIENT] Fixed {len(fixed_scenes)} stuck scene(s) via '
                f'Sobel gradient centering')

    def _stabilize_keyframes(self):
        """Predictive anchoring via per-scene saliency-weighted clustering.

        The planner emits a keyframe every ~200ms, producing noisy positions
        that jitter frame-to-frame. This pass replaces that noise with stable
        per-scene anchor positions by:

          1. Per-scene median clustering — find ONE stable x per scene
          2. Bimodal sub-scene splitting — if keyframes cluster into two
             groups (two speakers), split into two anchors with a clean
             transition at the temporal boundary
          3. Blip removal — positions that snap somewhere and back within
             2 seconds are removed (they're detection noise, not real moves)
          4. Face inclusion check — once per second, if the best face CENTER
             is fully outside the crop, insert a gentle correction
          5. Centering nudge — ONLY non-cut keyframes, ≤20px toward the
             nearest face. NEVER nudge cuts (proven to regress centering).
        """
        if not self.plan or not self.perception:
            return

        log = get_logger()
        kfs = self.plan.keyframes
        if len(kfs) < 2:
            return

        crop_w = self.plan.crop_w
        max_x = self.plan.max_x
        # Cluster separation threshold: positions must differ by this much
        # to be considered two separate clusters (bimodal)
        cluster_gap = max(40, int(crop_w * 0.30))  # 30% of crop width

        # Build real-track set
        global_track_counts = {}
        for faces in self.perception.face_timeline.values():
            seen = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen.add(tid)
            for tid in seen:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}

        # Build sorted sample times for fast nearest-neighbor lookup
        sorted_sample_times = sorted(self.perception.face_timeline.keys())

        def nearest_sample(t_ms):
            """Find the nearest perception sample time."""
            if not sorted_sample_times:
                return None
            # Binary search
            import bisect
            idx = bisect.bisect_left(sorted_sample_times, t_ms)
            candidates = []
            if idx > 0:
                candidates.append(sorted_sample_times[idx - 1])
            if idx < len(sorted_sample_times):
                candidates.append(sorted_sample_times[idx])
            best = min(candidates, key=lambda s: abs(s - t_ms))
            return best if abs(best - t_ms) <= 500 else None

        # ══════════════════════════════════════════════════════════════
        # Pass 1: Per-scene clustering — collapse noisy keyframes into
        # 1-2 stable anchor positions per scene
        # ══════════════════════════════════════════════════════════════
        anchored = []
        anchor_count = 0

        for scene in self.plan.scenes:
            s_start = scene['start_ms']
            s_end = scene['end_ms']
            strategy = scene.get('strategy', '')

            # Collect keyframes in this scene
            scene_kfs = [dict(kf) for kf in kfs
                         if s_start <= kf['time_ms'] < s_end]
            if not scene_kfs:
                continue

            # ══════════════════════════════════════════════════════════
            # FACE IS KING: If faces are visible, track them directly.
            # A camera operator ALWAYS centers on the face — saliency,
            # motion, and person boxes are fallbacks for faceless frames.
            # ══════════════════════════════════════════════════════════

            # Collect face positions WITH timestamps (time-ordered)
            face_positions = []  # list of (time_ms, crop_x)
            for t_ms in sorted(self.perception.face_timeline.keys()):
                if s_start <= t_ms < s_end:
                    faces = self.perception.face_timeline[t_ms]
                    real_faces = [f for f in faces
                                  if f.get('track_id', -1) >= 0
                                  and (not real_tracks
                                       or f.get('track_id', -1) in real_tracks)]
                    # Filter non-human faces using person overlap
                    persons_here = self.perception.person_timeline.get(t_ms, [])
                    if persons_here and real_faces:
                        human_f = [f for f in real_faces
                                   if _face_overlaps_person(f, persons_here)]
                        if human_f:
                            real_faces = human_f
                    if real_faces:
                        # PICK ONE: largest face weighted by confidence, never average
                        best = max(real_faces, key=lambda f: f.get('area', 0) *
                                   max(0.15, f.get('confidence', 0.5)))
                        cx = clamp_x(best['cx'] - crop_w // 2, max_x)
                        face_positions.append((t_ms, cx))

            if len(face_positions) >= 3:
                # ── FACE-BEARING SCENE: deadband face tracking ──
                # Follow the face as it moves, but use a deadband to
                # prevent jitter from noisy detections. This creates
                # 1-5 anchors per scene that track face movement while
                # holding still during minor detection noise.
                # Live-action: tighter deadband for responsive face tracking.
                # Animated: wider deadband for stability.
                if self.perception.is_live_action:
                    face_deadband = max(30, int(crop_w * 0.25))  # 25% crop_w
                else:
                    face_deadband = max(30, int(crop_w * 0.30))  # 30% crop_w

                # ── Bimodal detection: two faces on opposite sides ──
                # When two faces are far apart (e.g. Verzuz battle), the
                # "best face" alternates between them frame-by-frame,
                # creating a bounce pattern.  Detect this and commit to
                # one face per time segment instead of oscillating.
                #
                # STRICT conditions to avoid false triggers:
                # 1. Gap between clusters must be > 80% of crop_w
                # 2. Both clusters need substantial representation (≥25% each)
                # 3. Must confirm simultaneous two-face presence at ≥20% of timestamps
                fp_xs = [fp[1] for fp in face_positions]
                sorted_fp = sorted(fp_xs)
                max_gap = 0
                split_val = 0
                for gi in range(1, len(sorted_fp)):
                    gap = sorted_fp[gi] - sorted_fp[gi - 1]
                    if gap > max_gap:
                        max_gap = gap
                        split_val = (sorted_fp[gi - 1] + sorted_fp[gi]) // 2

                left_count = sum(1 for x in fp_xs if x < split_val)
                right_count = sum(1 for x in fp_xs if x >= split_val)
                total_fp = len(fp_xs)
                min_cluster_pct = 0.25

                # Verify simultaneous two-face presence
                simultaneous_count = 0
                if max_gap > crop_w * 0.80:
                    for fp_t, _ in face_positions:
                        faces_here = self.perception.face_timeline.get(fp_t, [])
                        real_here = [f for f in faces_here
                                     if f.get('track_id', -1) >= 0
                                     and (not real_tracks
                                          or f.get('track_id', -1) in real_tracks)]
                        if len(real_here) >= 2:
                            xs_here = [clamp_x(f['cx'] - crop_w // 2, max_x) for f in real_here]
                            has_left = any(x < split_val for x in xs_here)
                            has_right = any(x >= split_val for x in xs_here)
                            if has_left and has_right:
                                simultaneous_count += 1

                is_bimodal = (max_gap > crop_w * 0.80 and
                              left_count >= total_fp * min_cluster_pct and
                              right_count >= total_fp * min_cluster_pct and
                              simultaneous_count >= total_fp * 0.20)

                if is_bimodal:
                    # Two-face commitment strategy: instead of bouncing between
                    # left and right faces, commit to one side for extended
                    # periods.  Use mouth_motion and area to decide which face
                    # to show.  Switch only when the other side shows strong
                    # sustained activity (speaker change).

                    # Classify each timestamp into left/right cluster
                    # and compute activity score per cluster per window
                    left_cluster = int(np.median([x for x in fp_xs if x < split_val]))
                    right_cluster = int(np.median([x for x in fp_xs if x >= split_val]))

                    # For each face_position timestamp, check which faces are
                    # available and their mouth_motion scores
                    committed_positions = []
                    current_side = None  # 'left' or 'right'
                    side_hold_start = 0
                    min_commit_ms = 2000  # hold each side for at least 2 seconds

                    for fp_t, fp_x in face_positions:
                        side = 'left' if fp_x < split_val else 'right'

                        # Get mouth motion for faces at this timestamp
                        faces_here = self.perception.face_timeline.get(fp_t, [])
                        left_activity = 0.0
                        right_activity = 0.0
                        for f in faces_here:
                            f_crop_x = clamp_x(f['cx'] - crop_w // 2, max_x)
                            mouth = f.get('mouth_motion', 0)
                            area_s = f.get('area', 0) * 0.00001
                            activity = mouth * 10.0 + area_s
                            if f_crop_x < split_val:
                                left_activity = max(left_activity, activity)
                            else:
                                right_activity = max(right_activity, activity)

                        if current_side is None:
                            # First position — commit to the more active side
                            current_side = 'left' if left_activity >= right_activity else 'right'
                            side_hold_start = fp_t
                            committed_positions.append(
                                (fp_t, left_cluster if current_side == 'left' else right_cluster))
                        else:
                            time_on_side = fp_t - side_hold_start

                            # Should we switch sides?
                            other_side = 'right' if current_side == 'left' else 'left'
                            other_activity = right_activity if current_side == 'left' else left_activity
                            my_activity = left_activity if current_side == 'left' else right_activity

                            # Switch only after minimum hold AND other side is clearly more active
                            should_switch = (time_on_side >= min_commit_ms and
                                             other_activity > my_activity * 1.5 + 0.1)

                            if should_switch:
                                current_side = other_side
                                side_hold_start = fp_t

                            committed_positions.append(
                                (fp_t, left_cluster if current_side == 'left' else right_cluster))

                    face_positions = committed_positions

                # Start with first face position
                face_anchors = [{
                    'time_ms': face_positions[0][0],
                    'x': face_positions[0][1],
                    'transition': scene_kfs[0].get('transition', 'cut'),
                    'transition_ms': scene_kfs[0].get('transition_ms', 0),
                    'source': 'face_track',
                }]
                current_x = face_positions[0][1]

                for t_ms, fx in face_positions[1:]:
                    if abs(fx - current_x) > face_deadband:
                        # Face moved significantly — create new anchor
                        face_anchors.append({
                            'time_ms': t_ms,
                            'x': fx,
                            'transition': 'ease_in_out',
                            'transition_ms': 400,
                            'source': 'face_track',
                        })
                        current_x = fx

                anchored.extend(face_anchors)
                anchor_count += len(face_anchors)

            else:
                # ── NON-FACE SCENE: scene-level median (proven stable) ──
                xs = [kf['x'] for kf in scene_kfs]

                if len(xs) < 3:
                    anchored.extend(scene_kfs)
                    anchor_count += len(scene_kfs)
                    continue

                # Bimodal detection for two-cluster scenes
                sorted_xs = sorted(xs)
                max_gap = 0
                split_idx = 0
                for i in range(1, len(sorted_xs)):
                    gap = sorted_xs[i] - sorted_xs[i - 1]
                    if gap > max_gap:
                        max_gap = gap
                        split_idx = i

                min_cluster = max(2, len(xs) // 6)

                if (max_gap > cluster_gap
                        and split_idx >= min_cluster
                        and len(sorted_xs) - split_idx >= min_cluster):
                    # BIMODAL: two clusters
                    left_xs = sorted_xs[:split_idx]
                    right_xs = sorted_xs[split_idx:]
                    left_anchor = int(np.median(left_xs))
                    right_anchor = int(np.median(right_xs))
                    split_value = (left_xs[-1] + right_xs[0]) / 2

                    for kf in scene_kfs:
                        kf['x'] = left_anchor if kf['x'] < split_value else right_anchor

                    deduped = [scene_kfs[0]]
                    for kf in scene_kfs[1:]:
                        if kf['x'] != deduped[-1]['x']:
                            if kf.get('transition') != 'cut':
                                kf['transition'] = 'ease_in_out'
                                kf['transition_ms'] = 500
                            deduped.append(kf)
                    anchored.extend(deduped)
                    anchor_count += 2
                else:
                    # UNIMODAL: single anchor
                    anchor_x = int(np.median(xs))
                    first_kf = scene_kfs[0]
                    first_kf['x'] = anchor_x
                    anchored.append(first_kf)
                    anchor_count += 1

        # ══════════════════════════════════════════════════════════════
        # Pass 2: Blip removal — A→B→A patterns within 2 seconds are noise
        # ══════════════════════════════════════════════════════════════
        blip_count = 0
        if len(anchored) >= 3:
            i = 1
            while i < len(anchored) - 1:
                prev = anchored[i - 1]
                curr = anchored[i]
                nxt = anchored[i + 1]

                hold_dur = (nxt['time_ms'] - curr['time_ms']) / 1000.0
                returns_close = abs(nxt['x'] - prev['x']) < crop_w * 0.10

                # Never remove face-tracking keyframes — they follow
                # real face movement, not detection noise
                if curr.get('source') == 'face_track':
                    i += 1
                    continue

                if hold_dur < 2.5 and returns_close:
                    # This is a blip — remove it
                    anchored.pop(i)
                    blip_count += 1
                else:
                    i += 1

        # ══════════════════════════════════════════════════════════════
        # Pass 3: Face inclusion check (1×/sec) — conservative
        # Only correct when face CENTER is fully outside the crop.
        # ══════════════════════════════════════════════════════════════
        inclusion_fixes = 0
        correction_kfs = []

        for check_ms in range(0, self.plan.duration_ms, 200):
            st = nearest_sample(check_ms)
            if st is None:
                continue

            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            best_face = max(real_faces, key=lambda f: (
                f.get('saliency', 0) + f.get('mouth_motion', 0)
            ) * max(0.15, f.get('confidence', 0.5)))
            face_cx = best_face['cx']

            crop_x = interpolate_x(anchored, check_ms)
            crop_left = crop_x
            crop_right = crop_x + crop_w

            # Only fix if face center is FULLY outside crop (not just at edge)
            if face_cx < crop_left or face_cx > crop_right:
                corrected_x = clamp_x(face_cx - crop_w // 2, max_x)

                # Don't insert too close to existing keyframes
                too_close = any(abs(kf['time_ms'] - check_ms) < 500
                                for kf in anchored)
                if not too_close:
                    correction_kfs.append({
                        'time_ms': check_ms,
                        'x': corrected_x,
                        'transition': 'ease_in_out',
                        'transition_ms': 400,
                    })
                    inclusion_fixes += 1

        if correction_kfs:
            anchored.extend(correction_kfs)
            anchored.sort(key=lambda k: k['time_ms'])

        # ══════════════════════════════════════════════════════════════
        # Pass 4: Centering nudge — NON-CUT keyframes ONLY
        # PROVEN: nudging cuts always regresses centering.
        #   v22: per-frame face → 78→61%
        #   v28: forward-looking → 69→64%
        #   v30: scene-level median → 68→56%
        # ══════════════════════════════════════════════════════════════
        centered_count = 0
        for kf in anchored:
            if kf.get('transition') == 'cut':
                continue  # NEVER nudge cuts

            st = nearest_sample(kf['time_ms'])
            if st is None:
                continue

            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            crop_center = kf['x'] + crop_w // 2
            # Pick the most salient face (matches evaluator logic), not nearest
            best_face = max(real_faces, key=lambda f: (
                f.get('saliency', 0) + f.get('mouth_motion', 0)
            ) * max(0.2, f.get('confidence', 0.5)))
            ideal_x = clamp_x(best_face['cx'] - crop_w // 2, max_x)
            delta = ideal_x - kf['x']
            if 5 < abs(delta) <= 150:
                nudge = min(60, abs(delta)) * (1 if delta > 0 else -1)
                kf['x'] = clamp_x(kf['x'] + nudge, max_x)
                centered_count += 1

        log.log_stage('SMOOTH',
            f'Predictive anchoring: {len(kfs)} → {len(anchored)} keyframes '
            f'({anchor_count} anchors, {inclusion_fixes} inclusion fixes, '
            f'{blip_count} blips removed, {centered_count} centered)')

        self.plan.keyframes = anchored

    def load_plan(self, path: str):
        """Load a previously generated RenderPlan."""
        self.plan = RenderPlan.load(path)

    def export(self, output_path: str, on_progress: Callable = None) -> bool:
        """Stage 5: render to file."""
        if not self.plan:
            raise RuntimeError("No RenderPlan — call analyze() or load_plan() first")
        exporter = Exporter(self.video_path, self.plan, output_path)
        return exporter.export(on_progress=on_progress)

    def get_crop_at(self, time_ms: float) -> int:
        """Get crop x position at a given time. Used by preview player."""
        if not self.plan or not self.plan.keyframes:
            return 0
        return clamp_x(
            interpolate_x(self.plan.keyframes, time_ms),
            self.plan.max_x
        )

    def evaluate(self, on_progress: Callable = None) -> 'ReframeReport':
        """
        Stage 6: EVALUATE — Automated quality assessment of the reframe.

        Scores every second of the reframed output on five criteria:
          1. Face coverage   — Is a face in the crop when faces exist in source?
          2. Saliency focus  — Is the MOST salient face in the crop?
          3. Stability       — How much does the crop jitter? (lower = better)
          4. Cut coherence   — Do cuts happen at reasonable intervals?
          5. Edge violations  — Are faces cut off at crop edges?

        Returns a ReframeReport with per-second scores, flagged problem
        moments, and an overall grade.
        """
        if not self.plan or not self.perception:
            raise RuntimeError("Run analyze() first")

        log = self.log
        log.start_timer('evaluate')
        log.log_stage('EVALUATE', 'Starting reframe quality assessment')

        evaluator = ReframeEvaluator(self.plan, self.perception)
        report = evaluator.run(on_progress)

        log.stop_timer('evaluate')
        log.log_stage('EVALUATE', 'Assessment complete',
                       overall_grade=report.grade,
                       overall_score=report.overall_score,
                       face_coverage_pct=report.face_coverage_pct,
                       saliency_accuracy_pct=report.saliency_accuracy_pct,
                       problem_count=len(report.problems))

        return report


@dataclass
class ReframeReport:
    """Structured quality report from the evaluator."""
    overall_score: float = 0.0          # 0-100
    grade: str = 'F'                     # A/B/C/D/F
    face_coverage_pct: float = 0.0       # % of face-present seconds with face in crop
    saliency_accuracy_pct: float = 0.0   # % of seconds with BEST face in crop
    centering_pct: float = 0.0           # % of seconds with best face in center third
    stability_score: float = 0.0         # 0-100 (100 = no jitter)
    cut_coherence_score: float = 0.0     # 0-100
    edge_violation_pct: float = 0.0      # % of seconds with face cut at edge

    # Watchability — measures how "human-editor-like" the reframe feels
    watchability_score: float = 0.0      # 0-100 composite
    hold_quality: float = 0.0            # 0-100 (do targets hold long enough?)
    transition_decisiveness: float = 0.0 # 0-100 (are moves committed, not drifty?)
    motion_budget: float = 0.0           # 0-100 (total movement reasonable?)

    # Per-second detail
    second_scores: List[dict] = field(default_factory=list)

    # Flagged problems (timestamps + descriptions)
    problems: List[dict] = field(default_factory=list)

    # Summary stats
    total_seconds: int = 0
    seconds_with_faces: int = 0
    seconds_face_in_crop: int = 0
    seconds_best_face_in_crop: int = 0
    seconds_face_centered: int = 0

    def to_json(self, path: str = None) -> str:
        d = asdict(self)
        s = json.dumps(d, indent=2)
        if path:
            with open(path, 'w') as f:
                f.write(s)
        return s

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"═══ Reframe Quality Report ═══",
            f"Overall: {self.grade} ({self.overall_score:.0f}/100)",
            f"",
            f"Face coverage:    {self.face_coverage_pct:.0f}%  "
            f"({self.seconds_face_in_crop}/{self.seconds_with_faces} seconds with face in crop)",
            f"Saliency focus:   {self.saliency_accuracy_pct:.0f}%  "
            f"(best face in crop)",
            f"Centering:        {self.centering_pct:.0f}%  "
            f"(best face in center third)",
            f"Stability:        {self.stability_score:.0f}/100",
            f"Cut coherence:    {self.cut_coherence_score:.0f}/100",
            f"Edge violations:  {self.edge_violation_pct:.0f}%",
            f"",
            f"Watchability:     {self.watchability_score:.0f}/100",
            f"  Hold quality:     {self.hold_quality:.0f}/100  (subjects held long enough?)",
            f"  Decisiveness:     {self.transition_decisiveness:.0f}/100  (moves committed?)",
            f"  Motion budget:    {self.motion_budget:.0f}/100  (total movement reasonable?)",
            f"",
            f"Problems found: {len(self.problems)}",
        ]
        if self.problems:
            lines.append("")
            for p in self.problems[:20]:
                t = p['time_sec']
                lines.append(f"  {int(t//60):02d}:{t%60:05.2f}  [{p['severity']}] {p['message']}")
            if len(self.problems) > 20:
                lines.append(f"  ... and {len(self.problems) - 20} more")
        return '\n'.join(lines)


class ReframeEvaluator:
    """Automated quality auditor for reframed video."""

    def __init__(self, plan: RenderPlan, perception: PerceptionResult):
        self.plan = plan
        self.perc = perception

    def run(self, on_progress: Callable = None) -> ReframeReport:
        report = ReframeReport()
        duration_sec = self.plan.duration_ms / 1000.0
        report.total_seconds = int(duration_sec)

        if report.total_seconds == 0:
            return report

        crop_w = self.plan.crop_w
        max_x = self.plan.max_x

        # ── Evaluate every second ──
        prev_x = None
        x_deltas = []
        cut_intervals = []
        last_cut_sec = 0

        for sec in range(report.total_seconds):
            time_ms = sec * 1000
            crop_x = clamp_x(interpolate_x(self.plan.keyframes, time_ms), max_x)

            # Find nearest face data
            nearest_t = self._nearest_sample(time_ms)
            faces = self.perc.face_timeline.get(nearest_t, []) if nearest_t is not None else []

            has_faces = len(faces) > 0
            face_in_crop = False
            best_face_in_crop = False
            edge_violation = False

            if has_faces:
                report.seconds_with_faces += 1

                # Check if ANY face center is in crop
                crop_left = crop_x
                crop_right = crop_x + crop_w
                for f in faces:
                    if crop_left <= f['cx'] <= crop_right:
                        face_in_crop = True
                        # Check edge violation (face bbox extends past crop edge)
                        if f['x'] < crop_left or f['x'] + f['w'] > crop_right:
                            edge_violation = True
                        break

                if face_in_crop:
                    report.seconds_face_in_crop += 1

                # Check if the BEST (most salient) face is in crop
                # Weight by confidence so validated false positives (low conf)
                # don't mislead the grading.
                best_face = max(faces, key=lambda f: (
                    f.get('saliency', 0) + f.get('mouth_motion', 0)
                ) * max(0.2, f.get('confidence', 0.5)))
                if crop_left <= best_face['cx'] <= crop_right:
                    best_face_in_crop = True
                    report.seconds_best_face_in_crop += 1

                    # Check centering: is best face in center third of crop?
                    center_left = crop_left + crop_w // 3
                    center_right = crop_left + (2 * crop_w) // 3
                    face_centered = center_left <= best_face['cx'] <= center_right
                    if face_centered:
                        report.seconds_face_centered += 1

            # Stability: track crop position delta
            if prev_x is not None:
                delta = abs(crop_x - prev_x)
                x_deltas.append(delta)
                # Detect cuts (large jumps)
                if delta > crop_w * 0.3:
                    interval = sec - last_cut_sec
                    cut_intervals.append(interval)
                    last_cut_sec = sec

            prev_x = crop_x

            # Score this second
            sec_score = {
                'time_sec': sec,
                'crop_x': crop_x,
                'n_faces': len(faces),
                'face_in_crop': face_in_crop,
                'best_face_in_crop': best_face_in_crop,
                'edge_violation': edge_violation,
            }
            report.second_scores.append(sec_score)

            # Flag problems
            if has_faces and not face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'HIGH',
                    'message': f'Face detected but NOT in crop (crop_x={crop_x}, '
                               f'faces at {[f["cx"] for f in faces]})',
                    'type': 'face_missing',
                })
            elif has_faces and not best_face_in_crop and face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Less salient face in crop; best face at cx={best_face["cx"]}',
                    'type': 'wrong_face',
                })
            if edge_violation:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'LOW',
                    'message': 'Face partially cut off at crop edge',
                    'type': 'edge_cut',
                })
            if has_faces and best_face_in_crop and not face_centered:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Best face off-center (cx={best_face["cx"]}, '
                               f'crop center={crop_x + crop_w//2})',
                    'type': 'off_center',
                })

            if on_progress and sec % 10 == 0:
                on_progress(sec / report.total_seconds)

        # ── Compute scores ──

        # Face coverage
        if report.seconds_with_faces > 0:
            report.face_coverage_pct = (
                report.seconds_face_in_crop / report.seconds_with_faces * 100)
            report.saliency_accuracy_pct = (
                report.seconds_best_face_in_crop / report.seconds_with_faces * 100)
            report.centering_pct = (
                report.seconds_face_centered / report.seconds_with_faces * 100)
        else:
            report.face_coverage_pct = 100
            report.saliency_accuracy_pct = 100
            report.centering_pct = 100

        # Stability — measure jitter, NOT intentional speaker switches
        # Exclude large cuts (>30% of crop width) from the average since those are
        # intentional speaker switches, not jitter
        if x_deltas:
            jitter_deltas = [d for d in x_deltas if d < crop_w * 0.3]
            if jitter_deltas:
                avg_jitter = np.mean(jitter_deltas)
                max_reasonable_jitter = crop_w * 0.08  # 8% of crop width per second
                report.stability_score = max(0, min(100,
                    100 - (avg_jitter / max(1, max_reasonable_jitter)) * 50))
            else:
                report.stability_score = 100  # all movements were intentional cuts
        else:
            report.stability_score = 100

        # Cut coherence
        if cut_intervals:
            rapid_cuts = sum(1 for i in cut_intervals if i < 1)
            report.cut_coherence_score = max(0, min(100,
                100 - rapid_cuts * 15))
        else:
            report.cut_coherence_score = 100

        # Edge violations
        edge_violations = sum(1 for s in report.second_scores if s['edge_violation'])
        report.edge_violation_pct = edge_violations / max(1, report.total_seconds) * 100

        # ── Watchability — does this feel like a human editor made it? ──

        # Hold quality: measure how long the crop stays on each target.
        # A human editor holds at least 0.5-1.0 seconds per subject.
        # Penalize rapid micro-movements that never settle.
        if x_deltas:
            # Count "holds" — consecutive seconds with minimal movement
            # 5% crop_w (~61px on 3840): imperceptible tracking adjustments
            hold_lengths = []
            current_hold = 0
            still_thresh = crop_w * 0.05  # 5% = essentially still
            for d in x_deltas:
                if d < still_thresh:
                    current_hold += 1
                else:
                    if current_hold > 0:
                        hold_lengths.append(current_hold)
                    current_hold = 0
            if current_hold > 0:
                hold_lengths.append(current_hold)

            if hold_lengths:
                avg_hold = np.mean(hold_lengths)
                # Score: avg hold of 3+ seconds = 100, 0.5s = 50, 0s = 0
                report.hold_quality = min(100, max(0, avg_hold * 33))
            else:
                report.hold_quality = 0
        else:
            report.hold_quality = 100

        # Transition decisiveness: moves should be quick and committed.
        # A human editor either holds still or moves decisively.
        # Penalize slow drifts (5-30px per second) — they look indecisive.
        if x_deltas:
            # Categorize each second: still (<5%), decisive (>10%), or drifty (5-10%)
            # Using matched thresholds from hold_quality for consistency
            still_count = sum(1 for d in x_deltas if d < still_thresh)
            decisive_count = sum(1 for d in x_deltas if d >= crop_w * 0.10)
            drifty_count = sum(1 for d in x_deltas
                               if still_thresh <= d < crop_w * 0.10)
            total = len(x_deltas)
            # Good = mostly still + some decisive. Bad = lots of drift.
            committed_pct = (still_count + decisive_count) / max(1, total)
            report.transition_decisiveness = min(100, committed_pct * 100)
        else:
            report.transition_decisiveness = 100

        # Motion budget: total pixels of DRIFT movement per minute.
        # Human editors keep drift (non-cut movement) reasonable — too much = nauseating.
        # IMPORTANT: Cuts (instant speaker switches) are intentional edits, NOT drift.
        # Only count interpolated/eased movement between cuts.
        if x_deltas and report.total_seconds > 0:
            # Separate cut deltas from drift deltas.
            # At cut boundaries, the delta is large and instant — not perceivable drift.
            drift_deltas = []
            for d in x_deltas:
                # Large instant jumps (>20% crop_w) are cuts — exclude from drift budget
                if d < crop_w * 0.20:
                    drift_deltas.append(d)
                # else: this is a cut, don't count it as drift

            drift_movement = sum(drift_deltas)
            drift_per_min = drift_movement / max(1, report.total_seconds / 60)
            # Budget: under 2000px/min drift = perfect, over 6000 = terrible
            budget_ratio = drift_per_min / 4000
            report.motion_budget = max(0, min(100, (1 - budget_ratio) * 100))
        else:
            report.motion_budget = 100

        # Composite watchability
        report.watchability_score = (
            report.hold_quality * 0.35 +
            report.transition_decisiveness * 0.35 +
            report.motion_budget * 0.30
        )

        # ── Overall score — now includes watchability ──
        report.overall_score = (
            report.face_coverage_pct * 0.25 +
            report.saliency_accuracy_pct * 0.20 +
            report.centering_pct * 0.10 +
            report.stability_score * 0.10 +
            report.cut_coherence_score * 0.10 +
            report.watchability_score * 0.20 +
            (100 - report.edge_violation_pct) * 0.05
        )

        # Grade
        if report.overall_score >= 90:
            report.grade = 'A'
        elif report.overall_score >= 75:
            report.grade = 'B'
        elif report.overall_score >= 60:
            report.grade = 'C'
        elif report.overall_score >= 40:
            report.grade = 'D'
        else:
            report.grade = 'F'

        if on_progress:
            on_progress(1.0)

        return report

    def _nearest_sample(self, time_ms: int) -> Optional[int]:
        """Find the nearest perception sample to a given time."""
        best_t = None
        best_d = float('inf')
        for t in self.perc.face_timeline:
            d = abs(t - time_ms)
            if d < best_d:
                best_d = d
                best_t = t
        return best_t if best_d < 1000 else None


# ═══════════════════════════════════════════════════════════════════════════
#  GUI — Preview player with source overlay + 9:16 output
# ═══════════════════════════════════════════════════════════════════════════

