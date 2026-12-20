"""Lightweight pre-render score reviewer (standard library only).

Reads a normalized note JSON and flags structural/harmonic issues before audio rendering:
  - low_intervals: muddy intervals below MIDI 52 (<4 st) or MIDI 48 (<7 st)
  - vertical_clash: simultaneous minor 2nd (1 st) or minor 9th (13 st) clashes
  - bass_polyphony: overlapping bass notes
  - block_chord_stiffness: chord track where >=90% of chords share identical onset/offset
  - unchanging_loop: >=8 consecutive bars repeating an identical pitch/rhythm pattern
  - no_breath: lead/melody track with long continuous runs lacking rests
  - flat_energy: sections with minimal variation in note density or average velocity
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _quant(x: float, step: float = 0.0625) -> float:
    return round(x / step) * step


def _group_events_by_onset(notes: list[dict[str, Any]], tol: float = 0.02) -> list[list[dict[str, Any]]]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (float(n["onset_beat"]), int(n["midi"])))
    groups: list[list[dict[str, Any]]] = [[ordered[0]]]
    for n in ordered[1:]:
        if abs(float(n["onset_beat"]) - float(groups[-1][0]["onset_beat"])) <= tol:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def _bar_signature(notes: list[dict[str, Any]], bar_idx: int, beats_per_bar: float) -> tuple:
    start = bar_idx * beats_per_bar
    end = start + beats_per_bar
    items = []
    for n in notes:
        t0 = float(n["onset_beat"])
        if start <= t0 < end:
            items.append((_quant(t0 - start), _quant(float(n["dur_beat"])), int(n["midi"])))
    return tuple(sorted(items))


def review_score(score: dict[str, Any], beats_per_bar: float = 4.0) -> list[dict[str, Any]]:
    """Analyze a score dict and return a list of findings."""
    findings: list[dict[str, Any]] = []
    tracks: list[dict[str, Any]] = score.get("tracks", [])
    sections: list[dict[str, Any]] = score.get("sections", [])

    # Collect pitched notes for vertical checks
    pitched_notes: list[tuple[float, float, int, str]] = []
    max_beat = 0.0

    for tr in tracks:
        tname = str(tr.get("name", "unnamed"))
        role = str(tr.get("role", "other")).lower()
        notes: list[dict[str, Any]] = tr.get("notes", [])
        if not notes:
            continue

        for n in notes:
            t0 = float(n["onset_beat"])
            dur = max(0.01, float(n["dur_beat"]))
            midi = int(n["midi"])
            max_beat = max(max_beat, t0 + dur)
            if role != "drums":
                pitched_notes.append((t0, t0 + dur, midi, tname))

        # 1. Bass polyphony
        if role == "bass":
            ordered = sorted(notes, key=lambda n: float(n["onset_beat"]))
            overlaps = 0
            first_bar = None
            for a, b in zip(ordered, ordered[1:]):
                a_end = float(a["onset_beat"]) + float(a["dur_beat"])
                b_start = float(b["onset_beat"])
                if a_end - b_start > 0.03:
                    overlaps += 1
                    if first_bar is None:
                        first_bar = int(b_start // beats_per_bar) + 1
            if overlaps > 0:
                findings.append({
                    "rule": "bass_polyphony",
                    "track": tname,
                    "count": overlaps,
                    "first_bar": first_bar,
                    "message": f"Bass track '{tname}' has {overlaps} overlapping note pair(s) (first at bar {first_bar}).",
                })

        # 2. Block-chord stiffness
        if role == "chords":
            groups = _group_events_by_onset(notes)
            multi = [g for g in groups if len(g) >= 2]
            if len(multi) >= 4:
                same_dur = 0
                for g in multi:
                    durs = [float(n["dur_beat"]) for n in g]
                    if max(durs) - min(durs) <= 0.02:
                        same_dur += 1
                ratio = same_dur / len(multi)
                if ratio >= 0.90:
                    findings.append({
                        "rule": "block_chord_stiffness",
                        "track": tname,
                        "ratio": round(ratio, 3),
                        "message": f"Chord track '{tname}' plays {ratio*100:.0f}% block chords with identical onset/duration.",
                    })

        # 3. Unchanging loop (>= 8 consecutive identical bars)
        total_bars = int(max_beat // beats_per_bar) + 1
        bar_sigs = [_bar_signature(notes, b, beats_per_bar) for b in range(total_bars)]
        run_len = 0
        prev_sig: tuple | None = None
        run_start = 0
        longest = 0
        longest_start = 0
        for b, sig in enumerate(bar_sigs):
            if sig and sig == prev_sig:
                run_len += 1
            else:
                prev_sig = sig
                run_len = 1 if sig else 0
                run_start = b
            if run_len > longest:
                longest = run_len
                longest_start = run_start
        if longest >= 8:
            findings.append({
                "rule": "unchanging_loop",
                "track": tname,
                "bars": longest,
                "start_bar": longest_start + 1,
                "message": f"Track '{tname}' repeats an identical bar pattern for {longest} bars from bar {longest_start + 1}.",
            })

        # 4. No breath in lead/melody
        if role == "lead":
            ordered = sorted(notes, key=lambda n: float(n["onset_beat"]))
            seg_start = float(ordered[0]["onset_beat"])
            seg_end = seg_start + float(ordered[0]["dur_beat"])
            max_span = seg_end - seg_start
            max_bar = int(seg_start // beats_per_bar) + 1
            for n in ordered[1:]:
                t0 = float(n["onset_beat"])
                t1 = t0 + float(n["dur_beat"])
                if t0 - seg_end >= 0.35:
                    seg_start, seg_end = t0, t1
                else:
                    seg_end = max(seg_end, t1)
                span = seg_end - seg_start
                if span > max_span:
                    max_span = span
                    max_bar = int(seg_start // beats_per_bar) + 1
            if max_span >= 4.0 * beats_per_bar:
                findings.append({
                    "rule": "no_breath",
                    "track": tname,
                    "span_beats": round(max_span, 2),
                    "start_bar": max_bar,
                    "message": f"Lead track '{tname}' runs {max_span:.1f} beats without a >=0.35-beat rest (from bar {max_bar}).",
                })

    # 5. Vertical checks (low_intervals & vertical_clash) on 0.25-beat grid
    grid_step = 0.25
    n_slots = int(max_beat / grid_step) + 1
    low_hits: set[tuple[int, int, int]] = set()
    clash_hits: set[tuple[int, int, int]] = set()
    low_first_bar: int | None = None
    clash_first_bar: int | None = None

    slot_notes: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for t0, t1, midi, tname in pitched_notes:
        s0 = int(t0 / grid_step)
        s1 = max(s0 + 1, int((t1 - 0.01) / grid_step) + 1)
        for s in range(s0, min(s1, n_slots)):
            slot_notes[s].append((midi, tname))

    for s, items in slot_notes.items():
        if len(items) < 2:
            continue
        pitches = sorted(set(m for m, _ in items))
        bar_num = int((s * grid_step) // beats_per_bar) + 1
        for i in range(len(pitches)):
            for j in range(i + 1, len(pitches)):
                lo, hi = pitches[i], pitches[j]
                diff = hi - lo
                if (lo < 48 and 0 < diff < 7) or (lo < 52 and 0 < diff < 4):
                    low_hits.add((s, lo, hi))
                    if low_first_bar is None:
                        low_first_bar = bar_num
                if diff in (1, 13):
                    clash_hits.add((s, lo, hi))
                    if clash_first_bar is None:
                        clash_first_bar = bar_num

    if low_hits:
        findings.append({
            "rule": "low_intervals",
            "count": len(low_hits),
            "first_bar": low_first_bar,
            "message": f"Detected {len(low_hits)} narrow low-register interval slot(s) below MIDI 52 (first at bar {low_first_bar}).",
        })
    if clash_hits:
        findings.append({
            "rule": "vertical_clash",
            "count": len(clash_hits),
            "first_bar": clash_first_bar,
            "message": f"Detected {len(clash_hits)} simultaneous minor-2nd/minor-9th clash slot(s) (first at bar {clash_first_bar}).",
        })

    # 6. Flat energy across sections
    if len(sections) >= 2:
        densities: list[float] = []
        vels: list[float] = []
        all_notes = [n for tr in tracks for n in tr.get("notes", [])]
        for sec in sections:
            sb = float(sec["start_beat"])
            eb = float(sec["end_beat"])
            span_bars = max(0.25, (eb - sb) / beats_per_bar)
            sn = [n for n in all_notes if sb <= float(n["onset_beat"]) < eb]
            densities.append(len(sn) / span_bars)
            if sn:
                vels.append(sum(float(n.get("vel", 0.7)) for n in sn) / len(sn))
        if densities:
            d_ratio = max(densities) / max(1e-6, min(densities))
            v_span = (max(vels) - min(vels)) if len(vels) >= 2 else 0.0
            if d_ratio < 1.25 and v_span < 0.08:
                findings.append({
                    "rule": "flat_energy",
                    "density_ratio": round(d_ratio, 2),
                    "velocity_span": round(v_span, 3),
                    "message": f"Section energy is flat (density ratio {d_ratio:.2f}x, avg velocity span {v_span:.3f}).",
                })

    return findings


def _run_self_test() -> int:
    # Bad score intentionally triggers all 7 rules
    bad_notes_chords = []
    bad_notes_loop = []
    for bar in range(8):
        b = bar * 4.0
        bad_notes_chords.extend([
            {"onset_beat": b, "dur_beat": 2.0, "midi": 60, "vel": 0.70},
            {"onset_beat": b, "dur_beat": 2.0, "midi": 64, "vel": 0.70},
            {"onset_beat": b, "dur_beat": 2.0, "midi": 67, "vel": 0.70},
        ])
        bad_notes_loop.append({"onset_beat": b, "dur_beat": 1.0, "midi": 60, "vel": 0.70})

    bad_score = {
        "bpm": 120,
        "sections": [
            {"name": "A", "start_beat": 0.0, "end_beat": 16.0},
            {"name": "B", "start_beat": 16.0, "end_beat": 32.0},
        ],
        "tracks": [
            {"name": "Bass", "role": "bass", "notes": [
                {"onset_beat": 0.0, "dur_beat": 1.5, "midi": 40, "vel": 0.70},
                {"onset_beat": 1.0, "dur_beat": 1.0, "midi": 41, "vel": 0.70},  # overlap + low interval + b2 clash
                {"onset_beat": 16.0, "dur_beat": 1.5, "midi": 40, "vel": 0.70},
                {"onset_beat": 17.0, "dur_beat": 1.0, "midi": 41, "vel": 0.70},
            ]},
            {"name": "Keys", "role": "chords", "notes": bad_notes_chords},
            {"name": "Lead", "role": "lead", "notes": [
                {"onset_beat": i * 1.0, "dur_beat": 0.9, "midi": 72 + (i % 3), "vel": 0.70}
                for i in range(32)  # continuous across both sections without rest
            ]},
            {"name": "Ost", "role": "other", "notes": bad_notes_loop},
        ],
    }

    bad_rules = {f["rule"] for f in review_score(bad_score)}
    expected_rules = {
        "bass_polyphony",
        "block_chord_stiffness",
        "unchanging_loop",
        "no_breath",
        "low_intervals",
        "vertical_clash",
        "flat_energy",
    }
    missing = expected_rules - bad_rules
    if missing:
        print(f"SELF-TEST FAIL: missing rules on bad score: {sorted(missing)}")
        return 1

    # Good score should produce 0 findings
    good_score = {
        "bpm": 120,
        "sections": [
            {"name": "Verse", "start_beat": 0.0, "end_beat": 16.0},
            {"name": "Chorus", "start_beat": 16.0, "end_beat": 32.0},
        ],
        "tracks": [
            {"name": "Bass", "role": "bass", "notes": [
                {"onset_beat": 0.0, "dur_beat": 1.8, "midi": 40, "vel": 0.62},
                {"onset_beat": 4.0, "dur_beat": 1.8, "midi": 43, "vel": 0.62},
                {"onset_beat": 16.0, "dur_beat": 0.8, "midi": 36, "vel": 0.86},
                {"onset_beat": 17.5, "dur_beat": 0.8, "midi": 43, "vel": 0.82},
                {"onset_beat": 20.0, "dur_beat": 0.8, "midi": 41, "vel": 0.85},
                {"onset_beat": 22.0, "dur_beat": 0.8, "midi": 45, "vel": 0.88},
            ]},
            {"name": "Keys", "role": "chords", "notes": [
                {"onset_beat": 0.0, "dur_beat": 1.5, "midi": 60, "vel": 0.55},
                {"onset_beat": 0.05, "dur_beat": 1.2, "midi": 64, "vel": 0.58},
                {"onset_beat": 16.0, "dur_beat": 1.0, "midi": 60, "vel": 0.80},
                {"onset_beat": 16.0, "dur_beat": 1.4, "midi": 64, "vel": 0.78},
                {"onset_beat": 18.0, "dur_beat": 0.9, "midi": 62, "vel": 0.82},
                {"onset_beat": 18.0, "dur_beat": 1.2, "midi": 67, "vel": 0.84},
                {"onset_beat": 20.0, "dur_beat": 1.0, "midi": 59, "vel": 0.79},
                {"onset_beat": 20.0, "dur_beat": 1.5, "midi": 64, "vel": 0.82},
                {"onset_beat": 24.0, "dur_beat": 0.8, "midi": 60, "vel": 0.83},
                {"onset_beat": 24.0, "dur_beat": 1.2, "midi": 67, "vel": 0.86},
            ]},
            {"name": "Lead", "role": "lead", "notes": [
                {"onset_beat": 0.0, "dur_beat": 1.5, "midi": 72, "vel": 0.65},
                {"onset_beat": 2.0, "dur_beat": 1.0, "midi": 74, "vel": 0.68},
                # Breath before chorus
                {"onset_beat": 16.0, "dur_beat": 1.2, "midi": 76, "vel": 0.88},
                {"onset_beat": 17.5, "dur_beat": 1.0, "midi": 79, "vel": 0.92},
                {"onset_beat": 19.0, "dur_beat": 1.0, "midi": 77, "vel": 0.86},
            ]},
        ],
    }
    good_findings = review_score(good_score)
    if good_findings:
        print(f"SELF-TEST FAIL: unexpected findings on good score: {good_findings}")
        return 1

    print(f"SELF-TEST PASS: bad score triggered all {len(expected_rules)} rules; good score had 0 findings.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-render score audit (standard library only).")
    parser.add_argument("score_json", nargs="?", type=Path, help="Normalized score JSON path.")
    parser.add_argument("--beats-per-bar", type=float, default=4.0, help="Beats per bar (default: 4.0).")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()

    if args.score_json is None or not args.score_json.exists():
        print("Usage: python review_score.py <score.json> [--beats-per-bar 4.0] | --self-test")
        return 2

    score = json.loads(args.score_json.read_text(encoding="utf-8"))
    findings = review_score(score, beats_per_bar=args.beats_per_bar)
    if not findings:
        print("OK: no structural or harmonic issues flagged.")
        return 0

    print(f"Findings ({len(findings)}):")
    for f in findings:
        print(f"  - [{f['rule']}] {f['message']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
