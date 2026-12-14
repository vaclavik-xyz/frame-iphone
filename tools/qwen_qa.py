"""Vision-model QA and tagging for frame-iphone datasets using Qwen on gb10.

Connects to an OpenAI-compatible vision chat-completions endpoint (e.g. Qwen4-35B-FP8 on
gb10 via SSH tunnel: `ssh -N -L 18888:127.0.0.1:18888 gb10`) and provides two subcommands:

- `audit-manifest DIR`: renders a crop with the labelled screen outline for exported
  positive views, asks the vision model whether the outline matches the phone display
  (`good` / `shifted` / `bad`), saves `qwen_audit.jsonl` (resumable), and optionally
  writes `manifest.clean.jsonl` with rejected views removed.
- `tag-recording REC`: samples frames from a recording (`--every N`), asks the vision
  model whether the phone is visible, covered by fingers, dark, or landscape, saves
  `qwen_tags.jsonl`, and prints contiguous `phone_visible` set intervals.

usage:
  python tools/qwen_qa.py audit-manifest DIR [--url URL] [--model MODEL] [--workers 8]
                                             [--src interp] [--max N] [--write-clean]
                                             [--drop-shifted]
  python tools/qwen_qa.py tag-recording REC  [--url URL] [--model MODEL] [--workers 8]
                                             [--every 10] [--cam slam_left]
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_URL = 'http://127.0.0.1:18888/v1/chat/completions'
DEFAULT_MODEL = 'Qwen4-35B-FP8'

AUDIT_PROMPT = (
    'This is a grayscale/IR headset camera crop of a smartphone (iPhone) with a colored '
    'quadrilateral outline drawn on top of the image. The outline is supposed to trace the '
    'four edges of the phone display.\n'
    'Classify the outline accuracy as one of:\n'
    '- "good": the outline closely aligns with the visible edges of the phone display '
    '(fingers may partially cover the display, that is still "good" if visible edges align).\n'
    '- "shifted": the phone display is visible, but the outline is noticeably offset, '
    'rotated, or wrong size compared to the display edges.\n'
    '- "bad": the outline is on the wrong object, or there is no phone display there.\n'
    'Reply with ONLY a JSON object: {"verdict": "good"|"shifted"|"bad", "reason": "short phrase"}.'
)

TAG_PROMPT = (
    'This is a grayscale/IR camera frame from a VR headset.\n'
    'Inspect whether a smartphone (iPhone) is visible anywhere in the frame.\n'
    'Reply with ONLY a JSON object with boolean fields:\n'
    '{"phone_visible": true/false, "fingers_on_screen": true/false, '
    '"dark_screen": true/false, "landscape": true/false}.\n'
    'If phone_visible is false, set the other three fields to false.'
)

_JSON_OBJ_RE = re.compile(r'\{[^{}]*\}', re.S)


def extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply."""
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[a-zA-Z0-9_-]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(text)
    if not m:
        raise ValueError(f'no JSON object in reply: {text[:200]!r}')
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError(f'expected JSON object, got {type(obj).__name__}')
    return obj


def call_vision(
    url: str,
    model: str,
    prompt: str,
    jpeg_bytes: bytes,
    *,
    timeout: float = 60.0,
    max_tokens: int = 1024,
    thinking_budget: int | None = 128,
) -> dict[str, Any]:
    """Send one JPEG image + prompt to an OpenAI-compatible vision endpoint and parse JSON."""
    b64 = base64.b64encode(jpeg_bytes).decode('ascii')
    payload: dict[str, Any] = {
        'model': model,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}},
            ],
        }],
        'max_tokens': max_tokens,
        'temperature': 0.0,
    }
    if thinking_budget is not None:
        payload['thinking_budget'] = thinking_budget
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    content = data['choices'][0]['message'].get('content') or ''
    return extract_json(content)


def render_label_crop(img: np.ndarray, corners: list[list[float]], src: str | None = None, size: int = 384) -> bytes:
    """Draw the labelled quadrilateral on a padded crop around the phone and encode as JPEG."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    q = np.asarray(corners, dtype=np.float64)
    h, w = bgr.shape[:2]
    pad = max(40, int(0.25 * max(float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1])))))
    x0 = max(0, int(np.floor(q[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(q[:, 1].min())) - pad)
    x1 = min(w, int(np.ceil(q[:, 0].max())) + pad)
    y1 = min(h, int(np.ceil(q[:, 1].max())) + pad)
    color = (0, 255, 0) if src == 'anchor' else (0, 255, 255)
    cv2.polylines(bgr, [np.round(q * 4).astype(np.int32)], True, color, 2, cv2.LINE_AA, shift=2)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        crop = bgr
    ch, cw = crop.shape[:2]
    scale = min(1.0, size / max(ch, cw)) if max(ch, cw) > size else min(2.0, size / max(ch, cw))
    if abs(scale - 1.0) > 1e-3:
        crop = cv2.resize(crop, (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('failed to encode crop JPEG')
    return buf.tobytes()


def encode_frame_jpeg(img: np.ndarray, max_width: int = 640) -> bytes:
    """Downscale a frame to max_width and encode as JPEG."""
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError('failed to encode frame JPEG')
    return buf.tobytes()


def contiguous_intervals(indices: list[int], step: int) -> list[list[int]]:
    """Group sorted positive sample indices into [start, end] ranges (bridging gaps <= step)."""
    if not indices:
        return []
    out: list[list[int]] = [[indices[0], indices[0]]]
    for idx in indices[1:]:
        if idx - out[-1][1] <= step:
            out[-1][1] = idx
        else:
            out.append([idx, idx])
    return out


def cmd_audit_manifest(args: argparse.Namespace) -> int:
    manifest_path = os.path.join(args.dir, 'manifest.jsonl')
    audit_path = args.out or os.path.join(args.dir, 'qwen_audit.jsonl')
    with open(manifest_path, encoding='utf-8') as f:
        items = [json.loads(line) for line in f if line.strip()]

    done: dict[str, dict[str, Any]] = {}
    if os.path.exists(audit_path):
        with open(audit_path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get('verdict') == 'error':
                        done.pop(rec['file'], None)   # failed call (tunnel down, timeout): retry it
                    else:
                        done[rec['file']] = rec

    todo = [
        it for it in items
        if it.get('corners') is not None
        and (args.src is None or it.get('src') == args.src)
        and it['file'] not in done
    ]
    if args.max is not None:
        todo = todo[:args.max]

    print(f'audit-manifest: {len(items)} total, {len(done)} already audited, {len(todo)} to check', flush=True)
    t0 = time.time()

    def _check(it: dict[str, Any]) -> dict[str, Any]:
        img_path = os.path.join(args.dir, it['file'])
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {'file': it['file'], 'take': it.get('take'), 'i': it.get('i'),
                    'src': it.get('src'), 'verdict': 'error', 'reason': 'unreadable image'}
        jpg = render_label_crop(img, it['corners'], it.get('src'))
        try:
            res = call_vision(args.url, args.model, AUDIT_PROMPT, jpg, timeout=args.timeout)
            verdict = str(res.get('verdict', 'error')).lower().strip()
            if verdict not in ('good', 'shifted', 'bad'):
                verdict = 'error'
            reason = str(res.get('reason', ''))
        except Exception as exc:
            verdict, reason = 'error', str(exc)
        return {
            'file': it['file'],
            'take': it.get('take'),
            'i': it.get('i'),
            'src': it.get('src'),
            'verdict': verdict,
            'reason': reason,
        }

    if todo:
        with open(audit_path, 'a', encoding='utf-8') as out_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_check, it) for it in todo]
                for k, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done[rec['file']] = rec
                    out_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    out_f.flush()
                    if k % 25 == 0 or k == len(todo):
                        dt = time.time() - t0
                        print(f'  {k}/{len(todo)} ({k / max(dt, 1e-3):.1f} img/s)', flush=True)

    counts: dict[str, int] = {}
    for rec in done.values():
        v = rec.get('verdict', 'error')
        counts[v] = counts.get(v, 0) + 1
    print('verdicts:', json.dumps(counts, sort_keys=True), flush=True)

    if args.write_clean:
        reject = {'bad', 'shifted'} if args.drop_shifted else {'bad'}
        clean_path = os.path.join(args.dir, 'manifest.clean.jsonl')
        kept = 0
        dropped = 0
        with open(clean_path, 'w', encoding='utf-8') as f:
            for it in items:
                rec = done.get(it['file'])
                if rec is not None and rec.get('verdict') in reject:
                    dropped += 1
                    continue
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
                kept += 1
        print(f'wrote {clean_path}: kept {kept}, dropped {dropped}', flush=True)
    return 0


def cmd_tag_recording(args: argparse.Namespace) -> int:
    from fip.sources.recording import RecordingSource

    src = RecordingSource(args.rec, use_poses=False)
    n_sets = len(src)
    tag_path = args.out or os.path.join(args.rec, 'qwen_tags.jsonl')

    done: dict[int, dict[str, Any]] = {}
    if os.path.exists(tag_path):
        with open(tag_path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if 'error' in rec:
                        done.pop(int(rec['i']), None)   # failed call: retry it
                    else:
                        done[int(rec['i'])] = rec

    indices = list(range(0, n_sets, args.every))
    if args.max is not None:
        indices = indices[:args.max]
    todo = [i for i in indices if i not in done]
    print(f'tag-recording: {n_sets} sets, sampling {len(indices)} (every {args.every}), {len(todo)} to check', flush=True)

    frames_jpg: list[tuple[int, bytes]] = []
    for i in todo:
        fs = src.read(i)
        if args.cam not in fs.frames:
            continue
        frames_jpg.append((i, encode_frame_jpeg(fs.frames[args.cam].image)))

    t0 = time.time()

    def _tag(item: tuple[int, bytes]) -> dict[str, Any]:
        i, jpg = item
        try:
            res = call_vision(args.url, args.model, TAG_PROMPT, jpg, timeout=args.timeout)
            return {
                'i': i,
                'phone_visible': bool(res.get('phone_visible', False)),
                'fingers_on_screen': bool(res.get('fingers_on_screen', False)),
                'dark_screen': bool(res.get('dark_screen', False)),
                'landscape': bool(res.get('landscape', False)),
            }
        except Exception as exc:
            return {'i': i, 'error': str(exc)}

    if frames_jpg:
        with open(tag_path, 'a', encoding='utf-8') as out_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_tag, item) for item in frames_jpg]
                for k, fut in enumerate(as_completed(futs), 1):
                    rec = fut.result()
                    done[rec['i']] = rec
                    out_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    out_f.flush()
                    if k % 20 == 0 or k == len(frames_jpg):
                        dt = time.time() - t0
                        print(f'  {k}/{len(frames_jpg)} ({k / max(dt, 1e-3):.1f} img/s)', flush=True)

    ordered = [done[i] for i in sorted(done) if 'error' not in done[i]]
    failed = len(done) - len(ordered)
    if failed:
        print(f'tag-recording: {failed} samples failed (retried on the next run)', flush=True)
    vis = [r['i'] for r in ordered if r.get('phone_visible')]
    fing = sum(1 for r in ordered if r.get('fingers_on_screen'))
    dark = sum(1 for r in ordered if r.get('dark_screen'))
    land = sum(1 for r in ordered if r.get('landscape'))
    intervals = contiguous_intervals(vis, args.every)
    print(
        f'summary ({len(ordered)} tagged): visible={len(vis)}, fingers={fing}, '
        f'dark={dark}, landscape={land}',
        flush=True,
    )
    print('visible intervals:', json.dumps(intervals), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Qwen vision QA and tagging for frame-iphone.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--url', default=DEFAULT_URL)
        p.add_argument('--model', default=DEFAULT_MODEL)
        p.add_argument('--workers', type=int, default=8)
        p.add_argument('--timeout', type=float, default=60.0)
        p.add_argument('--max', type=int, default=None)
        p.add_argument('--out', default=None)

    p_aud = sub.add_parser('audit-manifest', help='Audit exported training labels with Qwen vision.')
    p_aud.add_argument('dir', help='Export directory containing manifest.jsonl')
    p_aud.add_argument('--src', default=None, help='Filter by label src (e.g. interp or anchor)')
    p_aud.add_argument('--write-clean', action='store_true', help='Write manifest.clean.jsonl')
    p_aud.add_argument('--drop-shifted', action='store_true', help='Also drop shifted labels in clean manifest')
    add_common(p_aud)

    p_tag = sub.add_parser('tag-recording', help='Tag recording frames (phone visibility, fingers, dark, landscape).')
    p_tag.add_argument('rec', help='Recording directory')
    p_tag.add_argument('--every', type=int, default=10, help='Sample every Nth set (default 10 ~ 0.5s)')
    p_tag.add_argument('--cam', default='slam_left', help='Camera key to inspect')
    add_common(p_tag)

    args = ap.parse_args(argv)
    if args.cmd == 'audit-manifest':
        return cmd_audit_manifest(args)
    return cmd_tag_recording(args)


if __name__ == '__main__':
    raise SystemExit(main())
