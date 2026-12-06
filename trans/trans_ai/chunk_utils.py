import hashlib
import json
import os
import re
import down.down as down
from .config import ForceStopException


def _is_stopped(check, check_i=None):
    if check_i:
        try:
            if check_i():
                raise ForceStopException()
        except ForceStopException:
            raise
        except Exception:
            pass

    try:
        return bool(check and check())
    except Exception:
        return False


def repair_chunk_boundaries(chunks, raw=False):
    if not chunks:
        return chunks

    chunks = list(chunks)
    i = 0

    while i < len(chunks) - 1:
        current = chunks[i].splitlines(keepends=True)
        following = chunks[i + 1].splitlines(keepends=True)

        if not current or not following:
            i += 1
            continue

        last_line = current[-1].strip()
        first_line = following[0].strip()

        if not raw and last_line == '+---+':
            take = min(2, len(following))
            chunks[i] += ''.join(following[:take])
            chunks[i + 1] = ''.join(following[take:])
            if not chunks[i + 1]:
                chunks.pop(i + 1)
            continue

        if raw and re.fullmatch(r'={4,}', last_line):
            if re.fullmatch(r'={4,}', first_line):
                chunks[i] += ''.join(following[:1])
                chunks[i + 1] = ''.join(following[1:])
                if not chunks[i + 1]:
                    chunks.pop(i + 1)
                continue

            if len(following) >= 2 and re.fullmatch(r'={4,}', following[1].strip()):
                take = 2
                while take < len(following) and not following[take].strip():
                    take += 1
                if take < len(following):
                    take += 1
                chunks[i] += ''.join(following[:take])
                chunks[i + 1] = ''.join(following[take:])
                if not chunks[i + 1]:
                    chunks.pop(i + 1)
                continue

        i += 1

    return chunks


def adjust_split_mid(lines, mid, raw):
    n = len(lines)
    if n < 2:
        return mid

    mid = max(1, min(mid, n - 1))

    for _ in range(n):
        changed = False

        if not raw and lines[mid - 1].strip() == '+---+':
            mid = min(n - 1, mid + 2)
            changed = True

        if raw:
            left = lines[mid - 1].strip()
            right = lines[mid].strip()

            if re.fullmatch(r'={4,}', left):
                mid = min(n - 1, mid + 2)
                changed = True
            elif re.fullmatch(r'={4,}', right):
                if mid >= 2 and lines[mid - 2].strip():
                    mid = max(1, mid - 1)
                    changed = True

        if not changed:
            break

    return max(1, min(mid, n - 1))


def prepare_output_paths(title, max_chars):
    out = down.downin.base_data.OUTFOLDER + '/'
    os.makedirs(os.path.join(out, "trs"), exist_ok=True)
    safe = re.sub(r'[\\/:*?"<>|]', '_', title).strip()
    ai_dir = os.path.join(out, "trs", f'ai_down_{safe}_{max_chars}')
    os.makedirs(ai_dir, exist_ok=True)
    return out, safe, ai_dir

def chunk_source_digest(text):
    return hashlib.sha1((text or '').encode('utf-8')).hexdigest()


def write_chunk_source(ai_dir, idx, source):
    try:
        with open(os.path.join(ai_dir, f'{idx}.src'), 'w', encoding='utf-8') as f:
            f.write(chunk_source_digest(source))
    except Exception:
        pass


def load_json_originals(json_path):
    if not json_path:
        return {}
    try:
        if not os.path.exists(json_path):
            return {}
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        originals = {}
        for key, value in data.items():
            m = re.fullmatch(r'(\d+)-j', str(key))
            if m and isinstance(value, str):
                originals[int(m.group(1)) + 1] = value
        return originals
    except Exception:
        return {}


def _set_aside_stale_chunk(ai_dir, idx):
    for ext in ('txt', 'src'):
        try:
            cur = os.path.join(ai_dir, f'{idx}.{ext}')
            if os.path.exists(cur):
                os.replace(cur, os.path.join(ai_dir, f'{idx}.old.{ext}'))
        except Exception:
            pass


def check_cached_chunk(ai_dir, idx, source, json_originals):
    txt_path = os.path.join(ai_dir, f'{idx}.txt')
    src_path = os.path.join(ai_dir, f'{idx}.src')

    if not os.path.exists(txt_path):
        return None, None
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception:
        return None, None
    if not text or text.startswith('[번역 실패'):
        return None, None

    reason = None
    if os.path.exists(src_path):
        try:
            with open(src_path, 'r', encoding='utf-8') as f:
                saved_digest = f.read().strip()
        except Exception:
            saved_digest = None
        if saved_digest == chunk_source_digest(source):
            return text, None
        reason = '원문이 바뀜'
    elif json_originals and idx in json_originals:
        if json_originals[idx] == source:
            write_chunk_source(ai_dir, idx, source)
            return text, None
        reason = '원문이 바뀜'
    else:
        reason = '원문 확인 정보 없음'

    _set_aside_stale_chunk(ai_dir, idx)
    return None, reason


def read_chunk_file(ai_dir, idx):
    try:
        with open(os.path.join(ai_dir, f'{idx}.txt'), 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception:
        return None
    if not text or text.startswith('[번역 실패'):
        return None
    return text


def apply_chunk_file_edits(ai_dir, items, parts):
    changed = 0
    for pos, item in enumerate(items):
        cur = parts[pos]
        if cur is None:
            continue
        saved = read_chunk_file(ai_dir, item.idx)
        if saved is not None and saved != cur:
            parts[pos] = saved
            changed += 1
    return changed
