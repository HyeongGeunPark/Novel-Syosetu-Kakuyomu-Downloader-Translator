import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional

import anthropic

import down.down as down
from ai import AiTarget
from ai.models.claude import classify_batch_failure, build_effort, needs_translation_assist
from app_state import state
from trans.trans_ai_utils import (
    split_text_by_lines,
    get_japanese_ratio,
    restore_img_placeholders,
    ruby_to_trans_format,
    trans_format_to_ruby,
    IMG_PLACEHOLDER
)
from . import config
from .config import ForceStopException
from .chunk_utils import (
    _is_stopped,
    repair_chunk_boundaries,
    prepare_output_paths,
    check_cached_chunk,
    read_chunk_file,
    load_json_originals,
    write_chunk_source,
    chunk_source_digest
)
from .chunk_translator import _build_chunk_system_prompt
from .validator import validate_translation_ratios, check_line_count
from .novel_translator import _resolve_novel_input, TransAi_All


MANIFEST_VERSION = 2
POLL_SECONDS = 30
RESULT_RETENTION_DAYS = 29
MAX_RETRY_ROUNDS = 1
_TERMINAL_STATUSES = ("finished", "canceled", "failed")
_SERVER_BATCH_STATUSES = ("submitted", "ended")
_PROCESSED_KINDS = ("ok", "empty", "refusal", "max_tokens")


class _BatchStopped(Exception):
    pass


class _BatchFailed(Exception):
    def __init__(self, message, hints=()):
        super().__init__(message)
        self.message = message
        self.hints = list(hints)


def _get_claude_model():
    return config.ai_route.get_model(AiTarget.CLAUDE)


def _first(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _parse_model_names(model_name):
    if isinstance(model_name, str):
        return [x.strip() for x in model_name.split(',') if x.strip()]
    return [str(x).strip() for x in (model_name or []) if str(x).strip()]


def _key_fp(key):
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:12] if key else ''


def _log(log_callback, check_i, msg):
    if log_callback and not (check_i and check_i()):
        log_callback(msg)


def _sleep_with_stop(seconds, check, check_i):
    end = time.monotonic() + max(0.0, float(seconds))
    while True:
        if _is_stopped(check, check_i):
            return True
        remaining = end - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.5, remaining))


def _is_transient_error(err):
    if isinstance(err, (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError)):
        return True
    if isinstance(err, anthropic.APIStatusError):
        try:
            return int(getattr(err, 'status_code', 0) or 0) >= 500
        except (TypeError, ValueError):
            return False
    return False


def _is_access_error(err):
    return isinstance(err, (anthropic.AuthenticationError, anthropic.NotFoundError, anthropic.PermissionDeniedError))


def batch_unsupported_reason(model_name, ai_target, br_start, is_multi: bool, is_json: bool) -> Optional[str]:
    models = _parse_model_names(model_name)
    if len(models) != 1:
        return '배치 번역은 모델을 하나만 쓸 때 가능합니다.'

    targets = _as_list(config.AI_TARGET if ai_target is None else ai_target)
    try:
        if not targets or any(t is None or int(t) != int(AiTarget.CLAUDE) for t in targets):
            return '배치 번역은 Claude 모델에서만 쓸 수 있습니다.'
    except (TypeError, ValueError):
        return '배치 번역은 Claude 모델에서만 쓸 수 있습니다.'

    for b in _as_list(br_start):
        try:
            if int(b or 0) > 0:
                return "배치 번역은 '분할 시작'이 0일 때만 쓸 수 있습니다."
        except (TypeError, ValueError):
            return "배치 번역은 '분할 시작'이 0일 때만 쓸 수 있습니다."

    if is_multi:
        return '배치 번역은 아직 다중 파일 번역을 지원하지 않습니다.'
    if is_json:
        return '배치 번역은 아직 JSON 재번역을 지원하지 않습니다.'
    return None


def _mask_source(source, raw):
    # chunk_translator.py 134-148과 같아야 한다.
    img_tags = config.IMG_TAG_PATTERN.findall(source)
    masked = config.IMG_TAG_PATTERN.sub(IMG_PLACEHOLDER, source)
    has_ruby = '<ruby' in masked
    if has_ruby:
        masked = ruby_to_trans_format(masked)
    if raw:
        expected_delimiter_count = len(re.findall(r'^={4,}$', masked, re.MULTILINE))
    else:
        expected_delimiter_count = masked.count('+---+')
    return masked, img_tags, has_ruby, expected_delimiter_count


def prepare_chunk_request(source, raw, dicts, model_name, temperature, thinking_budget, api_key):
    if not source or not source.splitlines(keepends=True):
        return None
    if get_japanese_ratio(source) < 0.03:
        return None

    masked, img_tags, _, _ = _mask_source(source, raw)
    system_prompt = _build_chunk_system_prompt(
        masked, masked, raw, len(img_tags), False, dicts or {}, None, '', None
    )
    setting = {
        "ai_target": AiTarget.CLAUDE,
        "api_key": api_key,
        "model_name": model_name,
        "system_instruction": system_prompt,
        "temperature": temperature,
        "top_p": 0.8,
        "safety_settings": None,
        "thinking_budget": thinking_budget,
        "concurrency": 1,
        "session_id": None,
        "source_text": masked
    }
    return f'번역:\n{masked}', setting


def finalize_chunk_response(source, raw, text):
    masked, img_tags, has_ruby, expected_delimiter_count = _mask_source(source, raw)
    expected_img_count = len(img_tags)

    res_text = (text or '').strip()
    if not res_text:
        return False, '', '빈 응답'
    res_text = res_text.replace('「', '“').replace('」', '”').replace('｢', '“').replace('｣', '”')
    check_text = res_text

    if expected_img_count > 0:
        actual_img_count = res_text.count(IMG_PLACEHOLDER)
        if actual_img_count != expected_img_count:
            return False, '', f"'-+++-' 이미지 태그 개수 불일치 (기대: {expected_img_count}, 결과: {actual_img_count})"

    if not raw and '+---+' in masked:
        actual_delimiter_count = res_text.count('+---+')
        if actual_delimiter_count != expected_delimiter_count:
            return False, '', f"'+---+' 개수 불일치 (기대: {expected_delimiter_count}, 결과: {actual_delimiter_count})"

    if raw and '====' in masked:
        actual_delimiter_count = len(re.findall(r'^={4,}$', res_text, re.MULTILINE))
        if actual_delimiter_count != expected_delimiter_count:
            return False, '', f"'====...' 라인 개수 불일치 (기대: {expected_delimiter_count}, 결과: {actual_delimiter_count})"

    if not raw:
        line_reason = check_line_count(masked, check_text)
        if line_reason:
            return False, '', line_reason

    success, jp_ratio, ko_ratio, min_ko_ratio, max_jp_ratio, line_ratio = validate_translation_ratios(
        masked, check_text, raw
    )
    if not success:
        reason = (
            f'번역 조건 미달 (한글: {ko_ratio:.2f}% [기준 {min_ko_ratio}%], '
            f'일어: {jp_ratio:.2f}% [기준 <{max_jp_ratio}%]'
        )
        if raw:
            reason += f', 줄바꿈 보존율: {line_ratio:.2f}%'
        return False, '', reason + ')'

    if expected_img_count > 0:
        res_text = restore_img_placeholders(res_text, img_tags)
    if has_ruby or ('<rp>' in res_text and '<rt>' in res_text and '</ruby>' in res_text):
        res_text = trans_format_to_ruby(res_text)
    return True, res_text, ''


def _manifest_dir():
    return os.path.join(down.downin.base_data.OUTFOLDER, 'trs', 'batch')


def _norm_path(path):
    return os.path.normcase(os.path.abspath(path)) if path else ''


def _save_manifest(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _try_save_manifest(path, data, log_callback, check_i):
    if not path:
        return
    try:
        _save_manifest(path, data)
    except Exception as e:
        _log(log_callback, check_i, f'경고: 배치 기록 저장 실패: {e}')


def _manifest_kind(data):
    return data.get('kind') or 'translation'


def _estimate_has_effort(data):
    settings = data.get('settings') if isinstance(data.get('settings'), dict) else {}
    if build_effort(settings.get('thinking_budget')) is not None:
        return True
    return _manifest_kind(data) == 'translation' and needs_translation_assist(data.get('model') or '')


def _ensure_rounds(data):
    rounds = data.get('rounds')
    if isinstance(rounds, list) and rounds and all(isinstance(r, dict) for r in rounds):
        for i, r in enumerate(rounds, 1):
            r.setdefault('round', i)
            if not isinstance(r.get('cids'), list):
                r['cids'] = []
        return data

    status = data.get('status')
    applied = data.get('applied') if isinstance(data.get('applied'), dict) else {}
    rejected = applied.get('rejected') if isinstance(applied.get('rejected'), dict) else {}
    usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
    ok = int(applied.get('ok', 0) or 0)
    skipped = int(applied.get('skipped_existing', 0) or 0)
    if status in ('submitted', 'ended'):
        round_status = status
    elif status in ('applied', 'finished') or ok or skipped or rejected:
        round_status = 'applied'
    else:
        round_status = 'submitted'
    data['rounds'] = [{
        "round": 1,
        "batch_id": data.get('batch_id'),
        "status": round_status,
        "cids": list(data.get('chunks') or {}),
        "created_at": data.get('created_at'),
        "no_effort": False,
        "has_effort": _estimate_has_effort(data),
        "is_retry": False,
        "applied": {"ok": ok, "skipped_existing": skipped, "rejected": dict(rejected)},
        "processed": ok + skipped,
        "usage": {
            "input_tokens": int(usage.get('input_tokens', 0) or 0),
            "output_tokens": int(usage.get('output_tokens', 0) or 0),
        },
    }]
    return data


def _load_manifest(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get('chunks'), dict):
        raise ValueError('배치 기록 형식이 올바르지 않습니다.')
    return _ensure_rounds(data)


def _parse_created(value):
    try:
        created = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if created.tzinfo is not None:
        created = created.astimezone().replace(tzinfo=None)
    return created


def _current_round_no(data):
    rounds = data.get('rounds') or []
    try:
        return int(rounds[-1].get('round') or len(rounds)) if rounds else 1
    except (TypeError, ValueError, AttributeError):
        return len(rounds) or 1


def _recompute_totals(manifest):
    ok = skipped = 0
    usage = {"input_tokens": 0, "output_tokens": 0}
    rejected = {}
    for r in manifest.get('rounds') or []:
        a = r.get('applied') if isinstance(r.get('applied'), dict) else {}
        ok += int(a.get('ok', 0) or 0)
        skipped += int(a.get('skipped_existing', 0) or 0)
        u = r.get('usage') if isinstance(r.get('usage'), dict) else {}
        usage['input_tokens'] += int(u.get('input_tokens', 0) or 0)
        usage['output_tokens'] += int(u.get('output_tokens', 0) or 0)
        if r.get('status') != 'applied':
            continue
        rr = a.get('rejected') if isinstance(a.get('rejected'), dict) else {}
        for cid in r.get('cids') or []:
            if cid in rr:
                rejected[cid] = rr[cid]
            else:
                rejected.pop(cid, None)
        nxt = r.get('next') if isinstance(r.get('next'), dict) else {}
        for cid in nxt.get('resolved') or []:
            rejected.pop(cid, None)
    manifest['applied'] = {"ok": ok, "skipped_existing": skipped, "rejected": rejected}
    manifest['usage'] = usage


def _all_chunks_backed_up(data):
    ai_dir = data.get('ai_dir')
    chunks = data.get('chunks') or {}
    if not ai_dir or not chunks:
        return False
    for info in chunks.values():
        if not os.path.isfile(os.path.join(ai_dir, f"{int(info['idx'])}.txt")):
            return False
    return True


def _results_expired(data, now=None):
    created = _parse_created(data.get('created_at'))
    if _manifest_kind(data) == 'translation':
        rounds = data.get('rounds')
        if isinstance(rounds, list) and rounds and isinstance(rounds[-1], dict):
            created = _parse_created(rounds[-1].get('created_at')) or created
    if created is None:
        return False
    return (now or datetime.now()) - created >= timedelta(days=RESULT_RETENTION_DAYS)


def find_pending_manifest(source_path: str, max_chars: int) -> Optional[dict]:
    target = _norm_path(source_path)
    if not target:
        return None
    try:
        want_chars = int(max_chars)
    except (TypeError, ValueError):
        return None
    folder = _manifest_dir()
    try:
        names = [n for n in os.listdir(folder) if n.endswith('.json')]
    except OSError:
        return None

    now = datetime.now()
    best = None
    best_created = None
    for name in names:
        path = os.path.join(folder, name)
        try:
            data = _load_manifest(path)
            if _manifest_kind(data) != 'translation':
                continue
            if _norm_path(data.get('source_path')) != target:
                continue
            if int(data.get('max_chars')) != want_chars:
                continue
            if data.get('status') in ('applied', 'retry_pending') and _all_chunks_backed_up(data):
                data['status'] = 'finished'
                try:
                    _save_manifest(path, data)
                except Exception:
                    pass
                continue
            if data.get('status') in _TERMINAL_STATUSES:
                continue
            created = _parse_created(data.get('created_at'))
            if created is None or _results_expired(data, now):
                continue
        except Exception:
            continue
        if best_created is None or created > best_created:
            best_created = created
            best = {
                "path": path,
                "status": data.get('status'),
                "created_at": data.get('created_at'),
                "batch_id": data.get('batch_id'),
                "model": data.get('model'),
                "chunk_count": len(data.get('chunks') or {}),
                "title": data.get('title'),
                "round": _current_round_no(data),
            }
    return best


def _emit_chunk_event(chunk_callback, event):
    if not chunk_callback:
        return
    try:
        chunk_callback(event)
    except Exception:
        pass


def _split_novel_chunks(novel, max_chars):
    return repair_chunk_boundaries(split_text_by_lines(novel.body, max_chars=max_chars), raw=novel.raw)


def _build_retry_config(model_name, rpm, temperature, br_start, isno_x, thinking_budget, raw, dicts):
    def pick(value, default):
        v = _first(value)
        return default if v is None else v

    return {
        'model_name': model_name,
        'rpm': pick(rpm, 15),
        'temperature': pick(temperature, 0.1),
        'br_start': pick(br_start, 0),
        'isno_x': pick(isno_x, False),
        'thinking_budget': pick(thinking_budget, '기본값'),
        'ai_target': int(AiTarget.CLAUDE),
        'raw': bool(raw),
        'dicts': dicts or {},
    }


def _emit_batch_init(chunk_callback, session_id, title, ai_dir, json_path, retry_config, states):
    _emit_chunk_event(chunk_callback, {
        'type': 'init',
        'session_id': session_id,
        'kind': '번역',
        'title': title,
        'ai_dir': ai_dir,
        'json_path': json_path,
        'retry_config': retry_config,
        'chunks': states,
    })


def _waiting_cids(manifest):
    rounds = manifest.get('rounds') or []
    if not rounds:
        return list(manifest.get('chunks') or {})
    last = rounds[-1]
    status = manifest.get('status')
    if status == 'retry_pending':
        nxt = last.get('next') if isinstance(last.get('next'), dict) else {}
        return list(nxt.get('cids') or [])
    if status in ('submitted', 'ended'):
        return list(last.get('cids') or [])
    return []


def _resume_chunk_states(manifest, chunks, ai_dir):
    manifest_chunks = manifest.get('chunks') or {}
    in_batch = set()
    for cid in _waiting_cids(manifest):
        try:
            in_batch.add(int(manifest_chunks[cid]['idx']))
        except (KeyError, TypeError, ValueError):
            continue
    states = []
    for idx, chunk in enumerate(chunks, 1):
        if idx in in_batch:
            states.append({'idx': idx, 'source': chunk, 'status': '배치 대기', 'result': ''})
            continue
        saved = read_chunk_file(ai_dir, idx)
        if saved:
            states.append({'idx': idx, 'source': chunk, 'status': '완료', 'result': saved})
        else:
            states.append({'idx': idx, 'source': chunk, 'status': '대기중', 'result': ''})
    return states


def _ordered_candidate_keys(key_fp):
    keys = []
    for k in config.get_target_keys(AiTarget.CLAUDE):
        if k and k not in keys:
            keys.append(k)
    ordered = [k for k in keys if _key_fp(k) == key_fp] + [k for k in keys if _key_fp(k) != key_fp]
    if key_fp == '':
        ordered.append('')
    return ordered


def _initial_key(key_fp):
    active = config.get_active_key(AiTarget.CLAUDE) or ''
    if _key_fp(active) == key_fp:
        return active
    for k in config.get_target_keys(AiTarget.CLAUDE):
        if k and _key_fp(k) == key_fp:
            return k
    return active


def _find_working_key(model, batch_id, key_fp, failed_key):
    for k in _ordered_candidate_keys(key_fp):
        if k == failed_key:
            continue
        try:
            return k, model.retrieve_batch(batch_id, k)
        except Exception as e:
            if _is_access_error(e):
                continue
            raise
    return None, None


def _counts_message(counts):
    msg = (
        f"배치 대기: 처리 중 {counts.get('processing', 0)} / 완료 {counts.get('succeeded', 0)}"
        f" / 오류 {counts.get('errored', 0)}"
    )
    if counts.get('canceled'):
        msg += f" / 취소 {counts['canceled']}"
    if counts.get('expired'):
        msg += f" / 만료 {counts['expired']}"
    return msg


_STOP_WAIT_MSG = ('배치 대기를 멈췄습니다. 배치는 서버에서 계속 처리됩니다. '
                  '같은 파일로 다시 시작하면 이어서 기다립니다.')
_STOP_DOWNLOAD_MSG = ('배치 결과 받기를 멈췄습니다. 결과는 서버에 남아 있으니 '
                      '같은 파일로 다시 시작하면 이어서 받습니다.')
_STOP_BEFORE_ROUND_MSG = ('배치 대기를 멈췄습니다. 다음 회차는 아직 제출하지 않았습니다. '
                          '같은 파일로 다시 시작하면 이어서 제출합니다.')
_STOP_PREPARE_MSG = '배치 제출 준비를 멈췄습니다. 아무것도 제출하지 않았습니다.'


def _wait_for_batch(model, manifest, mpath, key, check, check_i, progress_callback, log_callback):
    batch_id = manifest['batch_id']
    key_fp = manifest.get('key_fp', '')
    rounds = manifest.get('rounds') or []
    request_count = len(rounds[-1].get('cids') or []) if rounds else len(manifest.get('chunks') or {})
    last_counts = None
    logged_errors = set()

    while True:
        if _is_stopped(check, check_i):
            return 'stopped', key

        info = None
        try:
            info = model.retrieve_batch(batch_id, key)
        except Exception as e:
            if _is_access_error(e):
                new_key, info = _find_working_key(model, batch_id, key_fp, key)
                if new_key is None:
                    raise _BatchFailed(
                        f'배치 결과를 조회할 수 없습니다({type(e).__name__}). 배치 결과는 제출에 쓴 키의 '
                        f"워크스페이스 키로만 받을 수 있습니다. 그 키를 등록한 뒤 같은 파일로 다시 시작하면 이어 받습니다.")
                key = new_key
            elif _is_transient_error(e):
                name = type(e).__name__
                if name not in logged_errors:
                    logged_errors.add(name)
                    _log(log_callback, check_i, f'배치 상태 확인 실패({name}): {e} → 계속 확인합니다.')
            else:
                raise

        if info:
            counts = info.get('counts') or {}
            if counts != last_counts:
                last_counts = dict(counts)
                done = sum(int(counts.get(k, 0) or 0) for k in ('succeeded', 'errored', 'canceled', 'expired'))
                total = done + int(counts.get('processing', 0) or 0) or request_count
                msg = _counts_message(counts)
                if progress_callback:
                    if not (check_i and check_i()):
                        progress_callback(done, total, msg)
                else:
                    _log(log_callback, check_i, msg)
            if info.get('status') == 'ended':
                if rounds:
                    rounds[-1]['status'] = 'ended'
                manifest['status'] = 'ended'
                _try_save_manifest(mpath, manifest, log_callback, check_i)
                return 'ended', key

        if _sleep_with_stop(POLL_SECONDS, check, check_i):
            return 'stopped', key


def _resolve_result_key(model, manifest, key):
    batch_id = manifest['batch_id']
    try:
        model.retrieve_batch(batch_id, key)
        return key
    except Exception as e:
        if not _is_access_error(e):
            return key
        try:
            new_key, _ = _find_working_key(model, batch_id, manifest.get('key_fp', ''), key)
        except Exception:
            return key
        if new_key is None:
            raise _BatchFailed(
                f'배치 결과를 조회할 수 없습니다({type(e).__name__}). 배치 결과는 제출에 쓴 키의 '
                f"워크스페이스 키로만 받을 수 있습니다. 그 키를 등록한 뒤 같은 파일로 다시 시작하면 이어 받습니다.")
        return new_key


def _is_stream_error(err):
    # 결과 스트림을 읽다 끊기면 SDK가 감싸지 않은 httpx(이 SDK는 httpx2) 오류가 그대로 올라온다.
    # 모듈 이름이 달라도 잡도록 클래스 이름으로 본다.
    for cls in type(err).__mro__:
        if cls.__name__ in ('TransportError', 'StreamError') and str(cls.__module__).startswith('httpx'):
            return True
    return False


def _download_results(model, batch_id, key, check, check_i, log_callback, attempts=5):
    for attempt in range(1, attempts + 1):
        items = []
        try:
            for item in model.iter_batch_results(batch_id, key):
                if _is_stopped(check, check_i):
                    raise _BatchStopped(_STOP_DOWNLOAD_MSG)
                items.append(item)
            return items
        except (_BatchStopped, ForceStopException):
            raise
        except Exception as e:
            if not (_is_transient_error(e) or _is_stream_error(e)) or attempt >= attempts:
                raise
            _log(log_callback, check_i, f'배치 결과 받기 실패({type(e).__name__}): {e} → 다시 받습니다. ({attempt}/{attempts})')
            if _sleep_with_stop(min(POLL_SECONDS, 10), check, check_i):
                raise _BatchStopped(_STOP_DOWNLOAD_MSG)
    return []


def _reason_kind(reason):
    return re.split(r' \(|: ', reason, maxsplit=1)[0]


def _breakdown_text(reasons):
    breakdown = {}
    for reason in reasons:
        k = _reason_kind(reason)
        breakdown[k] = breakdown.get(k, 0) + 1
    return ', '.join(f'{k} {v}' for k, v in sorted(breakdown.items(), key=lambda kv: -kv[1]))


def _chunk_list_text(idxs, limit=3):
    idxs = sorted(idxs)
    text = '청크 ' + ', '.join(str(i) for i in idxs[:limit])
    if len(idxs) > limit:
        text += f' 외 {len(idxs) - limit}개'
    return text


def _backup_state(ai_dir, idx, source, json_originals):
    txt_path = os.path.join(ai_dir, f'{idx}.txt')
    src_path = os.path.join(ai_dir, f'{idx}.src')
    if os.path.exists(txt_path) and os.path.exists(src_path):
        try:
            with open(src_path, 'r', encoding='utf-8') as f:
                saved_digest = f.read().strip()
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception:
            saved_digest, text = None, ''
        if text and not text.startswith('[번역 실패') and saved_digest and saved_digest != chunk_source_digest(source):
            return True
    try:
        saved_text, _ = check_cached_chunk(ai_dir, idx, source, json_originals)
    except Exception:
        saved_text = None
    return bool(saved_text)


def _output_paths(manifest):
    max_chars = int(manifest['max_chars'])
    out, safe, ai_dir = prepare_output_paths(manifest['title'], max_chars)
    json_path = os.path.join(out, 'trs', f'save_{safe} _ {max_chars}.json')
    return ai_dir, json_path


def _apply_results(model, manifest, key, check, check_i, log_callback):
    rnd = manifest['rounds'][-1]
    raw = bool(manifest.get('raw'))
    ai_dir, json_path = _output_paths(manifest)
    json_originals = load_json_originals(json_path)
    chunks = manifest.get('chunks') or {}
    cids = [c for c in (rnd.get('cids') or []) if isinstance(chunks.get(c), dict)]
    cid_set = set(cids)
    has_effort = bool(rnd.get('has_effort'))
    no_effort = bool(rnd.get('no_effort'))

    _log(log_callback, check_i, '배치 결과를 받는 중...')
    results = _download_results(model, rnd['batch_id'], key, check, check_i, log_callback)

    ok_count = 0
    skipped_existing = 0
    processed = 0
    unknown = 0
    rejected = {}
    cats = {}
    details = {}
    seen = set()
    applied_texts = {}
    existing_cids = set()
    usage = {"input_tokens": 0, "output_tokens": 0}

    for r in results:
        _is_stopped(None, check_i)
        u = r.get('usage') or {}
        usage['input_tokens'] += int(u.get('input_tokens', 0) or 0)
        usage['output_tokens'] += int(u.get('output_tokens', 0) or 0)

        cid = r.get('custom_id')
        if cid not in cid_set or cid in seen:
            unknown += 1
            continue
        seen.add(cid)
        info = chunks[cid]
        idx = int(info['idx'])
        source = info.get('source') or ''
        kind = r.get('kind')
        if kind in _PROCESSED_KINDS:
            processed += 1

        if _backup_state(ai_dir, idx, source, json_originals):
            skipped_existing += 1
            existing_cids.add(cid)
            continue

        if kind == 'ok':
            ok, final_text, reason = finalize_chunk_response(source, raw, r.get('text') or '')
            if not ok:
                rejected[cid] = reason
                cats[cid] = 'retry'
                continue
            try:
                with open(os.path.join(ai_dir, f'{idx}.txt'), 'w', encoding='utf-8') as f:
                    f.write(final_text)
                write_chunk_source(ai_dir, idx, source)
                ok_count += 1
                applied_texts[cid] = final_text
            except Exception as e:
                rejected[cid] = f'파일 저장 실패: {e}'
                cats[cid] = 'realtime'
        else:
            detail = str(r.get('detail') or '').strip()
            rejected[cid] = f'{kind}: {detail}' if detail else str(kind)
            details[cid] = detail or str(kind)
            cats[cid] = classify_batch_failure(kind, detail, has_effort, no_effort)

    for cid in cids:
        if cid in seen:
            continue
        info = chunks[cid]
        if _backup_state(ai_dir, int(info['idx']), info.get('source') or '', json_originals):
            skipped_existing += 1
            existing_cids.add(cid)
            continue
        rejected[cid] = '결과 없음'
        cats[cid] = 'retry'

    rnd['status'] = 'applied'
    rnd['applied'] = {"ok": ok_count, "skipped_existing": skipped_existing, "rejected": rejected}
    rnd['processed'] = processed
    rnd['usage'] = usage
    rnd.pop('next', None)
    _recompute_totals(manifest)
    return {
        'ai_dir': ai_dir, 'rejected': rejected, 'cats': cats, 'details': details,
        'applied_texts': applied_texts, 'existing': existing_cids, 'unknown': unknown,
        'ok': ok_count, 'skipped': skipped_existing, 'usage': usage,
    }


def _decide_after_round(manifest, outcome):
    chunks = manifest.get('chunks') or {}
    rounds = manifest.get('rounds') or []
    rnd = rounds[-1]
    cats = outcome['cats']

    def idx_of(cid):
        try:
            return int(chunks[cid]['idx'])
        except (KeyError, TypeError, ValueError):
            return 0

    def of(kind):
        return sorted((c for c, k in cats.items() if k == kind), key=idx_of)

    canceled = of('canceled')
    if canceled:
        reason = (f'배치가 취소되어 배치 번역을 멈췄습니다. '
                  f'(취소된 요청 {len(canceled)}개: {_chunk_list_text([idx_of(c) for c in canceled])})')
        return {'action': 'canceled', 'cids': canceled, 'reason': reason}

    fatal = of('fatal')
    if fatal:
        counts = {}
        for c in fatal:
            d = outcome['details'].get(c) or outcome['rejected'].get(c) or ''
            counts[d] = counts.get(d, 0) + 1
        detail = max(counts.items(), key=lambda kv: kv[1])[0]
        reason = f'요청 오류로 배치 번역을 멈췄습니다: {detail} ({_chunk_list_text([idx_of(c) for c in fatal])})'
        return {'action': 'fatal', 'cids': fatal, 'reason': reason}

    effort = of('effort')
    retry = of('retry')
    if effort:
        return {'action': 'next', 'next': {
            'cids': sorted(effort + retry, key=idx_of), 'no_effort': True, 'is_retry': False}}
    retry_used = sum(1 for r in rounds if r.get('is_retry'))
    if retry and retry_used < MAX_RETRY_ROUNDS:
        return {'action': 'next', 'next': {
            'cids': retry, 'no_effort': bool(rnd.get('no_effort')), 'is_retry': True}}

    remaining = (manifest.get('applied') or {}).get('rejected') or {}
    if remaining:
        total_processed = sum(int(r.get('processed', 0) or 0) for r in rounds)
        if total_processed == 0:
            failed = sorted(remaining, key=idx_of)
            reason = (f'배치에서 처리된 결과가 하나도 없어 배치 번역을 멈췄습니다: '
                      f'{_breakdown_text(remaining[c] for c in failed)} ({_chunk_list_text([idx_of(c) for c in failed])})')
            return {'action': 'failed_all', 'cids': failed, 'reason': reason}
        return {'action': 'realtime'}
    return {'action': 'done'}


_STOP_ACTIONS = ('canceled', 'fatal', 'failed_all')


def _record_round(manifest, mpath, outcome, decision, check_i, log_callback,
                  chunk_callback=None, session_id=None, total_chunks=0):
    rnd = manifest['rounds'][-1]
    n = _current_round_no(manifest)
    chunks = manifest.get('chunks') or {}
    rejected = outcome['rejected']
    action = decision['action']

    if action == 'next':
        rnd['next'] = dict(decision['next'])
        manifest['status'] = 'retry_pending'
        manifest['error'] = ''
    elif action in _STOP_ACTIONS:
        manifest['status'] = 'canceled' if action == 'canceled' else 'failed'
        manifest['error'] = decision['reason']
    else:
        manifest['status'] = 'applied'
        manifest['error'] = ''
    _try_save_manifest(mpath, manifest, log_callback, check_i)

    detail = _breakdown_text(rejected.values())
    usage = outcome['usage']
    _log(log_callback, check_i,
         f'배치 결과 반영({n}회차): 반영 {outcome["ok"]} / 제외 {len(rejected)}'
         f'{f" ({detail})" if detail else ""} / 이미 있음 {outcome["skipped"]}'
         f" / 토큰 입력 {usage['input_tokens']:,} · 출력 {usage['output_tokens']:,}")
    if outcome['unknown']:
        _log(log_callback, check_i, f"배치 기록에 없는 결과 {outcome['unknown']}개는 무시했습니다.")
    if action == 'realtime':
        remaining = len((manifest.get('applied') or {}).get('rejected') or {})
        _log(log_callback, check_i, f'제외된 {remaining}개 청크는 이어지는 실시간 번역에서 다시 보냅니다.')

    next_cids = set(decision['next']['cids']) if action == 'next' else set()
    ai_dir = outcome['ai_dir']
    total = max([int(total_chunks or 0)] + [int(i['idx']) for i in chunks.values() if isinstance(i, dict)])
    for cid in sorted(rnd.get('cids') or [], key=lambda c: int(chunks[c]['idx']) if isinstance(chunks.get(c), dict) else 0):
        info = chunks.get(cid)
        if not isinstance(info, dict):
            continue
        idx = int(info['idx'])
        event = {'type': 'status', 'session_id': session_id, 'idx': idx}
        if cid in rejected:
            if cid in next_cids:
                event.update(status='배치 대기', result='')
                _log(log_callback, check_i, f'[{idx}/{total}] 배치 {n + 1}회차로 다시 보냅니다({rejected[cid]})')
            elif action in _STOP_ACTIONS:
                event.update(status='배치 제외', result='')
                _log(log_callback, check_i, f'[{idx}/{total}] 배치 결과 제외({rejected[cid]})')
            else:
                event.update(status='배치 제외', result='')
                _log(log_callback, check_i,
                     f'[{idx}/{total}] 배치 결과 제외({rejected[cid]}) → 이어지는 실시간 번역에서 다시 보냅니다')
        elif cid in outcome['applied_texts']:
            event.update(status='완료', result=outcome['applied_texts'][cid])
        elif cid in outcome['existing']:
            saved = read_chunk_file(ai_dir, idx)
            if saved is None:
                continue
            event.update(status='완료', result=saved)
        else:
            continue
        _emit_chunk_event(chunk_callback, event)


def _submit_next_round(model, manifest, mpath, key, dicts, check_i, log_callback):
    rounds = manifest['rounds']
    prev = rounds[-1]
    nxt = prev.get('next') if isinstance(prev.get('next'), dict) else None
    if not nxt:
        manifest['status'] = 'applied'
        _try_save_manifest(mpath, manifest, log_callback, check_i)
        return 'empty'
    n = _current_round_no(manifest) + 1
    chunks = manifest.get('chunks') or {}
    settings = manifest.get('settings') if isinstance(manifest.get('settings'), dict) else {}
    model_name = manifest.get('model')
    raw = bool(manifest.get('raw'))
    no_effort = bool(nxt.get('no_effort'))
    ai_dir, json_path = _output_paths(manifest)
    json_originals = load_json_originals(json_path)

    requests = []
    cids = []
    resolved = []
    for cid in nxt.get('cids') or []:
        info = chunks.get(cid)
        if not isinstance(info, dict):
            continue
        idx = int(info['idx'])
        source = info.get('source') or ''
        if _backup_state(ai_dir, idx, source, json_originals):
            resolved.append(cid)
            continue
        prepared = prepare_chunk_request(source, raw, dicts, model_name, settings.get('temperature'),
                                         settings.get('thinking_budget'), key)
        if prepared is None:
            continue
        message, setting = prepared
        if no_effort:
            setting['no_effort'] = True
        requests.append(model.build_batch_request(cid, message, setting))
        cids.append(cid)

    if resolved:
        nxt['resolved'] = resolved
        _recompute_totals(manifest)

    if not requests:
        manifest['status'] = 'applied'
        _try_save_manifest(mpath, manifest, log_callback, check_i)
        _log(log_callback, check_i, f'배치 {n}회차로 다시 보낼 청크가 없습니다(이미 번역됨). 배치 단계를 마칩니다.')
        return 'empty'

    reasons = (prev.get('applied') or {}).get('rejected') or {}
    summary = _breakdown_text(reasons.get(c, '') for c in cids if reasons.get(c))
    if no_effort and not prev.get('no_effort'):
        _log(log_callback, check_i, '모델이 effort 설정을 받지 않아 effort 없이 다시 제출합니다.')
    _log(log_callback, check_i, f'배치 {n}회차: {len(cids)}개 청크를 다시 보냅니다{f" ({summary})" if summary else ""}')

    try:
        batch_id = model.submit_batch(requests, key)
    except Exception as e:
        raise _BatchFailed(f'배치 {n}회차 제출 실패: {e}',
                           ['같은 파일로 다시 시작하면 이 회차의 제출을 다시 시도합니다. '
                            "실시간으로 번역하려면 '배치로 번역'을 끄고 시작하세요."])

    rounds.append({
        "round": n,
        "batch_id": batch_id,
        "status": "submitted",
        "cids": cids,
        "created_at": datetime.now().isoformat(timespec='seconds'),
        "no_effort": no_effort,
        "has_effort": any('output_config' in (r.get('params') or {}) for r in requests),
        "is_retry": bool(nxt.get('is_retry')),
        "applied": {"ok": 0, "skipped_existing": 0, "rejected": {}},
        "processed": 0,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    })
    manifest['batch_id'] = batch_id
    manifest['key_fp'] = _key_fp(key)
    manifest['status'] = 'submitted'
    manifest['error'] = ''
    _try_save_manifest(mpath, manifest, log_callback, check_i)
    _log(log_callback, check_i, f'배치 {n}회차 제출 완료: {batch_id} (요청 {len(cids)}개)')
    return 'submitted'


def _server_cancel(model, manifest):
    batch_id = manifest.get('batch_id')
    key_fp = manifest.get('key_fp', '')
    keys = [_initial_key(key_fp)]
    keys += [k for k in _ordered_candidate_keys(key_fp) if k not in keys]
    info = None
    used_key = None
    last_err = None
    for k in keys:
        try:
            info = model.retrieve_batch(batch_id, k) or {}
            used_key = k
            break
        except Exception as e:
            last_err = e
            if _is_access_error(e):
                continue
            break
    if used_key is None:
        if last_err is None or _is_access_error(last_err):
            return 'failed', '이 배치를 조회할 수 있는 키가 없습니다(제출에 쓴 키의 워크스페이스 키가 필요합니다).'
        return 'failed', f'배치 상태를 확인하지 못했습니다({type(last_err).__name__}: {last_err}).'
    status = info.get('status')
    if status == 'ended':
        return 'ended', None
    if status == 'canceling':
        return 'canceled', None
    try:
        model.cancel_batch(batch_id, used_key)
    except Exception as e:
        return 'failed', f'배치 취소 요청 실패({type(e).__name__}: {e}).'
    return 'canceled', None


def _cancel_for_resubmit(model, path, log_callback, check_i):
    try:
        manifest = _load_manifest(path)
    except Exception as e:
        raise _BatchFailed(f'이전 배치 기록을 읽지 못해 새로 제출하지 않았습니다: {e}')
    status = manifest.get('status')
    batch_id = manifest.get('batch_id')
    if status in _TERMINAL_STATUSES:
        return 'canceled'
    if status not in _SERVER_BATCH_STATUSES or not batch_id:
        manifest['status'] = 'canceled'
        manifest['error'] = '사용자가 취소하고 새로 제출했습니다.'
        _save_manifest(path, manifest)
        _log(log_callback, check_i, f'이전 배치 기록을 취소로 바꿨습니다. ({batch_id})')
        return 'canceled'
    if status == 'ended':
        _log(log_callback, check_i, '이전 배치는 이미 끝나 있어 취소하지 않고 결과를 반영합니다.')
        return 'resume'

    result, err = _server_cancel(model, manifest)
    if result == 'ended':
        _log(log_callback, check_i, '이전 배치는 이미 끝나 있어 취소하지 않고 결과를 반영합니다.')
        return 'resume'
    if result == 'failed':
        raise _BatchFailed(
            f'이전 배치를 취소하지 못해 새로 제출하지 않았습니다: {err}',
            ["같은 파일로 다시 시작해 '이어서 기다리기'를 고르면 그 배치의 결과를 받습니다. "
             "'배치 작업' 창에서 기록을 지우면 새로 제출할 수 있지만 서버 배치는 계속 처리되어 요금이 청구될 수 있습니다."])
    manifest['status'] = 'canceled'
    manifest['error'] = '사용자가 취소하고 새로 제출했습니다.'
    _save_manifest(path, manifest)
    _log(log_callback, check_i, f'이전 배치를 취소했습니다. ({batch_id})')
    return 'canceled'


def _submit_new(model, novel, max_chars, model_name, temperature, thinking_budget, dicts,
                source_path, check, check_i, log_callback, on_submitted=None):
    title = novel.title
    raw = novel.raw
    chunks = _split_novel_chunks(novel, max_chars)
    out, safe, ai_dir = prepare_output_paths(title, max_chars)
    json_path = os.path.join(out, 'trs', f'save_{safe} _ {max_chars}.json')
    json_originals = load_json_originals(json_path)

    config.load_target_pools()
    key = config.get_active_key(AiTarget.CLAUDE) or ''

    requests = []
    manifest_chunks = {}
    cached = 0
    no_api = 0
    states = []
    for idx, chunk in enumerate(chunks, 1):
        if _is_stopped(check, check_i):
            raise _BatchStopped(_STOP_PREPARE_MSG)
        try:
            saved_text, _ = check_cached_chunk(ai_dir, idx, chunk, json_originals)
        except Exception:
            saved_text = None
        if saved_text:
            cached += 1
            states.append({'idx': idx, 'source': chunk, 'status': '완료', 'result': saved_text})
            continue
        prepared = prepare_chunk_request(chunk, raw, dicts, model_name, temperature, thinking_budget, key)
        if prepared is None:
            no_api += 1
            states.append({'idx': idx, 'source': chunk, 'status': '대기중', 'result': ''})
            continue
        message, setting = prepared
        cid = f'c{idx:04d}'
        requests.append(model.build_batch_request(cid, message, setting))
        manifest_chunks[cid] = {"idx": idx, "digest": chunk_source_digest(chunk), "source": chunk}
        states.append({'idx': idx, 'source': chunk, 'status': '배치 대기', 'result': ''})

    _log(log_callback, check_i,
         f'총 {len(chunks)}개 청크 (청크 크기: {max_chars}): 배치 요청 {len(requests)}개, '
         f'저장된 번역 있음 {cached}개, 번역 불필요 {no_api}개')

    if not requests:
        _log(log_callback, check_i, '배치로 보낼 청크가 없습니다. 바로 이어서 번역합니다.')
        return None, None, key

    try:
        batch_id = model.submit_batch(requests, key)
    except Exception as e:
        raise _BatchFailed(f'배치 제출 실패: {e}', ["'배치로 번역'을 끄고 시작하면 실시간으로 번역합니다."])

    run_id = uuid.uuid4().hex[:10]
    created_at = datetime.now().isoformat(timespec='seconds')
    manifest = {
        "version": MANIFEST_VERSION,
        "run_id": run_id,
        "created_at": created_at,
        "status": "submitted",
        "batch_id": batch_id,
        "model": model_name,
        "key_fp": _key_fp(key),
        "source_path": os.path.abspath(source_path) if source_path else '',
        "title": title,
        "max_chars": int(max_chars),
        "raw": bool(raw),
        "ai_dir": ai_dir,
        "json_path": json_path,
        "settings": {
            "thinking_budget": thinking_budget,
            "temperature": temperature,
            "miniprom": state.get("minedown_setting_miniprom", "False") == "True",
            "glossary": bool(dicts),
            "custom_prompt": bool(config.CUSTOM_AI_PROMPT),
        },
        "skipped_at_submit": {"cached": cached, "no_api": no_api},
        "chunks": manifest_chunks,
        "error": "",
        "rounds": [{
            "round": 1,
            "batch_id": batch_id,
            "status": "submitted",
            "cids": list(manifest_chunks),
            "created_at": created_at,
            "no_effort": False,
            "has_effort": any('output_config' in (r.get('params') or {}) for r in requests),
            "is_retry": False,
            "applied": {"ok": 0, "skipped_existing": 0, "rejected": {}},
            "processed": 0,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }],
        "applied": {"ok": 0, "skipped_existing": 0, "rejected": {}},
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    mpath = os.path.join(_manifest_dir(), f'{run_id}.json')
    try:
        _save_manifest(mpath, manifest)
    except Exception as e:
        _log(log_callback, check_i, f'경고: 배치 기록 저장 실패: {e} (배치 ID: {batch_id})')

    _log(log_callback, check_i,
         f'배치 제출 완료: {batch_id} (요청 {len(requests)}개, 건너뜀 {cached + no_api}개). '
         f'결과는 보통 몇 분에서 1시간 안에 나오고, 최대 24시간 걸릴 수 있습니다.')
    if on_submitted:
        on_submitted(manifest, ai_dir, json_path, states)
    return manifest, mpath, key


def _settings_change_notes(manifest, model_name, thinking_budget, dicts):
    settings = manifest.get('settings') if isinstance(manifest.get('settings'), dict) else {}
    notes = []
    old_model = manifest.get('model')
    old_thinking = settings.get('thinking_budget')
    diffs = []
    if old_model and old_model != model_name:
        diffs.append(f"모델 {old_model}(지금 {model_name})")
    if 'thinking_budget' in settings and str(old_thinking) != str(thinking_budget):
        diffs.append(f"추론 {old_thinking}(지금 {thinking_budget})")
    if diffs:
        notes.append(f"이전 배치는 {', '.join(diffs)}로 제출되었습니다. "
                     f"배치 결과와 재시도 회차는 그 설정을 따르고, 이어지는 실시간 번역은 지금 설정을 씁니다.")

    def onoff(v):
        return '사용' if v else '사용 안 함'

    diffs = []
    if 'glossary' in settings and bool(settings.get('glossary')) != bool(dicts):
        diffs.append(f"용어집 {onoff(settings.get('glossary'))}(지금 {onoff(dicts)})")
    if 'custom_prompt' in settings and bool(settings.get('custom_prompt')) != bool(config.CUSTOM_AI_PROMPT):
        diffs.append(f"사용자 프롬프트 {onoff(settings.get('custom_prompt'))}(지금 {onoff(config.CUSTOM_AI_PROMPT)})")
    if diffs:
        notes.append(f"이전 배치는 {', '.join(diffs)}로 제출되었습니다. 이미 받은 배치 결과는 그 설정으로 번역된 것이고, "
                     f"재시도 회차와 이어지는 실시간 번역은 지금 설정을 씁니다.")
    return notes


def BatchTransAi_All(
    txt,
    max_chars=5000,
    model_name='claude-sonnet-5-5',
    rpm=15,
    temperature=0.1,
    max_concurrent=4,
    progress_callback=None,
    log_callback=None,
    dicts={},
    check=None,
    check_i=None,
    br_start=0,
    isno_x=False,
    thinking_budget=None,
    ai_target=None,
    session_id=None,
    chunk_callback=None,
    source_path='',
    resume_manifest_path=None,
    cancel_manifest_path=None,
    error_holder=None
):
    def fail(message, hints=()):
        _log(log_callback, check_i, message)
        for h in hints:
            _log(log_callback, check_i, h)
        if error_holder is not None:
            error_holder['message'] = message
        return ''

    try:
        reason = batch_unsupported_reason(model_name, ai_target, br_start, False, False)
        if reason:
            return fail(f'배치 번역을 쓸 수 없습니다: {reason}')

        from .novel_translator import _missing_key_targets
        missing = _missing_key_targets([AiTarget.CLAUDE])
        if missing:
            return fail(f'에러: API 키가 설정되지 않았습니다. ({", ".join(missing)})')

        models = _parse_model_names(model_name)
        batch_model_name = models[0] if models else 'claude-sonnet-5-5'
        batch_temperature = _first(temperature)
        batch_thinking = _first(thinking_budget)

        novel = _resolve_novel_input(txt)
        model = _get_claude_model()
        manifest = None
        mpath = None
        key = ''
        ctx = {'sid': session_id, 'total': 0}
        retry_config = _build_retry_config(
            batch_model_name, rpm, temperature, br_start, isno_x, thinking_budget, novel.raw, dicts
        )

        def show_batch_board(mf, ai_dir, json_path, states):
            ctx['total'] = len(states)
            if chunk_callback:
                ctx['sid'] = session_id or f"batch_{mf.get('run_id') or uuid.uuid4().hex[:10]}"
                _emit_batch_init(chunk_callback, ctx['sid'], novel.title, ai_dir, json_path, retry_config, states)

        resume_path = resume_manifest_path
        if cancel_manifest_path and not resume_path:
            config.load_target_pools()
            if _cancel_for_resubmit(model, cancel_manifest_path, log_callback, check_i) == 'resume':
                resume_path = cancel_manifest_path

        if resume_path:
            try:
                manifest = _load_manifest(resume_path)
            except Exception as e:
                return fail(f'배치 기록을 읽지 못했습니다: {e}')
            mpath = resume_path
            if _manifest_kind(manifest) != 'translation':
                return fail('번역 배치 기록이 아니라 이어서 받을 수 없습니다.')
            try:
                same_chars = int(manifest.get('max_chars')) == int(max_chars)
            except (TypeError, ValueError):
                same_chars = False
            if manifest.get('title') != novel.title or not same_chars:
                return fail(
                    f"배치 기록의 제목·청크 크기('{manifest.get('title')}', {manifest.get('max_chars')})가 "
                    f"지금 파일('{novel.title}', {max_chars})과 달라 이어서 받을 수 없습니다. "
                    f"배치를 취소하고 새로 제출하거나 '배치로 번역'을 끄고 실시간으로 번역하세요.")
            if manifest.get('status') in ('canceled', 'failed'):
                return fail(f"이미 끝난 배치 기록이라 이어서 받을 수 없습니다(상태: {manifest.get('status')}). "
                            f"같은 파일로 새로 시작하면 저장된 청크는 건너뛰고 나머지만 새 배치로 제출합니다.")
            manifest['version'] = MANIFEST_VERSION
            config.load_target_pools()
            key = _initial_key(manifest.get('key_fp', ''))
            _log(log_callback, check_i,
                 f"이전 배치를 이어서 받습니다: {manifest.get('batch_id')} "
                 f"({_current_round_no(manifest)}회차, 상태: {manifest.get('status')}, "
                 f"요청 {len(manifest.get('chunks') or {})}개, 제출: {manifest.get('created_at')})")
            for note in _settings_change_notes(manifest, batch_model_name, batch_thinking, dicts):
                _log(log_callback, check_i, note)
            if manifest.get('status') not in ('applied', 'finished'):
                out, safe, ai_dir = prepare_output_paths(novel.title, max_chars)
                resume_json_path = os.path.join(out, 'trs', f'save_{safe} _ {max_chars}.json')
                if not manifest.get('run_id'):
                    manifest['run_id'] = os.path.splitext(os.path.basename(mpath))[0]
                show_batch_board(
                    manifest, ai_dir, resume_json_path,
                    _resume_chunk_states(manifest, _split_novel_chunks(novel, max_chars), ai_dir)
                )
        else:
            _log(log_callback, check_i,
                 f"배치 번역 시작: 제목 '{novel.title}', 청크 크기: {max_chars}, 모델: {batch_model_name}, 추론: {batch_thinking}")
            manifest, mpath, key = _submit_new(
                model, novel, max_chars, batch_model_name, batch_temperature, batch_thinking,
                dicts, source_path, check, check_i, log_callback, on_submitted=show_batch_board
            )

        while manifest is not None:
            status = manifest.get('status')
            if status in ('applied', 'finished'):
                break
            if status == 'retry_pending':
                if _is_stopped(check, check_i):
                    raise _BatchStopped(_STOP_BEFORE_ROUND_MSG)
                _submit_next_round(model, manifest, mpath, key, dicts, check_i, log_callback)
                continue
            if status != 'ended':
                result, key = _wait_for_batch(
                    model, manifest, mpath, key, check, check_i, progress_callback, log_callback
                )
                if result == 'stopped':
                    raise _BatchStopped(_STOP_WAIT_MSG)
            else:
                key = _resolve_result_key(model, manifest, key)
            outcome = _apply_results(model, manifest, key, check, check_i, log_callback)
            decision = _decide_after_round(manifest, outcome)
            _record_round(
                manifest, mpath, outcome, decision, check_i, log_callback,
                chunk_callback=chunk_callback, session_id=ctx['sid'], total_chunks=ctx['total']
            )
            if decision['action'] in _STOP_ACTIONS:
                if decision['action'] == 'canceled':
                    hint = ('다시 시작하면 저장된 청크는 건너뛰고 나머지만 새 배치로 제출합니다. '
                            "실시간으로 번역하려면 '배치로 번역'을 끄고 시작하세요.")
                else:
                    hint = ('설정을 고친 뒤 다시 시작하면 저장된 청크는 건너뛰고 나머지만 새 배치로 제출합니다. '
                            "실시간으로 번역하려면 '배치로 번역'을 끄고 시작하세요.")
                return fail(decision['reason'], [hint])

        if _is_stopped(check, check_i):
            return ''

        _log(log_callback, check_i, '남은 청크를 실시간으로 이어서 번역합니다.')
        result_path = TransAi_All(
            txt,
            max_chars=max_chars,
            model_name=model_name,
            rpm=rpm,
            temperature=temperature,
            max_concurrent=max_concurrent,
            progress_callback=progress_callback,
            log_callback=log_callback,
            dicts=dicts,
            check=check,
            check_i=check_i,
            br_start=br_start,
            isno_x=isno_x,
            thinking_budget=thinking_budget,
            ai_target=ai_target,
            session_id=ctx['sid'],
            chunk_callback=chunk_callback
        )
        if result_path and manifest is not None and mpath:
            manifest['status'] = 'finished'
            _try_save_manifest(mpath, manifest, log_callback, check_i)
        return result_path

    except _BatchStopped as e:
        _log(log_callback, check_i, str(e))
        return ''
    except _BatchFailed as e:
        return fail(e.message, e.hints)
    except (ForceStopException, asyncio.CancelledError):
        if log_callback:
            log_callback('번역이 강제로 종료 되었습니다.')
        return ''
    except Exception as e:
        return fail(f'배치 번역 오류 발생: {e}')


def _round_entries(data):
    out = []
    for r in data.get('rounds') or []:
        a = r.get('applied') if isinstance(r.get('applied'), dict) else {}
        rej = a.get('rejected') if isinstance(a.get('rejected'), dict) else {}
        u = r.get('usage') if isinstance(r.get('usage'), dict) else {}
        out.append({
            "round": int(r.get('round') or len(out) + 1),
            "batch_id": r.get('batch_id'),
            "status": r.get('status'),
            "count": len(r.get('cids') or []),
            "created_at": r.get('created_at'),
            "no_effort": bool(r.get('no_effort')),
            "is_retry": bool(r.get('is_retry')),
            "applied_ok": int(a.get('ok', 0) or 0),
            "skipped_existing": int(a.get('skipped_existing', 0) or 0),
            "rejected": {str(k): str(v) for k, v in rej.items()},
            "input_tokens": int(u.get('input_tokens', 0) or 0),
            "output_tokens": int(u.get('output_tokens', 0) or 0),
        })
    return out


def list_manifests() -> list:
    folder = _manifest_dir()
    try:
        names = [n for n in os.listdir(folder) if n.endswith('.json')]
    except OSError:
        return []

    now = datetime.now()
    entries = []
    for name in names:
        path = os.path.join(folder, name)
        try:
            data = _load_manifest(path)
            created = _parse_created(data.get('created_at'))
            applied = data.get('applied') if isinstance(data.get('applied'), dict) else {}
            rejected = applied.get('rejected') if isinstance(applied.get('rejected'), dict) else {}
            usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
            kind = _manifest_kind(data)
            item = {
                "path": path,
                "kind": kind,
                "run_id": data.get('run_id') or os.path.splitext(name)[0],
                "status": data.get('status'),
                "created_at": data.get('created_at'),
                "batch_id": data.get('batch_id'),
                "model": data.get('model'),
                "title": data.get('title'),
                "source_path": data.get('source_path'),
                "max_chars": data.get('max_chars'),
                "chunk_count": len(data.get('chunks') or {}),
                "applied_ok": int(applied.get('ok', 0) or 0),
                "rejected_count": len(rejected),
                "skipped_existing": int(applied.get('skipped_existing', 0) or 0),
                "input_tokens": int(usage.get('input_tokens', 0) or 0),
                "output_tokens": int(usage.get('output_tokens', 0) or 0),
                "rejected": {str(k): str(v) for k, v in rejected.items()},
                "results_expired": _results_expired(data, now),
                "round": _current_round_no(data),
                "rounds": _round_entries(data),
                "error": str(data.get('error') or ''),
            }
            if kind == 'glossary':
                item["paserent"] = data.get('paserent')
                item["chunk_size"] = data.get('chunk_size')
        except Exception:
            continue
        entries.append((created or datetime.min, item))
    entries.sort(key=lambda e: e[0], reverse=True)
    return [item for _, item in entries]


def fetch_manifest_server_status(path) -> dict:
    try:
        manifest = _load_manifest(path)
    except Exception:
        return {"ok": False, "error": "배치 기록을 읽지 못했습니다."}
    batch_id = manifest.get('batch_id')
    if not batch_id:
        return {"ok": False, "error": "배치 ID가 없는 기록입니다."}

    try:
        config.load_target_pools()
        model = _get_claude_model()
        keys = _ordered_candidate_keys(manifest.get('key_fp', ''))
    except Exception as e:
        return {"ok": False, "error": f"Claude 설정을 불러오지 못했습니다({type(e).__name__})."}
    if not keys:
        return {"ok": False, "error": "사용할 수 있는 Claude 키가 없습니다. 제출에 쓴 키를 등록하세요."}

    for k in keys:
        try:
            info = model.retrieve_batch(batch_id, k)
        except Exception as e:
            if _is_access_error(e):
                continue
            if _is_transient_error(e):
                return {"ok": False, "error": f"일시적인 오류로 상태를 확인하지 못했습니다({type(e).__name__}). 잠시 뒤 다시 시도하세요."}
            return {"ok": False, "error": f"상태를 확인하지 못했습니다({type(e).__name__})."}
        info = info or {}
        return {"ok": True, "status": info.get('status'), "counts": dict(info.get('counts') or {})}
    return {"ok": False, "error": "이 배치를 조회할 수 있는 키가 없습니다. 제출에 쓴 키의 워크스페이스 키가 필요합니다."}


def cancel_manifest(path) -> str:
    try:
        manifest = _load_manifest(path)
    except Exception:
        return "배치 기록을 읽지 못해 취소하지 못했습니다."
    status = manifest.get('status')
    if status == 'canceled':
        return "이미 취소된 배치입니다."
    if status in ('applied', 'finished'):
        return "이미 결과를 반영한 배치라 취소할 수 없습니다."
    if status == 'failed':
        return "이미 실패로 끝난 배치입니다."

    if _manifest_kind(manifest) == 'glossary':
        ended_msg = ("이미 끝난 배치라 취소할 수 없습니다. "
                     "이 작품의 용어집 창에서 'AI 용어집 추가'를 누르면 결과를 이어서 받습니다.")
    else:
        ended_msg = "이미 끝난 배치라 취소할 수 없습니다. 같은 파일로 번역을 시작하면 결과를 이어서 받습니다."

    if status == 'retry_pending' or not manifest.get('batch_id'):
        try:
            manifest['status'] = 'canceled'
            manifest['error'] = '사용자가 취소했습니다.'
            _save_manifest(path, manifest)
        except Exception as e:
            return f"기록을 바꾸지 못했습니다({type(e).__name__})."
        return "서버에서 처리 중인 배치가 없어 기록만 취소로 바꿨습니다."
    if status == 'ended':
        return ended_msg

    try:
        config.load_target_pools()
        result, err = _server_cancel(_get_claude_model(), manifest)
    except Exception as e:
        return f"배치를 취소하지 못했습니다({type(e).__name__})."
    if result == 'failed':
        return f"배치를 취소하지 못했습니다: {err} 기록은 바꾸지 않았습니다."
    try:
        if result == 'ended':
            rounds = manifest.get('rounds') or []
            if rounds and rounds[-1].get('status') == 'submitted':
                rounds[-1]['status'] = 'ended'
            manifest['status'] = 'ended'
            _save_manifest(path, manifest)
            return ended_msg
        manifest['status'] = 'canceled'
        manifest['error'] = '사용자가 취소했습니다.'
        _save_manifest(path, manifest)
    except Exception as e:
        return f"서버 배치 상태는 바뀌었지만 기록을 저장하지 못했습니다({type(e).__name__})."
    return "서버 배치를 취소하고 기록을 취소로 바꿨습니다."


def delete_manifest(path) -> None:
    folder = os.path.realpath(_manifest_dir())
    target = os.path.realpath(path) if path else ''
    if (not target or os.path.normcase(os.path.dirname(target)) != os.path.normcase(folder)
            or not target.lower().endswith('.json')):
        raise ValueError('배치 기록 폴더 안의 파일만 지울 수 있습니다.')
    try:
        os.remove(target)
    except FileNotFoundError:
        pass
