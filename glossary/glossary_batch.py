import hashlib
import os
import uuid
from datetime import datetime, timedelta
from typing import Optional

from ai import AiTarget

POLL_SECONDS = 15
_RESULT_DOWNLOAD_ATTEMPTS = 3
MANIFEST_KIND = 'glossary'
_RESUMABLE_STATUSES = ('submitted', 'ended')
MAX_RETRY_ROUNDS = 1
_PROCESSED_KINDS = ('ok', 'empty', 'refusal', 'max_tokens')
_MIN_MANIFEST_VERSION = 2
_RESUME_HINT = "'AI 용어집 추가'를 다시 누르면 이어서 받을 수 있습니다."


class GlossaryBatchError(Exception):
    pass


class _Stopped(Exception):
    pass


def _get_claude_model():
    from trans.trans_ai import config as trans_config
    return trans_config.ai_route.get_model(AiTarget.CLAUDE)


def _get_api_key():
    from trans.trans_ai import config as trans_config
    trans_config.load_target_pools()
    return trans_config.get_active_key(AiTarget.CLAUDE) or ''


def _get_resume_key(key_fp):
    from trans.trans_ai import config as trans_config
    trans_config.load_target_pools()
    return _batch_tools()._initial_key(key_fp)


def _batch_tools():
    # batch_translator는 trans.trans_ai_utils를 거쳐 glossary_text를 import하므로 함수 안에서 늦게 가져온다.
    from trans.trans_ai import batch_translator as bt
    return bt


def _manifest_version(bt):
    try:
        return max(int(getattr(bt, 'MANIFEST_VERSION', 1)), _MIN_MANIFEST_VERSION)
    except (TypeError, ValueError):
        return _MIN_MANIFEST_VERSION


def _text_digest(text):
    return hashlib.sha1((text or '').encode('utf-8')).hexdigest()


def _read_source_text(path):
    if not path or not path.lower().endswith('.txt') or not os.path.isfile(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8-sig') as f:
            return f.read()
    except Exception:
        return None


def _plain_number(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return int(f) if f.is_integer() else f


def _idx_list(idxs, limit=10):
    idxs = sorted(idxs)
    text = ", ".join(str(i) for i in idxs[:limit])
    if len(idxs) > limit:
        text += f" 외 {len(idxs) - limit}개"
    return text


def _reason_summary(labels):
    counts = {}
    for label in labels:
        kind = str(label).split(':', 1)[0].strip() or str(label)
        counts[kind] = counts.get(kind, 0) + 1
    return ", ".join(f"{k} {n}" for k, n in counts.items())


def _sorted_cids(chunks):
    return sorted(chunks, key=lambda cid: int(chunks[cid]['idx']))


def _manifest_rounds(manifest) -> list:
    chunks = manifest.get('chunks') or {}
    rounds = manifest.get('rounds')
    if isinstance(rounds, list) and rounds and all(isinstance(r, dict) and r.get('batch_id') for r in rounds):
        for n, rnd in enumerate(rounds, 1):
            rnd.setdefault('round', n)
            rnd['cids'] = [cid for cid in (rnd.get('cids') or []) if cid in chunks]
            if not rnd['cids'] and n == 1:
                rnd['cids'] = _sorted_cids(chunks)
            if rnd.get('status') not in ('submitted', 'ended', 'applied'):
                rnd['status'] = 'ended'
        manifest['rounds'] = rounds
        return rounds

    status = manifest.get('status')
    rounds = [{
        "round": 1,
        "batch_id": manifest.get('batch_id'),
        "status": status if status in ('submitted', 'ended') else 'applied',
        "cids": _sorted_cids(chunks),
        "created_at": manifest.get('created_at'),
        "no_effort": False,
        "has_effort": False,
        "is_retry": False,
        "applied": {"ok": 0, "rejected": {}},
        "processed": 0,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }]
    manifest['rounds'] = rounds
    return rounds


def load_glossary_manifest(path) -> dict:
    bt = _batch_tools()
    data = bt._load_manifest(path)
    if data.get('kind') != MANIFEST_KIND:
        raise ValueError('용어집 배치 기록이 아닙니다.')
    chunks = data.get('chunks') or {}
    if not chunks:
        raise ValueError('용어집 배치 기록에 청크가 없습니다.')
    for cid, info in chunks.items():
        if not isinstance(info, dict) or not isinstance(info.get('text'), str):
            raise ValueError('용어집 배치 기록의 청크 형식이 올바르지 않습니다.')
        int(info['idx'])
    if not data.get('batch_id'):
        raise ValueError('용어집 배치 기록에 배치 ID가 없습니다.')
    return data


def manifest_chunk_work(manifest) -> list:
    items = [(int(info['idx']), info['text']) for info in (manifest.get('chunks') or {}).values()]
    items.sort(key=lambda x: x[0])
    return items


def find_pending_glossary_manifest(title: str, source_path: str = '', source_text: Optional[str] = None) -> Optional[dict]:
    bt = _batch_tools()
    want_path = bt._norm_path(source_path)
    folder = bt._manifest_dir()
    try:
        names = [n for n in os.listdir(folder) if n.endswith('.json')]
    except OSError:
        return None

    now = datetime.now()
    best = None
    best_created = None
    best_data = None
    for name in names:
        path = os.path.join(folder, name)
        try:
            data = bt._load_manifest(path)
            if data.get('kind') != MANIFEST_KIND:
                continue
            if (data.get('title') or '') != (title or ''):
                continue
            have_path = bt._norm_path(data.get('source_path'))
            if want_path and have_path and want_path != have_path:
                continue
            if data.get('status') not in _RESUMABLE_STATUSES:
                continue
            created = bt._parse_created(data.get('created_at'))
            if created is None or now - created >= timedelta(days=bt.RESULT_RETENTION_DAYS):
                continue
            rounds = data.get('rounds')
            round_no = len(rounds) if isinstance(rounds, list) and rounds else 1
        except Exception:
            continue
        if best_created is None or created > best_created:
            best_created = created
            best_data = data
            best = {
                "path": path,
                "status": data.get('status'),
                "created_at": data.get('created_at'),
                "batch_id": data.get('batch_id'),
                "model": data.get('model'),
                "chunk_count": len(data.get('chunks') or {}),
                "title": data.get('title'),
                "source_path": data.get('source_path') or '',
                "paserent": data.get('paserent'),
                "chunk_size": data.get('chunk_size'),
                "round": round_no,
            }
    if best is None:
        return None

    changed = False
    digest = best_data.get('source_digest')
    current = source_text if source_text is not None else _read_source_text(source_path or best['source_path'])
    if digest and current is not None:
        changed = _text_digest(current) != digest
    best["source_changed"] = changed
    return best


def glossary_manifest_status(path) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    return _batch_tools()._load_manifest(path).get('status')


def _set_manifest_status(path, status, error=None, keep=(), log_callback=None):
    if not path:
        return False
    bt = _batch_tools()
    try:
        data = bt._load_manifest(path)
        if data.get('status') in keep:
            return False
        data['status'] = status
        if error is not None:
            data['error'] = error
        bt._save_manifest(path, data)
        return True
    except Exception as e:
        if log_callback:
            log_callback(f"경고: 용어집 배치 기록 저장 실패: {e}")
        return False


def mark_glossary_manifest_finished(path, log_callback=None):
    _set_manifest_status(path, 'finished', log_callback=log_callback)


def mark_glossary_manifest_canceled(path, reason='', log_callback=None) -> bool:
    return _set_manifest_status(path, 'canceled', error=reason or '',
                                keep=('canceled', 'finished', 'failed'), log_callback=log_callback)


def run_glossary_batch(work, total_chunks, model_name, session_id=None, check=None,
                       log_callback=None, chunk_callback=None, chunk_session_id=None, *,
                       record=None, resume_manifest_path=None, cancel_requested=None,
                       phase_callback=None, manifest_holder=None):
    if not work:
        return {}
    if check and check():
        return {}
    run = _GlossaryBatchRun(
        work, total_chunks, model_name, session_id, check, log_callback, chunk_callback, chunk_session_id,
        record, resume_manifest_path, cancel_requested, phase_callback, manifest_holder,
    )
    try:
        return run.run()
    except _Stopped:
        return {}


class _GlossaryBatchRun:
    def __init__(self, work, total_chunks, model_name, session_id, check, log_callback, chunk_callback,
                 chunk_session_id, record, resume_manifest_path, cancel_requested, phase_callback, manifest_holder):
        self.work = list(work)
        self.total_chunks = total_chunks
        self.model_name = model_name
        self.session_id = session_id
        self.check = check
        self.log_callback = log_callback
        self.chunk_callback = chunk_callback
        self.chunk_session_id = chunk_session_id
        self.record = record
        self.resume_path = resume_manifest_path
        self.cancel_requested = cancel_requested
        self.phase_callback = phase_callback
        self.manifest_holder = manifest_holder

        self.bt = None
        self.model = None
        self.key = ''
        self.manifest = None
        self.mpath = None
        self.by_cid = {}
        self.rounds = []
        self.cur = None

    def log(self, msg):
        if self.log_callback:
            self.log_callback(msg)

    def notify(self, idx, status, result=None):
        if self.chunk_callback:
            payload = {"type": "status", "session_id": self.chunk_session_id, "idx": idx, "status": status}
            if result is not None:
                payload["result"] = result
            self.chunk_callback(payload)

    def has_record(self):
        return self.manifest is not None and bool(self.mpath)

    def save(self):
        if not self.has_record():
            return
        try:
            self.manifest['version'] = _manifest_version(self.bt)
            self.bt._save_manifest(self.mpath, self.manifest)
        except Exception as e:
            self.log(f"경고: 용어집 배치 기록 저장 실패: {e}")

    def set_status(self, status, error=None):
        if self.manifest is None:
            return
        self.manifest['status'] = status
        if error is not None:
            self.manifest['error'] = error
        self.save()

    def cur_ended(self):
        return self.cur is None or self.cur.get('status') != 'submitted'

    def cancel_server(self):
        if self.model is None or self.cur is None or self.cur_ended():
            return 'none'
        try:
            self.model.cancel_batch(self.cur['batch_id'], self.key)
        except Exception as e:
            self.log(f"경고: 용어집 배치 취소 요청 실패({type(e).__name__}): {e} (배치 ID: {self.cur['batch_id']})")
            return 'failed'
        return 'canceled'

    def wants_cancel(self):
        try:
            return bool(self.cancel_requested and self.cancel_requested())
        except Exception:
            return False

    def fail(self, reason, final=None, hint=True, key_problem=False):
        message = f"용어집 배치 추출을 멈췄습니다: {reason}"
        if final:
            self.set_status(final, error=reason)
        elif self.has_record():
            if hint and not key_problem:
                message += ("" if message.endswith(('.', ')')) else ".") + f" {_RESUME_HINT}"
        elif not key_problem:
            self.cancel_server()
        self.log(message)
        raise GlossaryBatchError(message)

    def stopped(self):
        if self.wants_cancel() or not self.has_record():
            result = self.cancel_server()
            if result == 'failed':
                # 취소가 받아들여지지 않았으면 배치는 계속 처리되고 요금도 청구된다. 기록을 canceled로 바꾸면
                # 그 결과를 받을 길이 없어지므로 그대로 둔다.
                if self.has_record():
                    if self.manifest_holder is not None:
                        self.manifest_holder['cancel_failed'] = True
                    self.log("용어집 배치를 취소하지 못했습니다. 배치는 서버에서 계속 처리됩니다. 기록은 그대로 두었습니다. "
                             "'AI 용어집 추가'를 다시 눌러 이어 받거나 취소를 다시 시도하세요.")
                else:
                    self.log("용어집 배치를 취소하지 못했습니다. 배치는 서버에서 계속 처리됩니다(기록이 없어 이어 받을 수 없습니다).")
                raise _Stopped()
            if result == 'canceled':
                self.log("용어집 배치를 취소했습니다.")
            elif self.has_record():
                self.log("용어집 배치를 취소했습니다(배치는 이미 끝나 기록만 취소로 바꿨습니다).")
            else:
                self.log("용어집 배치 추출을 멈췄습니다.")
            if self.manifest is not None:
                self.set_status('canceled', error='사용자가 배치를 취소했습니다.')
        elif self.cur_ended():
            self.log("용어집 배치 추출을 멈췄습니다. 배치 결과는 서버에 보관됩니다(29일). "
                     "이 작품의 용어집 창에서 'AI 용어집 추가'를 누르면 이어서 받을 수 있습니다.")
        else:
            self.log("용어집 배치 대기를 멈췄습니다. 배치는 서버에서 계속 처리됩니다. "
                     "이 작품의 용어집 창에서 'AI 용어집 추가'를 누르면 이어서 받을 수 있습니다.")
        raise _Stopped()

    def check_stop(self):
        if self.check and self.check():
            self.stopped()

    def build_requests(self, cids):
        # 요청은 glossary_text._call_chunk_api_once가 보내는 것과 같아야 한다.
        # 그쪽을 바꾸면 여기도 같이 바꾼다.
        from glossary.glossary_text import SYSTEM_PROMPT_EXTRACTION
        requests = []
        for cid in cids:
            _, chunk_text = self.by_cid[cid]
            setting = {
                "ai_target": AiTarget.CLAUDE,
                "model_name": self.model_name,
                "system_instruction": SYSTEM_PROMPT_EXTRACTION,
                "temperature": 0.1,
                "top_p": 0.8,
                "safety_settings": None,
                "session_id": self.session_id,
            }
            message = f"다음 일본어 본문에서 용어집을 추출하십시오.\n\n{chunk_text}"
            requests.append(self.model.build_batch_request(cid, message, setting))
        return requests

    def new_round(self, batch_id, cids, requests, is_retry):
        return {
            "round": len(self.rounds) + 1,
            "batch_id": batch_id,
            "status": "submitted",
            "cids": list(cids),
            "created_at": datetime.now().isoformat(timespec='seconds'),
            "no_effort": False,
            "has_effort": any("output_config" in (r.get("params") or {}) for r in requests if isinstance(r, dict)),
            "is_retry": bool(is_retry),
            "applied": {"ok": 0, "rejected": {}},
            "processed": 0,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }

    def run(self):
        try:
            self.bt = _batch_tools()
        except Exception as e:
            self.fail(f"배치 준비 실패: {e}")

        if self.resume_path:
            self.prepare_resume()
        else:
            self.submit_first()

        if self.phase_callback:
            try:
                self.phase_callback('batch')
            except Exception:
                pass

        try:
            return self.process_rounds()
        except (GlossaryBatchError, _Stopped):
            raise
        except Exception as e:
            self.fail(f"배치 처리 중 오류({type(e).__name__}): {e}")

    def prepare_resume(self):
        try:
            loaded = load_glossary_manifest(self.resume_path)
        except Exception as e:
            self.fail(f"배치 기록을 읽지 못했습니다: {e}", hint=False)
        if loaded.get('status') not in _RESUMABLE_STATUSES:
            self.fail(f"이어 받을 수 없는 배치 기록입니다(상태: {loaded.get('status')}).", hint=False)
        self.manifest = loaded
        self.mpath = self.resume_path
        if self.manifest_holder is not None:
            self.manifest_holder['path'] = self.mpath
        self.by_cid = {cid: (int(info['idx']), info['text']) for cid, info in loaded['chunks'].items()}
        self.rounds = _manifest_rounds(loaded)
        self.cur = self.rounds[-1]
        try:
            self.model = _get_claude_model()
            self.key = _get_resume_key(loaded.get('key_fp', ''))
        except Exception as e:
            self.fail(f"배치 준비 실패: {e}")
        if not self.key and loaded.get('key_fp'):
            self.fail("Claude API 키가 설정되지 않았습니다. 설정의 API 탭에서 제출에 쓴 Claude 키를 등록한 뒤 다시 이어 받으세요.",
                      key_problem=True)
        state = '진행 중' if loaded.get('status') == 'submitted' else '끝남'
        round_text = f", {len(self.rounds)}회차" if len(self.rounds) > 1 else ''
        self.log(f"이전 용어집 배치를 이어서 받습니다: {loaded['batch_id']} "
                 f"(상태: {state}{round_text}, 요청 {len(self.by_cid)}개, 제출: {loaded.get('created_at')})")
        for idx, _ in sorted(self.by_cid.values()):
            self.notify(idx, "배치 대기")

    def submit_first(self):
        self.key = _get_api_key()
        if not self.key:
            self.fail("Claude API 키가 설정되지 않았습니다. 설정의 API 탭에서 Claude 키를 등록하세요.")
        try:
            self.model = _get_claude_model()
            self.by_cid = {f"g{idx:04d}": (idx, text) for idx, text in self.work}
            cids = list(self.by_cid)
            requests = self.build_requests(cids)
            try:
                batch_id = self.model.submit_batch(requests, self.key)
            except Exception as e:
                self.fail(f"배치 제출 실패: {e}")
        except GlossaryBatchError:
            raise
        except Exception as e:
            self.fail(f"배치 준비 실패: {e}")
        self.rounds = [self.new_round(batch_id, cids, requests, is_retry=False)]
        self.cur = self.rounds[0]

        record = self.record
        if record is not None:
            bt = self.bt
            run_id = uuid.uuid4().hex[:10]
            source_path = record.get('source_path') or ''
            manifest = {
                "version": _manifest_version(bt),
                "kind": MANIFEST_KIND,
                "run_id": run_id,
                "created_at": self.cur['created_at'],
                "status": "submitted",
                "batch_id": batch_id,
                "model": self.model_name,
                "key_fp": bt._key_fp(self.key),
                "title": record.get('title') or '',
                "source_path": os.path.abspath(source_path) if source_path else '',
                "source_digest": _text_digest(record.get('source_text') or ''),
                "paserent": _plain_number(record.get('paserent')),
                "chunk_size": _plain_number(record.get('chunk_size')),
                "total_chunks": int(self.total_chunks),
                "chunks": {cid: {"idx": idx, "text": text} for cid, (idx, text) in self.by_cid.items()},
                "error": "",
                "rounds": self.rounds,
                "applied": {"ok": 0, "rejected": {}},
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
            path = os.path.join(bt._manifest_dir(), f"{run_id}.json")
            try:
                bt._save_manifest(path, manifest)
                self.manifest = manifest
                self.mpath = path
                if self.manifest_holder is not None:
                    self.manifest_holder['path'] = path
            except Exception as e:
                self.log(f"경고: 용어집 배치 기록 저장 실패: {e} (배치 ID: {batch_id})")

        self.log(f"용어집 배치 제출 완료: {batch_id} (요청 {len(requests)}개). 결과는 보통 몇 분 안에 나옵니다.")
        for idx, _ in self.work:
            self.notify(idx, "배치 대기")

    def submit_round(self, cids, labels):
        n = len(self.rounds) + 1
        self.log(f"용어집 배치 {n}회차: {len(cids)}개 청크를 다시 보냅니다 ({_reason_summary(labels)})")
        requests = self.build_requests(cids)
        try:
            batch_id = self.model.submit_batch(requests, self.key)
        except Exception as e:
            self.fail(f"배치 {n}회차 제출 실패: {e}")
        rnd = self.new_round(batch_id, cids, requests, is_retry=True)
        self.rounds.append(rnd)
        self.cur = rnd
        if self.manifest is not None:
            self.manifest['batch_id'] = batch_id
            self.manifest['key_fp'] = self.bt._key_fp(self.key)
            self.manifest['status'] = 'submitted'
            self.save()
        self.log(f"용어집 배치 {n}회차 제출 완료: {batch_id} (요청 {len(requests)}개)")

    def process_rounds(self):
        success = {}
        reasons = {}
        processed_total = 0
        i = 0
        while True:
            rnd = self.rounds[i]
            self.cur = rnd
            self.check_stop()
            results = self.receive(rnd)
            out = self.apply_round(rnd, results, success, reasons)
            processed_total += rnd['processed']
            self.update_totals(i, success, reasons)

            remaining = [cid for cid in self.by_cid if cid not in success]
            retry_used = sum(1 for r in self.rounds[:i + 1] if r.get('is_retry'))
            stop_reason = None
            if out['canceled']:
                stop_reason = 'canceled'
            elif out['fatal']:
                stop_reason = 'fatal'
            next_needed = stop_reason is None and bool(out['retry']) and retry_used < MAX_RETRY_ROUNDS
            if stop_reason is None and not next_needed and processed_total == 0 and remaining:
                stop_reason = 'nothing_processed'

            mode = 'stop' if stop_reason else ('next' if next_needed else 'realtime')
            self.report_round(rnd, out, success, mode)

            if stop_reason == 'canceled':
                idxs = [self.by_cid[cid][0] for cid in out['canceled']]
                self.fail(f"배치가 취소되었습니다(취소된 요청 {len(idxs)}개, 청크 {_idx_list(idxs)}).", final='canceled')
            if stop_reason == 'fatal':
                groups = {}
                for cid in out['fatal']:
                    groups.setdefault(out['labels'][cid], []).append(self.by_cid[cid][0])
                detail = "; ".join(f"{label} (청크 {_idx_list(idxs)})" for label, idxs in groups.items())
                self.fail(f"요청 오류로 배치를 처리하지 못했습니다: {detail}", final='failed')
            if stop_reason == 'nothing_processed':
                summary = _reason_summary(reasons[cid] for cid in remaining if cid in reasons)
                self.fail(f"서버가 처리한 결과가 하나도 없습니다({summary}). 서버 오류나 만료로 배치가 모두 실패했습니다.",
                          final='failed')

            if not next_needed:
                break
            if i + 1 < len(self.rounds):
                i += 1
                continue
            self.check_stop()
            self.submit_round(out['retry'], [out['labels'][cid] for cid in out['retry']])
            i += 1

        outcomes = {}
        for cid, (idx, _) in self.by_cid.items():
            if cid in success:
                outcomes[idx] = (True, success[cid], False)
            else:
                outcomes[idx] = (False, None, False)
        return outcomes

    def receive(self, rnd):
        bt = self.bt
        batch_id = rnd['batch_id']
        try:
            last_counts = None
            logged_errors = set()
            while rnd.get('status') == 'submitted':
                self.check_stop()
                info = None
                try:
                    info = self.model.retrieve_batch(batch_id, self.key)
                except Exception as e:
                    if bt._is_access_error(e):
                        new_key, info = bt._find_working_key(
                            self.model, batch_id, (self.manifest or {}).get('key_fp', bt._key_fp(self.key)), self.key
                        )
                        if new_key is None:
                            self.fail(f"배치 상태를 조회할 수 없습니다({type(e).__name__}). 제출에 쓴 키의 워크스페이스 키를 "
                                      f"등록한 뒤 다시 이어 받으세요.", key_problem=True)
                        self.key = new_key
                    elif bt._is_transient_error(e):
                        name = type(e).__name__
                        if name not in logged_errors:
                            logged_errors.add(name)
                            self.log(f"[용어집 배치] 상태 확인 실패({name}): {e} → 계속 확인합니다.")
                    else:
                        raise

                if info:
                    counts = info.get("counts") or {}
                    if counts != last_counts:
                        last_counts = dict(counts)
                        self.log(f"[용어집 배치] {bt._counts_message(counts)}")
                    if info.get("status") == "ended":
                        rnd['status'] = 'ended'
                        self.set_status('ended')
                        break

                if bt._sleep_with_stop(POLL_SECONDS, self.check, None):
                    self.stopped()

            for attempt in range(1, _RESULT_DOWNLOAD_ATTEMPTS + 1):
                try:
                    return list(self.model.iter_batch_results(batch_id, self.key))
                except Exception as e:
                    if bt._is_access_error(e) and attempt < _RESULT_DOWNLOAD_ATTEMPTS:
                        new_key, _ = bt._find_working_key(
                            self.model, batch_id, (self.manifest or {}).get('key_fp', bt._key_fp(self.key)), self.key
                        )
                        if new_key is None:
                            self.fail(f"배치 결과를 받을 수 없습니다({type(e).__name__}). 제출에 쓴 키의 워크스페이스 키를 "
                                      f"등록한 뒤 다시 이어 받으세요.", key_problem=True)
                        self.key = new_key
                        continue
                    if not bt._is_transient_error(e) or attempt >= _RESULT_DOWNLOAD_ATTEMPTS:
                        raise
                    self.log(f"[용어집 배치] 결과 받기 실패({type(e).__name__}): {e} → 다시 받습니다. "
                             f"({attempt}/{_RESULT_DOWNLOAD_ATTEMPTS})")
                    if bt._sleep_with_stop(min(POLL_SECONDS, 10), self.check, None):
                        self.stopped()
            return []
        except (GlossaryBatchError, _Stopped):
            raise
        except Exception as e:
            self.fail(f"배치 처리 중 오류({type(e).__name__}): {e}")

    def apply_round(self, rnd, results, success, reasons):
        from glossary.glossary_text import _parse_glossary_response
        from ai.models.claude import classify_batch_failure

        cids = list(rnd['cids'])
        wanted = set(cids)
        by_result = {}
        in_tokens = 0
        out_tokens = 0
        for r in results:
            usage = r.get("usage") or {}
            in_tokens += int(usage.get("input_tokens", 0) or 0)
            out_tokens += int(usage.get("output_tokens", 0) or 0)
            cid = r.get("custom_id")
            if cid in wanted and cid not in by_result:
                by_result[cid] = r

        out = {'ok': [], 'retry': [], 'realtime': [], 'fatal': [], 'canceled': [], 'labels': {}, 'missing': 0}
        processed = 0
        rejected = {}
        for cid in cids:
            idx, chunk_text = self.by_cid[cid]
            r = by_result.get(cid)
            if r is None:
                cls, label = 'retry', '결과 없음'
                out['missing'] += 1
            else:
                kind = r.get("kind")
                if kind in _PROCESSED_KINDS:
                    processed += 1
                detail = str(r.get("detail") or "").strip()
                label = f"{kind}: {detail}" if detail else f"{kind}"
                if kind == "ok":
                    parsed = None
                    try:
                        parsed = _parse_glossary_response(r.get("text") or "", self.log_callback, chunk_text=chunk_text)
                    except Exception as e:
                        label = f"해석 실패: {e}"
                        self.log(f"[용어집 {idx}/{self.total_chunks}] 배치 결과 해석 실패: {e}")
                    if parsed is not None:
                        success[cid] = parsed
                        reasons.pop(cid, None)
                        out['ok'].append(cid)
                        continue
                    cls = 'retry'
                else:
                    cls = classify_batch_failure(kind, detail, has_effort=False, no_effort=False)
                    if cls == 'effort':
                        cls = 'fatal'
            rejected[cid] = label
            reasons[cid] = label
            out['labels'][cid] = label
            out[cls].append(cid)

        rnd['status'] = 'applied'
        rnd['applied'] = {"ok": len(out['ok']), "rejected": rejected}
        rnd['processed'] = processed
        rnd['usage'] = {"input_tokens": in_tokens, "output_tokens": out_tokens}
        return out

    def update_totals(self, i, success, reasons):
        done = self.rounds[:i + 1]
        if self.manifest is None:
            return
        self.manifest['applied'] = {
            "ok": sum(int((r.get('applied') or {}).get('ok', 0) or 0) for r in done),
            "rejected": {cid: reasons[cid] for cid in self.by_cid if cid not in success and cid in reasons},
        }
        self.manifest['usage'] = {
            "input_tokens": sum(int((r.get('usage') or {}).get('input_tokens', 0) or 0) for r in done),
            "output_tokens": sum(int((r.get('usage') or {}).get('output_tokens', 0) or 0) for r in done),
        }
        self.save()

    def report_round(self, rnd, out, success, mode):
        total = self.total_chunks
        n = rnd.get('round') or 1
        cids = sorted(rnd['cids'], key=lambda c: self.by_cid[c][0])
        for cid in cids:
            idx = self.by_cid[cid][0]
            if cid in out['ok'] and cid in success:
                parsed = success[cid]
                formatted_terms = "\n".join(f"{src} -> {tgt} ({cat})" for src, (tgt, cat) in parsed.items())
                self.notify(idx, "완료", formatted_terms)
                self.log(f"[용어집 {idx}/{total}] {len(parsed)}개 단어 추출 완료")
                continue
            label = out['labels'].get(cid, '')
            if mode == 'stop':
                self.notify(idx, "오류", "")
                self.log(f"[용어집 {idx}/{total}] 배치 실패({label})")
            elif mode == 'next' and cid in out['retry']:
                self.notify(idx, "배치 대기")
                self.log(f"[용어집 {idx}/{total}] 배치 실패({label}) → 배치 {n + 1}회차로 다시 보냅니다")
            else:
                self.notify(idx, "배치 제외", "")
                self.log(f"[용어집 {idx}/{total}] 배치 실패({label}) → 실시간으로 다시 시도")

        usage = rnd.get('usage') or {}
        missing = out['missing']
        failed = len(rnd['cids']) - len(out['ok']) - missing
        round_text = f" ({n}회차)" if n > 1 else ''
        missing_text = f" / 결과 없음 {missing}" if missing else ''
        in_tokens = int(usage.get('input_tokens', 0) or 0)
        out_tokens = int(usage.get('output_tokens', 0) or 0)
        self.log(
            f"용어집 배치 결과{round_text}: 성공 {len(out['ok'])} / 실패 {failed}{missing_text}"
            f" / 토큰 입력 {in_tokens:,} · 출력 {out_tokens:,}"
        )
