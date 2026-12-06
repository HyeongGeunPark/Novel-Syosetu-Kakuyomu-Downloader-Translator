import threading
import uuid

from PySide6.QtCore import QObject, QEventLoop, QTimer, Signal

import main.thread_pyqt as thread_pyqt

IDLE = 'idle'
BATCH = 'batch'
REALTIME = 'realtime'
STOPPING = 'stopping'


def _close_session(sid, force=False):
    if not sid:
        return

    def run():
        try:
            from ai.models.playground import PlaygroundModel
            if force:
                PlaygroundModel.force_stop_session(sid)
            else:
                PlaygroundModel.close_session(sid)
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


class _Job(QObject):
    def __init__(self, manager, title, source_path, use_batch):
        super().__init__(manager)
        self.manager = manager
        self.title = title
        self.source_path = source_path
        self.session_id = f"glossary_{uuid.uuid4().hex[:8]}"
        self.phase = BATCH if use_batch else REALTIME
        self.stop_requested = False
        self.cancel_batch = False
        self.result = ({}, '')
        self.thread = None

    def is_stop_requested(self):
        return self.stop_requested

    def is_cancel_requested(self):
        return self.cancel_batch

    def on_log(self, text):
        self.manager.log.emit(self.title, str(text))

    def on_chunk(self, event):
        self.manager.chunk_event.emit(event)

    def on_phase(self, phase):
        self.manager._set_phase(self, str(phase))

    def on_result(self, glossary, error):
        self.result = (glossary if isinstance(glossary, dict) else {}, str(error or ''))

    def on_thread_finished(self):
        self.manager._finish(self)


class GlossaryJobManager(QObject):
    log = Signal(str, str)
    chunk_event = Signal(dict)
    phase_changed = Signal(str, str)
    finished = Signal(str, dict, str, bool, str)
    all_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._jobs = {}

    def phase(self, title):
        job = self._jobs.get(title)
        return job.phase if job is not None else IDLE

    def is_running(self, title=None):
        if title is None:
            return bool(self._jobs)
        return title in self._jobs

    def titles(self):
        return list(self._jobs)

    def source_path(self, title):
        job = self._jobs.get(title)
        return job.source_path if job is not None else None

    def start(self, title, source_path, all_text, percent, chunk, model, rpm, ai_target,
              concurrency, use_batch, resume_manifest_path=None):
        if title in self._jobs:
            return False
        use_batch = bool(use_batch or resume_manifest_path)
        job = _Job(self, title, source_path, use_batch)
        batch_context = None
        if use_batch:
            batch_context = {
                "title": title,
                "source_path": source_path,
                "resume_manifest_path": resume_manifest_path,
                "cancel_requested": job.is_cancel_requested,
            }
        try:
            thread = thread_pyqt.GlossaryExtractThread(
                all_text, percent, chunk, model, rpm, None,
                ai_target=ai_target,
                session_id=job.session_id,
                check=job.is_stop_requested,
                concurrency=concurrency,
                use_batch=use_batch,
                batch_context=batch_context,
            )
        except Exception as e:
            job.deleteLater()
            self.finished.emit(title, {}, f"AI 용어집 추출을 시작하지 못했습니다: {e}", False, source_path or '')
            return False
        job.thread = thread
        thread.log_signal.connect(job.on_log)
        thread.chunk_signal.connect(job.on_chunk)
        if hasattr(thread, 'phase_signal'):
            thread.phase_signal.connect(job.on_phase)
        thread.finished_signal.connect(job.on_result)
        thread.finished.connect(job.on_thread_finished)
        self._jobs[title] = job
        thread.start()
        self.phase_changed.emit(title, job.phase)
        return True

    def stop(self, title, cancel_batch=False):
        job = self._jobs.get(title)
        if job is None:
            return False
        if cancel_batch:
            job.cancel_batch = True
        if job.stop_requested:
            return True
        was = job.phase
        job.stop_requested = True
        if was == BATCH:
            if job.cancel_batch:
                self.log.emit(title, '배치를 취소하고 추출을 멈춥니다.')
            else:
                self.log.emit(title, "결과 기다리기를 멈춥니다. 배치는 서버에서 계속 진행되며, "
                                     "이 작품의 용어집 창에서 'AI 용어집 추가'를 누르면 이어서 받을 수 있습니다.")
        else:
            self.log.emit(title, '추출 중지 요청... 진행 중인 요청이 끝나면 멈춥니다.')
            _close_session(job.session_id, force=True)
        self._set_phase(job, STOPPING)
        return True

    def stop_all(self, cancel_batch=False):
        for title in list(self._jobs):
            self.stop(title, cancel_batch=cancel_batch)

    def shutdown(self, wait_ms=None):
        self.stop_all(cancel_batch=False)
        if not self._jobs:
            return True
        loop = QEventLoop()
        self.all_finished.connect(loop.quit)
        timer = None
        if wait_ms is not None:
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)
            timer.start(int(wait_ms))
        try:
            if self._jobs:
                loop.exec()
        finally:
            self.all_finished.disconnect(loop.quit)
            if timer is not None:
                timer.stop()
        return not self._jobs

    def _set_phase(self, job, phase):
        if self._jobs.get(job.title) is not job:
            return
        if phase == 'done':
            return
        if job.stop_requested and phase != STOPPING:
            return
        if job.phase == phase:
            return
        job.phase = phase
        self.phase_changed.emit(job.title, phase)

    def _finish(self, job):
        if self._jobs.get(job.title) is job:
            del self._jobs[job.title]
        glossary, error = job.result
        stopped = bool(job.stop_requested)
        if stopped:
            glossary, error = {}, ''
        _close_session(job.session_id)
        thread = job.thread
        job.thread = None
        if thread is not None:
            thread.deleteLater()
        job.deleteLater()
        self.phase_changed.emit(job.title, IDLE)
        self.finished.emit(job.title, glossary, error, stopped, job.source_path or '')
        if not self._jobs:
            self.all_finished.emit()
