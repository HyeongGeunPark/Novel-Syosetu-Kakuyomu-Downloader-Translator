from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QTableWidget, QTableWidgetItem, QPlainTextEdit, QMessageBox,
    QAbstractItemView, QHeaderView,
)

from main.thread_pyqt import trans_ai
from .ui_factory import create_layout, create_button, create_label

COLUMNS = ['종류', '작품', '모델', '요청', '상태', '서버 상태', '제출 시각', '반영 결과', '토큰(입력/출력)']
COL_TITLE = 1
COL_STATUS_SERVER = 5
KIND_TEXT = {'translation': '번역', 'glossary': '용어집'}

STATUS_TEXT = {
    'submitted': '진행 중(결과 대기)',
    'ended': '끝남(반영 전)',
    'retry_pending': '다음 회차 제출 전',
    'applied': '반영됨(이어 번역 전)',
    'finished': '완료',
    'canceled': '취소됨',
    'failed': '실패',
}
BUSY_TIP = '번역이나 AI 용어집 추출 중에는 바꿀 수 없습니다.'
ROUND_STATUS_TEXT = {'submitted': '진행 중', 'ended': '끝남(반영 전)'}


def status_text(m):
    st = m.get('status')
    text = STATUS_TEXT.get(st, str(st or ''))
    if m.get('results_expired') and st not in ('finished', 'canceled'):
        text += ' · 결과 만료'
    return text


def kind_of(m):
    return m.get('kind') or 'translation'


def kind_text(m):
    k = kind_of(m)
    return KIND_TEXT.get(k, str(k))


def _round_no(m):
    try:
        return int(m.get('round') or 1)
    except (TypeError, ValueError):
        return 1


def request_text(m):
    base = str(m.get('chunk_count') or '')
    if _round_no(m) >= 2:
        base = f'{base} · {_round_no(m)}회차' if base else f'{_round_no(m)}회차'
    return base


def _result_text(glossary, ok, skipped, rejected):
    if glossary:
        return f'성공 {ok or 0} · 실패 {rejected or 0}'
    return f'반영 {ok or 0} · 제외 {rejected or 0} · 이미 있음 {skipped or 0}'


def apply_text(m):
    st = m.get('status')
    if st in ('submitted', 'ended'):
        return ''
    if kind_of(m) == 'glossary':
        if m.get('applied_ok') is None:
            return ''
        return _result_text(True, m.get('applied_ok'), 0, m.get('rejected_count'))
    if st in ('failed', 'canceled') and not (m.get('applied_ok') or m.get('skipped_existing')):
        return ''
    return _result_text(False, m.get('applied_ok'), m.get('skipped_existing'), m.get('rejected_count'))


def time_text(value):
    text = str(value or '').replace('T', ' ')
    return text[:16] if len(text) >= 16 else text


def token_text(m):
    i, o = m.get('input_tokens') or 0, m.get('output_tokens') or 0
    return f'{i:,} / {o:,}' if (i or o) else ''


def server_status_text(res):
    if not res.get('ok'):
        return str(res.get('error') or '오류')
    c = res.get('counts') or {}
    parts = [f"처리 중 {c.get('processing', 0)}", f"완료 {c.get('succeeded', 0)}",
             f"오류 {c.get('errored', 0)}"]
    if c.get('canceled'):
        parts.append(f"취소 {c['canceled']}")
    if c.get('expired'):
        parts.append(f"만료 {c['expired']}")
    text = ' · '.join(parts)
    if res.get('status') == 'canceling':
        text = '취소 중 · ' + text
    elif res.get('status') == 'ended':
        text = '종료 · ' + text
    return text


def _round_lines(m, glossary):
    rounds = [r for r in (m.get('rounds') or []) if isinstance(r, dict)]
    if not rounds:
        return []
    has_result = any(r.get('applied_ok') or r.get('skipped_existing') or r.get('rejected') for r in rounds)
    if len(rounds) < 2 and not has_result:
        return []
    lines = ['회차별 결과:']
    for r in rounds:
        info = [f"요청 {r.get('count') or 0}"]
        when = time_text(r.get('created_at'))
        if when:
            info.append(when)
        if r.get('no_effort'):
            info.append('effort 없이 다시 제출')
        if r.get('is_retry'):
            info.append('재시도')
        head = f"  {r.get('round') or '?'}회차 ({', '.join(info)}) "
        st = r.get('status')
        if st in ROUND_STATUS_TEXT:
            head += ROUND_STATUS_TEXT[st]
        else:
            head += _result_text(glossary, r.get('applied_ok'), r.get('skipped_existing'),
                                 len(r.get('rejected') or {}))
            i, o = r.get('input_tokens') or 0, r.get('output_tokens') or 0
            if i or o:
                head += f' · 토큰 {i:,} / {o:,}'
        lines.append(head)
        for cid, reason in sorted((r.get('rejected') or {}).items()):
            lines.append(f'    {cid} → {reason}')
    return lines


def detail_text(m):
    st = m.get('status')
    glossary = kind_of(m) == 'glossary'
    lines = []
    if m.get('error'):
        lines += [f"사유: {m['error']}", '']
    lines += [
        f"종류: {kind_text(m)}",
        f"배치 ID: {m.get('batch_id') or '-'}",
        f"원문 파일: {m.get('source_path') or '-'}",
    ]
    if _round_no(m) >= 2:
        lines.append(f'현재 회차: {_round_no(m)}')
    if glossary:
        lines += [
            f"청크 글자수: {m.get('chunk_size')}",
            f"분석 비율: {m.get('paserent')}%",
            f"요청 수: {m.get('chunk_count')}",
        ]
        if m.get('applied_ok') is not None:
            lines.append(_result_text(True, m.get('applied_ok'), 0, m.get('rejected_count')))
    else:
        lines += [
            f"청크 글자수: {m.get('max_chars')}",
            f"요청 수: {m.get('chunk_count')}",
            _result_text(False, m.get('applied_ok'), m.get('skipped_existing'), m.get('rejected_count')),
        ]
    lines += _round_lines(m, glossary)
    rejected = m.get('rejected') or {}
    if rejected:
        lines.append('배치로 얻지 못한 청크:' if glossary
                     else '아직 번역되지 않은 청크(실시간 번역 대상 또는 실패):')
        for cid, reason in sorted(rejected.items()):
            lines.append(f'  {cid} → {reason}')
    lines.append('')
    if st in ('failed', 'canceled') and m.get('error'):
        if glossary:
            lines.append("설정을 고친 뒤 용어집 창에서 'AI 용어집 추가'를 다시 누르면 새로 추출합니다.")
        else:
            lines.append("설정을 고친 뒤 같은 파일로 다시 시작하면 저장된 청크는 건너뛰고 나머지만 새 배치로 "
                         "제출합니다. 실시간으로 번역하려면 '배치로 번역'을 끄고 시작하세요.")
    elif st == 'failed':
        lines.append('실패한 배치입니다. 더 이상 진행되지 않습니다. '
                     '제출한 워크스페이스의 키가 있어야 서버 상태를 확인할 수 있습니다.')
    elif st in ('finished', 'canceled'):
        lines.append('이미 끝난 배치라 더 이상 진행되지 않습니다. 기록만 남아 있습니다.')
    elif m.get('results_expired'):
        lines.append('결과 보관 기간(29일)이 지나 결과를 받을 수 없습니다.')
    elif st == 'retry_pending' and not glossary:
        lines.append("앞 회차 결과는 반영했고 다음 회차는 아직 제출하지 않았습니다. 같은 원문 파일로 "
                     "'배치로 번역'을 켠 채 시작하면 이어서 제출합니다.")
    elif st in ('submitted', 'ended', 'applied', 'retry_pending') and glossary:
        lines.append("이 작품의 용어집 창에서 'AI 용어집 추가'를 누르면 이어서 받습니다.")
    elif st in ('submitted', 'ended', 'applied'):
        lines.append(f"같은 원문 파일을 선택하고 청크 글자수를 {m.get('max_chars')}로 맞춘 뒤, "
                     f"'배치로 번역'을 켠 채 번역을 시작하면 이어서 받습니다.")
    return '\n'.join(lines)


class _Worker(QThread):
    item_done = Signal(str, object)

    def __init__(self, func, items, parent=None):
        super().__init__(parent)
        self._func = func
        self._items = list(items)

    def run(self):
        for key in self._items:
            try:
                res = self._func(key)
            except Exception as e:
                res = {'ok': False, 'error': str(e)}
            self.item_done.emit(key, res)


class BatchJobsDialog(QDialog):
    def __init__(self, parent=None, is_busy=None):
        super().__init__(parent)
        self._is_busy = is_busy or (lambda: False)
        self._manifests = []
        self._server_texts = {}
        self._workers = []
        self.setObjectName('dictionaryDialog')
        self.setWindowTitle('배치 작업')
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(860, 520)
        self.setMinimumSize(640, 400)

        root = create_layout('v', (20, 20, 20, 20), 10, self)
        root.addWidget(create_label('배치 작업', 'dictionaryTitle'))

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(True)
        for c in range(len(COLUMNS) - 1):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(COL_TITLE, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_selection)
        root.addWidget(self.table, 3)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        root.addWidget(self.detail, 2)

        row = create_layout('h', spacing=8)
        self.refresh_btn = create_button('새로고침', self.refresh, 'secondaryBtn', 38, 100)
        self.cancel_btn = create_button('배치 취소', self.cancel_selected, 'secondaryBtn', 38, 100)
        self.delete_btn = create_button('기록 삭제', self.delete_selected, 'secondaryBtn', 38, 100)
        self.close_btn = create_button('닫기', self.close, 'primaryBtn', 38, 100)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.delete_btn)
        row.addStretch(1)
        row.addWidget(self.close_btn)
        root.addLayout(row)

        self.reload()

    def _selected_path(self):
        r = self.table.currentRow()
        if 0 <= r < len(self._manifests) and self.table.selectionModel().hasSelection():
            return self._manifests[r].get('path')
        return None

    def _selected(self):
        p = self._selected_path()
        for m in self._manifests:
            if m.get('path') == p:
                return m
        return None

    def reload(self):
        keep = self._selected_path()
        try:
            self._manifests = list(trans_ai.list_manifests() or [])
        except Exception as e:
            self._manifests = []
            QMessageBox.warning(self, '배치 작업', f'목록을 읽지 못했습니다: {e}')
        self._server_texts = {p: t for p, t in self._server_texts.items()
                              if any(m.get('path') == p for m in self._manifests)}
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._manifests))
        for r, m in enumerate(self._manifests):
            self._fill_row(r, m)
        self.table.blockSignals(False)
        if keep:
            for r, m in enumerate(self._manifests):
                if m.get('path') == keep:
                    self.table.selectRow(r)
                    break
        self._on_selection()

    def _fill_row(self, r, m):
        server = self._server_texts.get(m.get('path'))
        if server is None:
            server = '-'
        cells = [
            kind_text(m), m.get('title') or '', m.get('model') or '', request_text(m),
            status_text(m), server, time_text(m.get('created_at')), apply_text(m), token_text(m),
        ]
        for c, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(r, c, item)

    def _on_selection(self):
        m = self._selected()
        if m is None:
            self.detail.setPlainText('' if self._manifests else '아직 제출한 배치가 없습니다.')
        else:
            self.detail.setPlainText(detail_text(m))
        self._update_buttons()

    def _update_buttons(self):
        m = self._selected()
        busy = bool(self._is_busy())
        self.cancel_btn.setEnabled(m is not None and m.get('status') == 'submitted' and not busy)
        self.delete_btn.setEnabled(m is not None and not busy)
        tip = BUSY_TIP if busy else ''
        self.cancel_btn.setToolTip(tip)
        self.delete_btn.setToolTip(tip)

    def showEvent(self, event):
        super().showEvent(event)
        self._update_buttons()

    def _start_worker(self, func, items, on_item=None, on_done=None):
        w = _Worker(func, items, self)
        if on_item:
            w.item_done.connect(on_item)
        self._workers.append(w)

        def finished():
            if w in self._workers:
                self._workers.remove(w)
            if on_done:
                on_done()
            w.deleteLater()
        w.finished.connect(finished)
        w.start()
        return w

    def refresh(self):
        self.reload()
        paths = [m['path'] for m in self._manifests if m.get('status') == 'submitted']
        if not paths:
            return
        for p in paths:
            self._set_server_text(p, '확인 중...')
        self.refresh_btn.setEnabled(False)
        self._start_worker(
            trans_ai.fetch_manifest_server_status, paths,
            on_item=lambda p, res: self._set_server_text(p, server_status_text(res)),
            on_done=lambda: self.refresh_btn.setEnabled(True),
        )

    def _set_server_text(self, path, text):
        self._server_texts[path] = text
        for r, m in enumerate(self._manifests):
            if m.get('path') == path:
                item = self.table.item(r, COL_STATUS_SERVER)
                if item:
                    item.setText(text)
                    item.setToolTip(text)

    def _busy_blocked(self):
        if self._is_busy():
            QMessageBox.information(self, '배치 작업', BUSY_TIP)
            self._update_buttons()
            return True
        return False

    def cancel_selected(self):
        if self._busy_blocked():
            return
        m = self._selected()
        if m is None or m.get('status') != 'submitted':
            return
        text = ('이 배치를 취소할까요?\n\n'
                '- 아직 처리되지 않은 요청은 취소되며 요금이 청구되지 않습니다.\n'
                '- 이미 처리된 요청은 요금이 청구됩니다.\n'
                '- 기록은 "취소됨"이 되고 이어서 받을 수 없습니다.')
        if kind_of(m) == 'glossary':
            if _round_no(m) >= 2:
                text += (f'\n\n지금 진행 중인 {_round_no(m)}회차 배치를 취소합니다. '
                         '용어집은 앞 회차에서 받은 결과도 함께 버려집니다.')
        elif _round_no(m) >= 2:
            text += (f'\n\n지금 진행 중인 {_round_no(m)}회차 배치를 취소합니다. '
                     '앞 회차에서 반영한 결과는 그대로 남습니다.')
        ans = QMessageBox.question(
            self, '배치 취소', text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return
        path = m['path']
        self.cancel_btn.setEnabled(False)
        self.delete_btn.setEnabled(False)
        msgs = []
        self._start_worker(
            trans_ai.cancel_manifest, [path],
            on_item=lambda p, res: msgs.append(str(res)),
            on_done=lambda: self._after_cancel(msgs),
        )

    def _after_cancel(self, msgs):
        if msgs:
            QMessageBox.information(self, '배치 취소', msgs[0])
        self.reload()

    def delete_selected(self):
        if self._busy_blocked():
            return
        m = self._selected()
        if m is None:
            return
        text = '이 배치 기록을 삭제할까요?\n\n삭제한 기록은 되돌릴 수 없습니다.'
        if m.get('status') == 'submitted':
            text += ('\n\n아직 진행 중인 배치입니다. 기록을 지워도 서버의 배치는 계속 실행되어 '
                     '요금이 청구될 수 있고, 앱에서 이어서 받을 수 없게 됩니다.\n'
                     "먼저 '배치 취소'를 하는 것을 권장합니다.")
        ans = QMessageBox.warning(
            self, '기록 삭제', text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            trans_ai.delete_manifest(m['path'])
        except Exception as e:
            QMessageBox.warning(self, '기록 삭제', f'삭제하지 못했습니다: {e}')
        self.reload()

    def _wait_workers(self):
        for w in list(self._workers):
            w.wait()

    def done(self, result):
        self._wait_workers()
        super().done(result)

    def closeEvent(self, event):
        self._wait_workers()
        super().closeEvent(event)
