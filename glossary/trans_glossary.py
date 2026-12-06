import os
import json
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton, QLabel,
    QDialog, QMessageBox, QComboBox, QScrollArea, QWidget, QCheckBox, QApplication
)
from PySide6.QtCore import Qt

from ai import AiTarget
import trans.trans_ai.config as trans_config
from glossary.glossary_jobs import IDLE, BATCH, REALTIME, STOPPING

PHASE_TEXT = {
    BATCH: '배치 결과 기다리는 중',
    REALTIME: '실시간 추출 중',
    STOPPING: '중지 중…',
}

PENDING_STATUS_TEXT = {
    'submitted': '진행 중(결과 대기)',
    'ended': '끝남(결과 받기 전)',
}


class GlossaryAiDialog(QDialog):
    def __init__(self, parent=None, batch_available=False, batch_default=False):
        super().__init__(parent)
        self.setWindowTitle("AI 용어집 추가")
        self.resize(420, 300)
        self.setMinimumSize(380, 270)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("AI 용어집 자동 추출")
        title.setObjectName("dictionaryTitle")
        layout.addWidget(title)

        info = QLabel("전체 원문을 분석하여 일본어 → 한국어 용어집을 자동으로 추출합니다.")
        info.setWordWrap(True)
        layout.addWidget(info)

        percent_layout = QHBoxLayout()
        percent_label = QLabel("분석 비율")
        percent_label.setFixedWidth(100)

        self.percent_combo = QComboBox()
        for value in range(10, 101, 10):
            self.percent_combo.addItem(f"{value}%", value)
        self.percent_combo.setCurrentIndex(1)

        percent_layout.addWidget(percent_label)
        percent_layout.addWidget(self.percent_combo, 1)
        layout.addLayout(percent_layout)

        chunk_layout = QHBoxLayout()
        chunk_label = QLabel("청크 글자수")
        chunk_label.setFixedWidth(100)

        self.chunk_combo = QComboBox()
        for value in range(3000, 35001, 2000):
            self.chunk_combo.addItem(f"{value:,}자", value)

        if self.chunk_combo.itemData(self.chunk_combo.count() - 1) != 35000:
            self.chunk_combo.addItem("35,000자", 35000)

        self.chunk_combo.setCurrentIndex(1)

        chunk_layout.addWidget(chunk_label)
        chunk_layout.addWidget(self.chunk_combo, 1)
        layout.addLayout(chunk_layout)

        self.batch_checkbox = QCheckBox("배치로 추출 (Claude 전용 · 50% 할인 · 보통 몇 분)")
        if batch_available:
            self.batch_checkbox.setChecked(bool(batch_default))
            self.batch_checkbox.setToolTip(
                '1차 추출의 첫 회차를 Claude Message Batches로 한 번에 보냅니다.\n'
                '- 실패한 청크의 재시도와 2차 검증은 지금처럼 실시간으로 합니다.\n'
                '- 용어집 창을 닫아도 추출은 계속됩니다. 결과를 기다리는 중에 중지하면\n'
                '  배치를 취소할지 고를 수 있고, 취소하지 않은 배치는 나중에 이어서 받습니다.'
            )
        else:
            self.batch_checkbox.setChecked(False)
            self.batch_checkbox.setEnabled(False)
            self.batch_checkbox.setToolTip('선택한 모델이 Claude 모델 하나일 때만 쓸 수 있습니다.')
        layout.addWidget(self.batch_checkbox)

        layout.addStretch()

        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)

        cancel_btn = QPushButton("취소")
        cancel_btn.setObjectName("secondaryBtn")
        cancel_btn.setFixedHeight(40)
        cancel_btn.clicked.connect(self.reject)

        start_btn = QPushButton("AI 용어집 추출")
        start_btn.setObjectName("primaryBtn")
        start_btn.setFixedHeight(40)
        start_btn.clicked.connect(self.accept)

        button_layout.addWidget(cancel_btn)
        button_layout.addWidget(start_btn)
        layout.addLayout(button_layout)

    def get_values(self):
        return (
            self.percent_combo.currentData(),
            self.chunk_combo.currentData()
        )

    def use_batch(self):
        return self.batch_checkbox.isEnabled() and self.batch_checkbox.isChecked()


class DictionaryDialog(QDialog):
    def __init__(self, parent=None, title='', dictionary=None, model=None, rpm=5, ai_target=None, concurrency=1,
                 source_path=None, job_manager=None):
        super().__init__(parent)
        self.title = title
        self.dictionary = dictionary if isinstance(dictionary, dict) else {}
        self.rows = []
        self.model = model or trans_config.MODEL_NAME
        self.rpm = rpm
        self.concurrency = concurrency
        self.ai_target = trans_config.AI_TARGET if ai_target is None else ai_target
        self.source_path = source_path if source_path is not None else getattr(parent, 'file_path', '')
        self.job_manager = job_manager if job_manager is not None else getattr(parent, 'glossary_jobs', None)
        self._ai_unsaved_rows = set()
        self._pending_manifest = None
        self.setWindowTitle('용어집 설정')
        self.resize(620, 560)
        self.setMinimumSize(500, 450)
        self.setObjectName('dictionaryDialog')
        self.init_ui()
        self.load_dictionary()
        if self.job_manager is not None:
            self.job_manager.phase_changed.connect(self._on_job_phase_changed)
        self.refresh_pending_manifest()
        self.update_job_state()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(8)

        title_label = QLabel(f"용어집  |  {self.title}")
        title_label.setObjectName('dictionaryTitle')
        title_label.setWordWrap(True)
        header_layout.addWidget(title_label, 1)

        self.count_label = QLabel('0개')
        self.count_label.setObjectName('dictionaryCount')
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(self.count_label)

        layout.addLayout(header_layout)

        self.scroll = QScrollArea()
        self.scroll.setObjectName('dictionaryScroll')
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.container = QWidget()
        self.container.setObjectName('dictionaryContainer')
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(2, 4, 2, 4)
        self.container_layout.setSpacing(7)
        self.container_layout.addStretch()

        self.scroll.setWidget(self.container)
        layout.addWidget(self.scroll, 1)

        self.job_status_label = QLabel('')
        self.job_status_label.setWordWrap(True)
        self.job_status_label.hide()
        layout.addWidget(self.job_status_label)

        self.pending_label = QLabel('')
        self.pending_label.setWordWrap(True)
        self.pending_label.hide()
        layout.addWidget(self.pending_label)

        action_layout = QHBoxLayout()
        action_layout.setSpacing(7)

        add_btn = QPushButton('+ 용어 추가')
        add_btn.setObjectName('dictionaryAdd')
        add_btn.setMinimumHeight(36)
        add_btn.clicked.connect(lambda: self.add_row('', ''))

        self.ai_add_btn = QPushButton('AI 용어집 추가')
        self.ai_add_btn.setObjectName('dictionaryAdd')
        self.ai_add_btn.setMinimumHeight(36)
        self.ai_add_btn.clicked.connect(self.open_ai_glossary_dialog)

        clear_btn = QPushButton('전체 삭제')
        clear_btn.setObjectName('dictionaryAdd')
        clear_btn.setMinimumHeight(36)
        clear_btn.clicked.connect(self.clear_all_rows)

        action_layout.addWidget(add_btn, 1)
        action_layout.addWidget(self.ai_add_btn, 1)
        action_layout.addWidget(clear_btn, 1)
        layout.addLayout(action_layout)

        bottom_layout = QHBoxLayout()
        bottom_layout.setSpacing(8)

        cancel_btn = QPushButton('취소')
        cancel_btn.setObjectName('secondaryBtn')
        cancel_btn.setFixedHeight(40)
        cancel_btn.clicked.connect(self.reject)

        save_btn = QPushButton('저장')
        save_btn.setObjectName('primaryBtn')
        save_btn.setFixedHeight(40)
        save_btn.clicked.connect(self.save_dictionary)

        bottom_layout.addWidget(cancel_btn)
        bottom_layout.addWidget(save_btn)
        layout.addLayout(bottom_layout)

        self.update_count()

    def load_dictionary(self):
        for src, dst in self.dictionary.items():
            self.add_row(src, dst)

    def add_row(self, src='', dst=''):
        row_widget = QWidget()
        row_widget.setObjectName('dictionaryItem')

        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(10, 4, 6, 4)
        row_layout.setSpacing(4)

        source_edit = QLineEdit()
        source_edit.setObjectName('dictionarySource')
        source_edit.setPlaceholderText('일본어')
        source_edit.setText(str(src))

        arrow = QLabel('→')
        arrow.setObjectName('dictionaryArrow')
        arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)

        target_edit = QLineEdit()
        target_edit.setObjectName('dictionaryTarget')
        target_edit.setPlaceholderText('한국어')
        target_edit.setText(str(dst))

        remove_btn = QPushButton('×')
        remove_btn.setObjectName('dictionaryRemove')
        remove_btn.setFixedSize(30, 30)
        remove_btn.clicked.connect(lambda checked=False, widget=row_widget: self.remove_row(widget))

        row_layout.addWidget(source_edit, 1)
        row_layout.addWidget(arrow)
        row_layout.addWidget(target_edit, 1)
        row_layout.addWidget(remove_btn)

        self.container_layout.insertWidget(self.container_layout.count() - 1, row_widget)
        self.rows.append((row_widget, source_edit, target_edit))

        self.update_count()

        if not src and not dst:
            source_edit.setFocus()

        return row_widget

    def remove_row(self, widget):
        for index, row in enumerate(self.rows):
            if row[0] is widget:
                self.rows.pop(index)
                self._ai_unsaved_rows.discard(widget)
                widget.deleteLater()
                self.update_count()
                return

    def clear_all_rows(self):
        if not self.rows:
            return

        result = QMessageBox.question(
            self,
            '전체 삭제',
            f'현재 등록된 용어 {len(self.rows)}개를 모두 삭제하시겠습니까?\n\n이 작업은 저장하기 전까지 실제로 저장되지 않습니다.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )

        if result != QMessageBox.StandardButton.Yes:
            return

        for widget, source_edit, target_edit in self.rows:
            widget.deleteLater()

        self.rows.clear()
        self._ai_unsaved_rows.clear()
        self.update_count()

    def update_count(self):
        count = len(self.rows)
        self.count_label.setText(f'{count}개')

    def _log(self, text):
        parent = self.parent()
        if hasattr(parent, 'log_panel'):
            parent.log_panel.add_log(text)

    def read_source_text(self):
        path = self.source_path
        if not path or not os.path.exists(path):
            return ''

        try:
            if path.lower().endswith('.txt'):
                with open(path, 'r', encoding='utf-8-sig') as f:
                    return f.read()

            if path.lower().endswith('.json'):
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return self.extract_json_source_text(data)

        except Exception as e:
            self._log(f"AI 용어집 원문 읽기 실패: {e}")

        return ''

    def extract_json_source_text(self, data):
        texts = []
        source_keys = {'original', 'source', 'japanese', 'jp', 'raw', 'raw_text', 'source_text', 'original_text', 'text'}

        def walk(value, key_name=''):
            if isinstance(value, dict):
                for key, child in value.items():
                    key_lower = str(key).lower()

                    if (key_lower in source_keys or key_lower.endswith('-j')) and isinstance(child, str):
                        if child.strip():
                            texts.append(child)

                    elif isinstance(child, (dict, list)):
                        walk(child, key_lower)

            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, (dict, list)):
                        walk(child)

        walk(data)

        if texts:
            return '\n'.join(texts)

        return ''

    def save_dictionary(self):
        result = {}

        for widget, source_edit, target_edit in self.rows:
            source = source_edit.text().strip()
            target = target_edit.text().strip()

            if not source and not target:
                continue

            if source and not target:
                QMessageBox.warning(self, '알림', f"'{source}'의 한국어 번역을 입력하세요.")
                source_edit.setFocus()
                return

            if not source:
                QMessageBox.warning(self, '알림', '일본어 용어를 입력하세요.')
                source_edit.setFocus()
                return

            result[source] = target

        self.dictionary = result
        self._ai_unsaved_rows.clear()
        self.accept()

    def reject(self):
        count = len(self._ai_unsaved_rows)
        if count:
            answer = QMessageBox.question(
                self,
                '용어집 닫기',
                f'저장하지 않은 AI 용어 {count}개가 사라집니다. 닫을까요?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        super().reject()

    def open_ai_glossary_dialog(self):
        mgr = self.job_manager
        if mgr is None:
            return

        phase = mgr.phase(self.title)
        if phase == STOPPING:
            return
        if phase != IDLE:
            self.request_stop()
            return

        self.refresh_pending_manifest()
        pending = self._pending_manifest
        if pending:
            choice = self._ask_pending_choice(pending)
            if choice == 'resume':
                self._start_resume(pending)
                return
            if choice != 'new':
                return
            if not self._cancel_pending(pending):
                return

        parent = self.parent()
        if hasattr(parent, 'log_panel'):
            parent.log_panel.reset_time()

        all_text = self.read_source_text()

        if not all_text.strip():
            QMessageBox.warning(self, '알림', '분석할 원문을 찾을 수 없습니다.')
            return

        settings = self._current_model_settings()
        batch_available = self._batch_available(settings)
        batch_default = batch_available and bool(
            getattr(getattr(parent, 'settings_panel', None), 'batch_enabled', False)
        )
        dialog = GlossaryAiDialog(self, batch_available=batch_available, batch_default=batch_default)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        if mgr.is_running(self.title):
            return

        percent, chunk = dialog.get_values()
        mgr.start(
            self.title, self.source_path, all_text, percent, chunk,
            settings['model'], settings['rpm'], settings['ai_target'], settings['concurrency'],
            dialog.use_batch()
        )

    def _current_model_settings(self):
        parent = self.parent()
        getter = getattr(parent, 'active_model_settings', None)
        settings = getter() if callable(getter) else None
        if not settings:
            settings = {
                'model': self.model, 'rpm': self.rpm,
                'ai_target': self.ai_target, 'concurrency': self.concurrency,
            }
        settings = dict(settings)
        settings['model'] = settings.get('model') or trans_config.MODEL_NAME
        if settings.get('ai_target') is None:
            settings['ai_target'] = trans_config.AI_TARGET
        return settings

    def _batch_available(self, settings=None):
        settings = settings or self._current_model_settings()
        models = [m for m in str(settings.get('model') or '').split(',') if m.strip()]
        try:
            return len(models) == 1 and int(settings.get('ai_target')) == int(AiTarget.CLAUDE)
        except (TypeError, ValueError):
            return False

    def request_stop(self):
        mgr = self.job_manager
        phase = mgr.phase(self.title)
        if phase == BATCH:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle('추출 중지')
            box.setText(
                '배치 결과를 기다리는 중입니다.\n\n'
                "- 기다리기만 멈춤: 배치는 서버에서 계속 진행됩니다. 나중에 'AI 용어집 추가'를 누르면 이어서 받습니다.\n"
                '- 배치 취소: 배치를 취소합니다. 아직 처리되지 않은 요청은 요금이 청구되지 않습니다.'
            )
            keep_btn = box.addButton('기다리기만 멈춤', QMessageBox.ButtonRole.AcceptRole)
            cancel_btn = box.addButton('배치 취소', QMessageBox.ButtonRole.DestructiveRole)
            wait_btn = box.addButton('계속 기다리기', QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(wait_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is keep_btn:
                mgr.stop(self.title, cancel_batch=False)
            elif clicked is cancel_btn:
                mgr.stop(self.title, cancel_batch=True)
            return

        if phase == IDLE:
            return
        answer = QMessageBox.question(
            self,
            '추출 중지',
            'AI 용어집 추출을 중지할까요?\n지금까지 추출한 용어는 추가되지 않습니다.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer == QMessageBox.StandardButton.Yes:
            mgr.stop(self.title)

    def _ask_pending_choice(self, pending):
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle('진행 중인 AI 용어집 배치')
        status = pending.get('status', '')
        status_text = PENDING_STATUS_TEXT.get(status, str(status or ''))
        try:
            round_no = int(pending.get('round') or 1)
        except (TypeError, ValueError):
            round_no = 1
        if round_no >= 2:
            status_text += f" · {round_no}회차(실패한 청크 재시도)"
        text = (
            '이 작품에 아직 받지 않은 AI 용어집 배치가 있습니다.\n\n'
            f"모델: {pending.get('model', '')}\n"
            f"요청 수: {pending.get('chunk_count', '')}\n"
            f"제출 시각: {_time_text(pending.get('created_at'))}\n"
            f"상태: {status_text}"
        )
        if status == 'ended':
            text += "\n\n서버 처리가 이미 끝났습니다. '이어서 받기'를 누르면 기다리지 않고 바로 결과를 받습니다."
        if pending.get('source_changed'):
            text += '\n\n제출한 뒤 원문이 바뀌었습니다. 이어서 받으면 예전 원문의 용어가 들어옵니다.'
        box.setText(text)
        resume_btn = box.addButton('이어서 받기', QMessageBox.ButtonRole.AcceptRole)
        new_btn = box.addButton('배치 취소 후 새로 추출', QMessageBox.ButtonRole.DestructiveRole)
        box.addButton('취소', QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(resume_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is resume_btn:
            return 'resume'
        if clicked is new_btn:
            return 'new'
        return None

    def _cancel_pending(self, pending):
        from glossary import glossary_batch as gb
        path = pending['path']
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            import trans.trans_ai as trans_ai
            message = trans_ai.cancel_manifest(path)
        except Exception as e:
            message = f'배치를 취소하지 못했습니다: {e}'
        finally:
            QApplication.restoreOverrideCursor()
        if message:
            self._log(f"[AI 용어집] {message}")

        try:
            status = gb.glossary_manifest_status(path)
        except Exception as e:
            QMessageBox.warning(self, 'AI 용어집', f'배치 기록을 읽지 못했습니다: {e}')
            return False

        done = status not in ('submitted', 'ended')
        if not done and status == 'ended':
            answer = QMessageBox.question(
                self,
                'AI 용어집',
                '이미 끝난 배치입니다(요금은 이미 청구되었습니다). 결과를 버리고 새로 추출할까요?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if answer == QMessageBox.StandardButton.Yes:
                done = gb.mark_glossary_manifest_canceled(path, '결과를 버리고 새로 추출했습니다.', self._log)
                if not done:
                    QMessageBox.warning(self, 'AI 용어집', '배치 기록을 바꾸지 못했습니다.')
        elif not done:
            QMessageBox.warning(self, 'AI 용어집', message or '배치를 취소하지 못했습니다.')

        self.refresh_pending_manifest()
        self.update_job_state()
        return done

    def _start_resume(self, pending):
        parent = self.parent()
        if hasattr(parent, 'log_panel'):
            parent.log_panel.reset_time()
        settings = self._current_model_settings()
        model = pending.get('model') or settings['model']
        self.job_manager.start(
            self.title, self.source_path, self.read_source_text(),
            pending.get('paserent'), pending.get('chunk_size'),
            model, settings['rpm'], int(AiTarget.CLAUDE), settings['concurrency'],
            True, resume_manifest_path=pending['path']
        )

    def refresh_pending_manifest(self):
        self._pending_manifest = None
        mgr = self.job_manager
        if mgr is None or mgr.is_running(self.title) or not self.title:
            return
        try:
            from glossary.glossary_batch import find_pending_glossary_manifest
            source_text = None
            if self.source_path and not self.source_path.lower().endswith('.txt'):
                source_text = self.read_source_text()
            self._pending_manifest = find_pending_glossary_manifest(
                self.title, self.source_path, source_text=source_text)
        except Exception:
            self._pending_manifest = None

    def update_job_state(self):
        mgr = self.job_manager
        phase = mgr.phase(self.title) if mgr is not None else IDLE

        if phase == IDLE:
            self.ai_add_btn.setText('AI 용어집 추가')
            self.ai_add_btn.setEnabled(mgr is not None)
        elif phase == STOPPING:
            self.ai_add_btn.setText('중지 중…')
            self.ai_add_btn.setEnabled(False)
        else:
            self.ai_add_btn.setText('추출 중지')
            self.ai_add_btn.setEnabled(True)

        status = PHASE_TEXT.get(phase, '')
        self.job_status_label.setText(f"AI 용어집: {status}" if status else '')
        self.job_status_label.setVisible(bool(status))

        pending = self._pending_manifest if phase == IDLE else None
        if pending:
            text = (f"진행 중인 AI 용어집 배치가 있습니다 (제출 {_time_text(pending.get('created_at'))}). "
                    "'AI 용어집 추가'를 누르면 이어서 받을 수 있습니다.")
            if pending.get('source_changed'):
                text += ' 원문이 바뀌었습니다.'
            self.pending_label.setText(text)
        self.pending_label.setVisible(bool(pending))

    def _on_job_phase_changed(self, title, phase):
        if title != self.title:
            return
        if phase == IDLE:
            self.refresh_pending_manifest()
        self.update_job_state()

    def apply_ai_glossary(self, glossary):
        existing = {source_edit.text().strip() for _, source_edit, _ in self.rows}
        added = 0
        skipped = 0

        for source, target in glossary.items():
            source = str(source).strip()
            target = str(target).strip()

            if not source or not target:
                continue

            if source in existing:
                skipped += 1
                continue

            widget = self.add_row(source, target)
            self._ai_unsaved_rows.add(widget)
            existing.add(source)
            added += 1

        self._log(f"[AI 용어집] 추출 완료: {len(glossary)}개 / 추가: {added}개 / 기존 용어: {skipped}개")

        message = f"AI 용어집 추출이 완료되었습니다.\n\n추출: {len(glossary)}개\n새로 추가: {added}개\n기존 용어: {skipped}개"
        if added:
            message += "\n\n새로 추가한 용어는 '저장'을 눌러야 반영됩니다."
        QMessageBox.information(self, 'AI 용어집 완료', message)
        return added, skipped


def _time_text(value):
    text = str(value or '').replace('T', ' ')
    return text[:16] if len(text) >= 16 else text