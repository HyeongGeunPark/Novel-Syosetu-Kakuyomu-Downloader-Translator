import threading
import uuid
from PySide6.QtCore import Qt
from ai.models.playground import PlaygroundModel
from PySide6.QtWidgets import (
    QDialog, QWidget, QSizePolicy, QProgressBar, QMessageBox, QLabel, QVBoxLayout
)

from system.data import open_folder, load_data, save_data
from main.thread_pyqt import TranslateThread, trans_ai
from glossary.trans_glossary import DictionaryDialog
from glossary.glossary_jobs import GlossaryJobManager, REALTIME
from .model_utils import TARGET_NAMES

from .elided_label import ElidedLabel
from .ui_factory import create_layout, create_button, create_label
from .log_panel import LogPanel
from .batch_jobs_dialog import BatchJobsDialog, STATUS_TEXT as BATCH_STATUS_TEXT
from .file_panel import FilePanel
from .model_panel import ModelPanel
from .settings_panel import SettingsPanel
from .settings_service import (
    load_app_settings, save_app_settings, save_app_preset, load_app_preset
)


class TranslateDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_trans = False
        self.is_stop = False
        self.is_stop_i = False
        self.file_path = ''
        self.file_title = ''
        self.file_entries = []
        self.current_dictionary = {}
        self.global_dictionary = {}
        self.dictionaries_by_title = {}
        self.dict_dialogs = {}
        self.thread = None
        self.current_run_id = None
        self.glossary_jobs = GlossaryJobManager(self)

        self.setWindowTitle('AI 번역')
        self.resize(1000, 750)
        self.setMinimumSize(800, 670)
        self.setAcceptDrops(True)

        self.init_ui()
        self.connect_signals()
        self.load_settings()

    def init_ui(self):
        root = create_layout('v', (14, 14, 14, 14), 10, self)

        self.file_panel = FilePanel(self)
        root.addWidget(self.file_panel)

        main = create_layout('h', spacing=14)

        left = QWidget()
        left.setObjectName('no_back-leftWidget')
        ll = create_layout('v', spacing=8, parent=left)

        self.model_panel = ModelPanel(left)
        ll.addWidget(self.model_panel)

        self.settings_panel = SettingsPanel(left)
        self.settings_panel.set_model_panel(self.model_panel)
        ll.addWidget(self.settings_panel, 1)
        ll.addWidget(create_button('설정 전체 저장', self.save_settings))

        right = QWidget()
        right.setObjectName('no_back-rightWidget')
        rl = create_layout('v', spacing=6, parent=right)

        row = create_layout('h')
        self.status_label = ElidedLabel('파일을 선택하세요.')
        self.status_label.setMaximumWidth(int(self.width() * 0.4))
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row.addWidget(self.status_label, 1)

        self.percent_label = create_label('0%')
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.percent_label)
        rl.addLayout(row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        rl.addWidget(self.progress_bar)

        self.log_panel = LogPanel(right)
        rl.addWidget(self.log_panel, 1)

        main.addWidget(left, 5)
        main.addWidget(right, 6)
        root.addLayout(main, 1)

        self.start_btn = create_button('번역 시작', self.start_translate, 'primaryBtn', 42)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.batch_jobs_btn = create_button('배치 작업', self.open_batch_jobs, 'secondaryBtn', 42, 110)
        self.batch_jobs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.batch_jobs_dialog = None
        start_row = create_layout('h', spacing=8)
        start_row.addWidget(self.start_btn, 1)
        start_row.addWidget(self.batch_jobs_btn)
        root.addLayout(start_row)

        self.apply_ui_style()

    def open_batch_jobs(self):
        dlg = self.batch_jobs_dialog
        if dlg is None:
            dlg = BatchJobsDialog(self, is_busy=lambda: self.is_trans or self.glossary_jobs.is_running())
            dlg.finished.connect(lambda *_: setattr(self, 'batch_jobs_dialog', None))
            self.batch_jobs_dialog = dlg
        else:
            dlg.reload()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def connect_signals(self):
        self.model_panel.set_settings_panel(self.settings_panel)
        self.file_panel.files_selected.connect(self.on_files_selected)
        self.settings_panel.params_changed.connect(self.model_panel.update_active_model)

        default_edit = self.settings_panel.api_edits.get(trans_ai.AI_TARGET)
        if default_edit:
            default_edit.textChanged.connect(lambda v: trans_ai.set_api_key(v) if v else None)

        self.settings_panel.dictionary_btn.clicked.connect(self.open_dictionary_dialog)
        self.settings_panel.preset_save_btn.clicked.connect(self.save_preset)
        self.settings_panel.preset_load_btn.clicked.connect(self.load_preset)

        self.model_panel.log_requested.connect(self.log_panel.add_log)
        self.settings_panel.log_requested.connect(self.log_panel.add_log)
        self.model_panel.status_requested.connect(self.status_label.setText)

        self.glossary_jobs.log.connect(self.on_glossary_job_log)
        self.glossary_jobs.chunk_event.connect(self.log_panel.handle_chunk_event)
        self.glossary_jobs.finished.connect(self.on_glossary_job_finished)

    def apply_ui_style(self):
        self.setAutoFillBackground(False)
        self.settings_panel.setAutoFillBackground(False)
        for i in range(self.settings_panel.count()):
            page = self.settings_panel.widget(i)
            if page is not None:
                page.setAutoFillBackground(False)

        self.model_panel.model_list_container.setAutoFillBackground(False)
        self.model_panel.model_scroll.setAutoFillBackground(False)
        self.log_panel.log_edit.setAutoFillBackground(False)
        self.log_panel.log_edit.viewport().setAutoFillBackground(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.status_label.setMaximumWidth(int(self.width() * 0.4))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile().lower() for u in event.mimeData().urls()]
            if any(p.endswith(('.txt', '.json')) for p in paths):
                event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            paths = [u.toLocalFile() for u in urls if u.toLocalFile().lower().endswith(('.txt', '.json'))]
            if paths:
                self.file_panel.set_files(paths)

    def set_file(self, path):
        self.file_panel.set_file(path)

    def on_files_selected(self, entries):
        self.file_entries = list(entries or [])
        if not self.file_entries:
            return

        first = self.file_entries[0]
        self.file_path = first['path']
        self.file_title = first['title']

        if len(self.file_entries) == 1:
            if self.file_title:
                self.status_label.setText(f"{first['kind']}  ·  {self.file_title}")
            else:
                self.status_label.setText(first['kind'])
            self.log_panel.add_log(f"파일 선택: {first['path']}")
            self.log_panel.add_log(f"작업 방식: {first['kind']}")
            if self.file_title:
                self.log_panel.add_log(f"작품명 감지: {self.file_title}")
            else:
                self.log_panel.add_log('작품명을 찾지 못했습니다.')
        else:
            self.status_label.setText(f"다중 번역  ·  {len(self.file_entries)}개 파일")
            self.log_panel.add_log(f"다중 파일 선택 ({len(self.file_entries)}개):")
            for e in self.file_entries:
                t_disp = e['title'] or '작품명 미정'
                self.log_panel.add_log(f" - {e['path']} ({e['kind']} / {t_disp})")

        self.load_dictionary_for_title()

        if len(self.file_entries) == 1:
            if self.current_dictionary:
                self.log_panel.add_log(f"용어집 자동 선택: {len(self.current_dictionary)}개")
            else:
                self.log_panel.add_log('해당 작품에 등록된 용어집이 없습니다.')

    def load_dictionary_for_title(self):
        data = load_data()
        dictionary = data.get('dictionary', {}) if isinstance(data, dict) else {}
        if not isinstance(dictionary, dict):
            dictionary = {}
        global_dict = data.get('global_dictionary', {}) if isinstance(data, dict) else {}
        self.global_dictionary = dict(global_dict) if isinstance(global_dict, dict) else {}

        self.dictionaries_by_title = {}
        unique_titles = []
        seen_titles = set()
        for e in (self.file_entries or [{'title': self.file_title}]):
            t = e.get('title', '')
            if t not in seen_titles:
                seen_titles.add(t)
                unique_titles.append(t)

        titles_info = []
        for t in unique_titles:
            d = dictionary.get(t, {}) if t else {}
            if not isinstance(d, dict):
                d = {}
            self.dictionaries_by_title[t] = dict(d)
            titles_info.append((t, len(d)))

        self.current_dictionary = dict(self.dictionaries_by_title.get(self.file_title, {}))
        self.settings_panel.set_dictionary_titles(titles_info, self.open_dictionary_dialog)

    def active_model_settings(self):
        settings = {'model': '', 'rpm': 15, 'concurrency': 1, 'ai_target': trans_ai.AI_TARGET}
        if 0 <= self.model_panel.active_model_index < len(self.model_panel.selected_models):
            m = self.model_panel.selected_models[self.model_panel.active_model_index]
            settings['model'] = m.get('model', '')
            settings['rpm'] = int(m.get('rpm', 15))
            settings['concurrency'] = int(m.get('concurrency', 1))
            settings['ai_target'] = m.get('ai_target', trans_ai.AI_TARGET)
        return settings

    def source_path_for_title(self, title):
        for e in self.file_entries:
            if title and e.get('title') == title:
                return e.get('path', '')
        return self.file_path

    def open_dictionary_dialog(self, target_title=None, source_path=None):
        title = self.file_title if (target_title is None or target_title is False) else target_title
        if not title:
            QMessageBox.warning(self, '알림', '먼저 번역할 파일을 선택하세요.\nTXT 파일은 첫 줄을 작품명으로 사용합니다.')
            return None

        settings = self.active_model_settings()
        if not source_path:
            source_path = self.glossary_jobs.source_path(title) or self.source_path_for_title(title)

        try:
            old_dlg = self.dict_dialogs.get(title)
            if old_dlg is not None:
                try:
                    if old_dlg.isVisible():
                        old_dlg.raise_()
                        old_dlg.activateWindow()
                        return old_dlg
                except RuntimeError:
                    pass

            if title in self.dictionaries_by_title:
                cur_dict = dict(self.dictionaries_by_title.get(title, {}))
            else:
                saved = (load_data() or {}).get('dictionary', {})
                cur_dict = dict(saved.get(title, {})) if isinstance(saved, dict) and isinstance(saved.get(title), dict) else {}
            dialog = DictionaryDialog(
                self, title, cur_dict, settings['model'], settings['rpm'],
                ai_target=settings['ai_target'], concurrency=settings['concurrency'],
                source_path=source_path, job_manager=self.glossary_jobs
            )
            dialog.setModal(False)
            dialog.setWindowModality(Qt.WindowModality.NonModal)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            self.dict_dialogs[title] = dialog

            def _on_accepted(dlg=dialog, t=title):
                new_dict = dict(dlg.dictionary)
                self.dictionaries_by_title[t] = new_dict
                if t == self.file_title:
                    self.current_dictionary = new_dict
                data = load_data()
                if not isinstance(data.get('dictionary'), dict):
                    data['dictionary'] = {}
                data['dictionary'][t] = new_dict
                save_data(data)
                self.settings_panel.update_dictionary_title_count(t, len(new_dict))
                self.log_panel.add_log(f"용어집 저장 완료: {t} ({len(new_dict)}개)")

            def _on_destroyed(t=title, dlg=dialog):
                if self.dict_dialogs.get(t) is dlg:
                    self.dict_dialogs.pop(t, None)

            dialog.accepted.connect(_on_accepted)
            dialog.destroyed.connect(_on_destroyed)
            dialog.show()
            return dialog
        except NameError:
            return None

    def on_glossary_job_log(self, title, text):
        if len(self.glossary_jobs.titles()) > 1:
            text = f"{title}: {text}"
        self.log_panel.add_log(f"[AI 용어집] {text}")

    def _open_dictionary_dialog_for(self, title):
        dlg = self.dict_dialogs.get(title)
        try:
            if dlg is not None and dlg.isVisible():
                return dlg
        except RuntimeError:
            pass
        return None

    def on_glossary_job_finished(self, title, glossary, error, stopped, source_path):
        if stopped:
            self.log_panel.add_log(f"[AI 용어집] 추출을 중지했습니다: {title}")
            return

        dlg = self._open_dictionary_dialog_for(title)
        if error:
            self.log_panel.add_log(f"[AI 용어집] 추출 실패: {error}")
            QMessageBox.critical(dlg or self, 'AI 용어집 오류', error)
            return

        if not glossary:
            self.log_panel.add_log('[AI 용어집] 추출된 용어가 없습니다.')
            QMessageBox.information(dlg or self, 'AI 용어집', '추출된 용어가 없습니다.')
            return

        if dlg is None:
            dlg = self.open_dictionary_dialog(title, source_path=source_path or None)
        if dlg is None:
            self.log_panel.add_log(f"[AI 용어집] 용어집 창을 열지 못해 결과 {len(glossary)}개를 반영하지 못했습니다.")
            return
        try:
            dlg.raise_()
            dlg.activateWindow()
        except RuntimeError:
            pass
        dlg.apply_ai_glossary(glossary)

    def close_batch_jobs_dialog(self):
        dlg = self.batch_jobs_dialog
        self.batch_jobs_dialog = None
        if dlg is None:
            return
        try:
            dlg.close()
        except RuntimeError:
            pass

    def confirm_close_glossary_jobs(self, wait_ms=10000):
        jobs = self.glossary_jobs
        if not jobs.is_running():
            return True
        if any(jobs.phase(t) == REALTIME for t in jobs.titles()):
            answer = QMessageBox.question(
                self, '용어집 추출 중',
                '용어집 추출 중입니다. 중지하고 닫을까요?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
            if not jobs.is_running():
                return True

        jobs.stop_all(cancel_batch=False)
        waiting = QDialog(self)
        waiting.setWindowTitle('닫는 중…')
        waiting.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        waiting.setModal(True)
        lay = QVBoxLayout(waiting)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.addWidget(QLabel('AI 용어집 추출을 멈추는 중입니다.\n진행 중인 요청이 끝나면 닫힙니다.'))
        waiting.show()
        try:
            done = jobs.shutdown(wait_ms)
        finally:
            waiting.hide()
            waiting.deleteLater()
        if not done:
            self.log_panel.add_log('[AI 용어집] 진행 중인 요청이 아직 끝나지 않아, 끝나는 대로 정리합니다.')
        return True

    def close_for_quit(self):
        self.close_batch_jobs_dialog()
        if self.isVisible() and not self.close():
            return False
        # 종료할 때는 스레드가 끝날 때까지 기다려야 한다(실행 중인 QThread가 지워지면 프로그램이 중단된다).
        return self.confirm_close_glossary_jobs(wait_ms=None)

    def load_settings(self):
        load_app_settings(
            self.settings_panel, self.model_panel,
            self.status_label.setText, self.log_panel.add_log
        )

    def save_settings(self):
        if not save_app_settings(self.settings_panel, self.model_panel, self.log_panel.add_log):
            QMessageBox.warning(self, '알림', '모델 설정을 확인하세요.')
            return False
        return True

    def save_preset(self):
        if not save_app_preset(self.settings_panel, self.model_panel, self.log_panel.add_log):
            QMessageBox.warning(self, '알림', '프리셋 이름과 최소 하나의 모델을 확인하세요.')

    def load_preset(self):
        load_app_preset(self.settings_panel, self.model_panel, self, self.log_panel.add_log)

    def start_translate(self):
        if self.is_trans and not self.is_stop:
            self.stop_trans()
            return
        elif self.is_trans and not self.is_stop_i:
            self.stop_trans_i()
            return

        if not self.file_path:
            QMessageBox.warning(self, '알림', 'TXT 또는 JSON 파일을 선택하세요.')
            return

        model_configs = self.model_panel.get_model_configs()
        if not model_configs:
            QMessageBox.warning(self, '알림', '최소 하나의 모델을 추가하세요.')
            return

        try:
            max_chars = int(self.settings_panel.chars_combo.currentText())
        except ValueError:
            QMessageBox.warning(self, '알림', '설정 값이 올바르지 않습니다.')
            return

        if not self.save_settings():
            return

        model_names = ','.join(x['model'] for x in model_configs)
        rpms = tuple(x['rpm'] for x in model_configs)
        temperatures = tuple(x['temperature'] for x in model_configs)
        concurrencies = tuple(x['concurrency'] for x in model_configs)
        br_starts = tuple(x['br_start'] for x in model_configs)
        isno_xs = tuple(x['isno_x'] for x in model_configs)
        thinking_budgets = tuple(x.get('thinking_budget', '기본값') for x in model_configs)
        ai_targets = tuple(x.get('ai_target', 0) for x in model_configs)
        is_multi = len(self.file_entries) > 1
        if is_multi:
            if self.settings_panel.glossary_enabled:
                dict_data = {}
                for t, d in self.dictionaries_by_title.items():
                    merged = dict(self.global_dictionary)
                    merged.update(d)
                    dict_data[t] = merged
            else:
                dict_data = {}
            target_arg = [{'path': e['path'], 'title': e['title']} for e in self.file_entries]
        else:
            if self.settings_panel.glossary_enabled:
                dict_data = dict(self.global_dictionary)
                dict_data.update(self.current_dictionary)
            else:
                dict_data = {}
            target_arg = self.file_path

        batch_opts = None
        if self.settings_panel.batch_enabled:
            is_json = (not is_multi) and self.file_path.lower().endswith('.json')
            reason = trans_ai.batch_unsupported_reason(model_names, ai_targets, br_starts, is_multi, is_json)
            if reason:
                answer = QMessageBox.question(
                    self, '배치로 번역할 수 없음',
                    f'{reason}\n\n배치 없이 실시간으로 번역할까요?'
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            else:
                pending = trans_ai.find_pending_manifest(self.file_path, max_chars)
                if pending:
                    box = QMessageBox(self)
                    box.setIcon(QMessageBox.Icon.Question)
                    box.setWindowTitle('진행 중인 배치 발견')
                    p_status = pending.get('status')
                    lines = [
                        '이 파일에 대해 아직 끝나지 않은 배치가 있습니다.\n',
                        f"작품명: {pending.get('title', '')}",
                        f"모델: {pending.get('model', '')}",
                        f"청크 수: {pending.get('chunk_count', '')}",
                        f"제출 시각: {pending.get('created_at', '')}",
                        f"상태: {BATCH_STATUS_TEXT.get(p_status, str(p_status or ''))}",
                    ]
                    try:
                        if int(pending.get('round') or 1) >= 2:
                            lines.append(f"회차: {int(pending['round'])}")
                    except (TypeError, ValueError):
                        pass
                    on_server = p_status not in ('retry_pending', 'applied')
                    resume_label = '이어서 기다리기' if on_server else '이어서 진행'
                    if p_status == 'retry_pending':
                        resume_desc = '실패한 청크를 배치로 한 번 더 제출하고 결과를 받아 반영합니다.'
                    elif p_status == 'applied':
                        resume_desc = '배치 결과는 이미 반영했습니다. 남은 청크를 실시간으로 이어서 번역합니다.'
                    else:
                        resume_desc = '이 배치의 결과를 받아 반영합니다(이미 끝났으면 바로 반영).'
                    lines += [
                        '',
                        f'- {resume_label}: {resume_desc}',
                        '- 배치 취소 후 새로 제출: 진행 중이면 취소하고 새로 제출합니다. '
                        '이미 끝난 배치면 취소하지 않고 결과를 반영한 뒤 남은 청크만 처리합니다.'
                        if on_server else
                        '- 배치 취소 후 새로 제출: 이 기록을 닫고 남은 청크를 새 배치로 제출합니다.',
                        '- 배치 없이 실시간 번역: 이 배치는 서버에서 계속 처리되어 요금이 청구됩니다. '
                        "쓰지 않을 배치라면 '배치 작업' 창에서 취소하세요."
                        if on_server else
                        '- 배치 없이 실시간 번역: 남은 청크를 실시간으로 번역합니다.',
                    ]
                    box.setText('\n'.join(lines))
                    resume_btn = box.addButton(resume_label, QMessageBox.ButtonRole.AcceptRole)
                    cancel_btn = box.addButton('배치 취소 후 새로 제출', QMessageBox.ButtonRole.DestructiveRole)
                    realtime_btn = box.addButton('배치 없이 실시간 번역', QMessageBox.ButtonRole.ActionRole)
                    box.addButton('취소', QMessageBox.ButtonRole.RejectRole)
                    box.setDefaultButton(resume_btn)
                    box.exec()
                    clicked = box.clickedButton()
                    if clicked is resume_btn:
                        batch_opts = {'resume_manifest_path': pending['path']}
                    elif clicked is cancel_btn:
                        batch_opts = {'cancel_manifest_path': pending['path']}
                    elif clicked is realtime_btn:
                        batch_opts = None
                    else:
                        return
                else:
                    batch_opts = {}

        self.is_trans = True
        self.is_stop = False
        self.is_stop_i = False
        self.start_btn.setText('번역 중지')
        self.progress_bar.setValue(0)
        self.percent_label.setText('0%')

        self.log_panel.reset_time()
        self.log_panel.add_log('')
        self.log_panel.add_log('=' * 55)
        self.log_panel.add_log('번역 시작')

        for i, config in enumerate(model_configs, 1):
            t_name = TARGET_NAMES.get(config.get('ai_target', 0), 'AI')
            censor_state = "건너뜀" if config['isno_x'] else "적용"
            self.log_panel.add_log(
                f"모델 {i}: [{t_name}] {config['model']} / RPM {config['rpm']} / Temp {config['temperature']} / "
                f"동시 {config['concurrency']} / 분할시작 {config['br_start']} / 검열: {censor_state} / "
                f"추론: {config.get('thinking_budget', '기본값')}"
            )

        if is_multi:
            self.log_panel.add_log(f"다중 번역 대상: {len(self.file_entries)}개 파일")
        else:
            self.log_panel.add_log(f"작품명: {self.file_title}")
        self.log_panel.add_log(f"청크 글자수: {max_chars}")
        self.log_panel.add_log('용어집: ' + ('활성' if self.settings_panel.glossary_enabled else '비활성'))
        if batch_opts is not None:
            if 'resume_manifest_path' in batch_opts:
                self.log_panel.add_log('배치: 이전 배치 이어서 기다리기')
            elif 'cancel_manifest_path' in batch_opts:
                self.log_panel.add_log('배치: 이전 배치 취소 후 새로 제출')
            else:
                self.log_panel.add_log('배치: 새로 제출')
        self.log_panel.add_log('=' * 55)

        self.current_run_id = uuid.uuid4().hex[:10]

        thread_kwargs = {
            'session_id': self.current_run_id,
            'dicts': dict_data,
            'check': self.get_out,
            'check_i': self.get_out_i,
            'br_start': br_starts,
            'isno_x': isno_xs,
            'thinking_budget': thinking_budgets,
            'batch': batch_opts,
        }

        try:
            self.thread = TranslateThread(
                target_arg,
                model_names,
                rpms,
                temperatures,
                concurrencies,
                max_chars,
                ai_target=ai_targets,
                **thread_kwargs
            )
            self.thread.progress_changed.connect(self.update_progress)
            self.thread.log_changed.connect(self.log_panel.add_log)
            self.thread.chunk_changed.connect(self.log_panel.handle_chunk_event)
            self.thread.finished_signal.connect(self.on_finished)
            self.thread.start()
        except NameError:
            self.log_panel.add_log('TranslateThread 실행 실패: 모듈을 찾을 수 없습니다.')
            self.is_trans = False
            self.start_btn.setText('번역 시작')

    def stop_trans(self):
        if not self.is_trans:
            return
        self.is_stop = True
        self.log_panel.add_log('중지: 번역 중지 요청 중... 작업 종료 후 중지')
        self.start_btn.setText('중지 중... (다시 누를 시 강제 번역 종료)')

    def stop_trans_i(self):
        if not self.is_trans:
            return
        self.is_stop_i = True
        self.log_panel.add_log('중지: 번역 강제 중지 요청 중...')
        self.start_btn.setEnabled(False)
        self.start_btn.setText('중지 중...')
        run_id = self.current_run_id
        if run_id:
            threading.Thread(target=PlaygroundModel.force_stop_session, args=(run_id,), daemon=True).start()

    def get_out(self):
        return self.is_stop

    def get_out_i(self):
        return self.is_stop_i

    def update_progress(self, done, total, message):
        total = max(int(total), 1)
        done = min(int(done), total)
        percent = int(done * 100 / total)

        self.progress_bar.setValue(percent)
        self.percent_label.setText(f"{percent}%")
        self.status_label.setText(str(message))

    def on_finished(self, success, message, output_dir):
        self.start_btn.setEnabled(True)
        self.start_btn.setText('번역 시작')
        self.is_trans = False
        self.is_stop = False
        self.is_stop_i = False
        run_id = self.current_run_id
        self.current_run_id = None
        if run_id:
            threading.Thread(target=PlaygroundModel.close_session, args=(run_id,), daemon=True).start()

        if success:
            self.progress_bar.setValue(100)
            self.percent_label.setText('100%')
            self.status_label.setText(message)
            self.log_panel.add_log('번역이 정상적으로 완료되었습니다.')
            QMessageBox.information(self, '번역 완료', message)

            if output_dir:
                try:
                    open_folder(output_dir)
                except Exception:
                    pass
        else:
            self.status_label.setText('번역 실패')
            self.log_panel.add_log(f"번역 실패: {message}")
            QMessageBox.critical(self, '번역 오류', message)

    def closeEvent(self, event):
        if self.is_trans:
            QMessageBox.critical(
                self,
                '종료 거부',
                '현재 번역 작업 중 입니다.\n종료를 거부 합니다. 번역 중지 혹은 번역 완료 후 종료 해 주세요.'
            )
            event.ignore()
        elif not self.confirm_close_glossary_jobs():
            event.ignore()
        else:
            self.close_batch_jobs_dialog()
            run_id = self.current_run_id
            self.current_run_id = None
            if run_id:
                threading.Thread(target=PlaygroundModel.close_session, args=(run_id,), daemon=True).start()
            threading.Thread(target=PlaygroundModel.close_session, args=('shared',), daemon=True).start()
            self.save_settings()
            super().closeEvent(event)