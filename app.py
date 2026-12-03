from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from threading import Event

from PySide6.QtCore import QEvent, QLibraryInfo, QObject, QRunnable, QSettings, QSignalBlocker, Qt, QThreadPool, QTranslator, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QSizePolicy, QSplitter,
    QTabBar, QTabWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from profile_charts import AnalysisPage, Capture, EventAnchor, pg
from profile_data import (
    CATEGORY_ORDER, KEY_METRICS, FieldKey, LoadCancelled, ProfileData, field_category, field_description, field_label,
    is_capture_file, load_profile,
)
from profile_i18n import LANGUAGES, language, set_language, tr
from profile_regression import GROUPS, RegressionPage
from profile_reports import comparison_report, export_comparison
from profile_sessions import (
    SESSION_FILTER, SESSION_SUFFIX, Session, SessionImport, file_reference, read_session, write_session,
)
from profile_tables import FrameGrid, TextModel, action_button, plain_label, text_table


APP_TITLE = "Unreal CSV Profile Analyzer"
FILE_ROLE = Qt.ItemDataRole.UserRole
FILE_DIALOG_OPTIONS = QFileDialog.Option.DontUseNativeDialog


def apply_qt_language(code: str) -> None:
    set_language(code)
    application = QApplication.instance()
    previous = getattr(application, "_analyzer_translator", None)
    if previous is not None:
        application.removeTranslator(previous)
        previous.deleteLater()
    application._analyzer_translator = None
    if language() == "zh_CN":
        translation = QTranslator(application)
        directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if translation.load("qtbase_zh_CN", directory):
            application.installTranslator(translation)
            application._analyzer_translator = translation


def file_stamp(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_mtime_ns, info.st_size, info.st_ino


class WorkerSignals(QObject):
    finished = Signal(str, object)
    failed = Signal(str, str)
    progress = Signal(str, int)
    cancelled = Signal(str)


class LoadWorker(QRunnable):
    def __init__(self, identifier: str, path: Path, appearance: int):
        super().__init__()
        self.identifier = identifier
        self.path = path
        self.appearance = appearance
        self.signals = WorkerSignals()
        self.stop = Event()

    def run(self) -> None:
        try:
            before = file_stamp(self.path)
            profile = load_profile(self.path, progress=lambda rows: self.signals.progress.emit(self.identifier, rows),
                                   cancelled=self.stop.is_set)
            if file_stamp(self.path) != before:
                raise ValueError(tr("文件在读取期间发生变化。录制结束后请重新读取。"))
        except LoadCancelled:
            self.signals.cancelled.emit(self.identifier)
        except Exception as error:
            self.signals.failed.emit(self.identifier, str(error) or type(error).__name__)
        else:
            self.signals.finished.emit(self.identifier, Capture(self.identifier, profile, self.appearance, before))


class HistoryPanel(QFrame):
    openRequested = Signal(str)
    compareRequested = Signal(object)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.setObjectName("historyPanel")
        self.settings = settings
        self.entries = self._load_entries()
        self.collapsed = False
        self.setFixedWidth(214)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 11, 10, 10)
        header = QHBoxLayout()
        self.title = plain_label(tr("打开过的文件"), "panelTitle")
        self.toggle = action_button("‹", self.toggle_collapsed)
        self.toggle.setToolTip(tr("收起历史文件"))
        header.addWidget(self.title)
        header.addStretch(1)
        header.addWidget(self.toggle)
        layout.addLayout(header)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(15)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.itemDoubleClicked.connect(self._open_item)
        self.tree.itemSelectionChanged.connect(self._update_button)
        layout.addWidget(self.tree, 1)
        self.compare = action_button(tr("将选中文件加入对比"), self._compare)
        self.compare.setToolTip(tr("可按住 Ctrl 多选，也可按住 Shift 选择连续文件。"))
        layout.addWidget(self.compare)
        self.rebuild()

    def _load_entries(self) -> list[dict[str, str]]:
        try:
            value = json.loads(self.settings.value("recentFiles", "[]"))
        except (TypeError, ValueError):
            return []
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict) and isinstance(item.get("path"), str)
                and item["path"]][:40]

    def add_file(self, path: Path) -> None:
        normalized = str(path)
        self.entries = [item for item in self.entries if os.path.normcase(item["path"]) != os.path.normcase(normalized)]
        self.entries.insert(0, {"path": normalized, "opened": datetime.now().isoformat(timespec="seconds")})
        self.entries = self.entries[:40]
        self.settings.setValue("recentFiles", json.dumps(self.entries, ensure_ascii=False))
        self.rebuild()

    def rebuild(self) -> None:
        selected = {item.data(0, FILE_ROLE) for item in self.tree.selectedItems()}
        expansion = {self.tree.topLevelItem(index).text(0): self.tree.topLevelItem(index).isExpanded()
                     for index in range(self.tree.topLevelItemCount())}
        with QSignalBlocker(self.tree):
            self.tree.clear()
            groups: dict[str, list[Path]] = {tr("今天"): [], tr("最近 7 天"): [], tr("更早"): []}
            today = datetime.now().date()
            for item in self.entries:
                try:
                    days = (today - datetime.fromisoformat(item["opened"]).date()).days
                except (KeyError, TypeError, ValueError):
                    days = 8
                group = tr("今天") if days <= 0 else tr("最近 7 天") if days <= 7 else tr("更早")
                groups[group].append(Path(item["path"]))
            for group, paths in groups.items():
                if not paths:
                    continue
                parent = QTreeWidgetItem(self.tree, [group])
                parent.setFlags(parent.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                for path in paths:
                    child = QTreeWidgetItem(parent, [path.name])
                    child.setToolTip(0, str(path))
                    child.setData(0, FILE_ROLE, str(path))
                    child.setSelected(str(path) in selected)
                parent.setExpanded(expansion.get(group, True))
        self._update_button()

    def _open_item(self, item: QTreeWidgetItem, _column: int) -> None:
        path = item.data(0, FILE_ROLE)
        if path:
            self.openRequested.emit(path)

    def _update_button(self) -> None:
        self.compare.setEnabled(bool(self.tree.selectedItems()))

    def _compare(self) -> None:
        paths = [item.data(0, FILE_ROLE) for item in self.tree.selectedItems() if item.data(0, FILE_ROLE)]
        if paths:
            self.compareRequested.emit(paths)

    def toggle_collapsed(self) -> None:
        self.collapsed = not self.collapsed
        for widget in (self.title, self.tree, self.compare):
            widget.setVisible(not self.collapsed)
        self.setFixedWidth(45 if self.collapsed else 214)
        self.toggle.setText("›" if self.collapsed else "‹")
        self.toggle.setToolTip(tr("展开历史文件") if self.collapsed else tr("收起历史文件"))


class CustomFields(QWidget):
    columnsChanged = Signal()

    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        self.profile: ProfileData | None = None
        self.default_choices = self._load_defaults()
        self.file_choices = self._load_file_choices()
        self.presets = self._load_named_choices("customFieldPresets")
        self.choices: set[FieldKey] = set()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        picker = QWidget()
        picker.setMinimumWidth(230)
        picker_layout = QVBoxLayout(picker)
        picker_layout.setContentsMargins(0, 0, 3, 0)
        self.count = plain_label(tr("选择字段"), "panelTitle")
        picker_layout.addWidget(self.count)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText(tr("搜索英文、中文或分类"))
        self.filter.textChanged.connect(self._filter_fields)
        picker_layout.addWidget(self.filter)
        self.checked_only = QCheckBox(tr("只看已选"))
        self.checked_only.toggled.connect(self._filter_fields)
        picker_layout.addWidget(self.checked_only)
        self.list = QListWidget()
        self.list.setAlternatingRowColors(True)
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.itemChanged.connect(self._check_changed)
        picker_layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(action_button(tr("勾选可见"), self._select_visible))
        buttons.addWidget(action_button(tr("清空本文件"), self._clear_visible_file))
        picker_layout.addLayout(buttons)
        default_button = action_button(tr("设为新文件默认列"), self._save_default)
        default_button.setToolTip(tr("将当前勾选的字段用于以后首次打开的文件。"))
        picker_layout.addWidget(default_button)
        self.default_button = default_button
        self.default_button.setEnabled(False)
        self.preset_button = QToolButton()
        self.preset_button.setText(tr("字段模板"))
        self.preset_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.preset_menu = QMenu(self.preset_button)
        self.preset_save_action = self.preset_menu.addAction(tr("保存已选字段为模板…"), self._name_preset)
        self.preset_apply_menu = QMenu(tr("套用模板"), self.preset_menu)
        self.preset_delete_menu = QMenu(tr("删除模板"), self.preset_menu)
        self.preset_menu.addMenu(self.preset_apply_menu)
        self.preset_menu.addMenu(self.preset_delete_menu)
        self.preset_menu.aboutToShow.connect(self._populate_preset_menu)
        self.preset_button.setMenu(self.preset_menu)
        picker_layout.addWidget(self.preset_button)
        splitter.addWidget(picker)
        self.table = FrameGrid()
        splitter.addWidget(self.table)
        splitter.setSizes([280, 900])
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

    @staticmethod
    def _decode_choices(items) -> set[FieldKey]:
        if not isinstance(items, list):
            return set()
        return {(item[0], item[1]) for item in items if isinstance(item, list) and len(item) == 2
                and isinstance(item[0], str) and type(item[1]) is int and item[1] > 0}

    def _load_defaults(self) -> set[FieldKey]:
        defaults = {(name, 1) for name in KEY_METRICS}
        raw = self.settings.value("customFieldsDefault", self.settings.value("customFieldsV2"))
        if raw is None:
            return defaults
        try:
            items = json.loads(raw)
            return self._decode_choices(items) if isinstance(items, list) else defaults
        except (TypeError, ValueError):
            return defaults

    def _load_file_choices(self) -> dict[str, set[FieldKey]]:
        return self._load_named_choices("customFieldsByFile")

    def _load_named_choices(self, setting: str) -> dict[str, set[FieldKey]]:
        try:
            saved = json.loads(self.settings.value(setting, "{}"))
            if isinstance(saved, dict):
                return {name: self._decode_choices(items) for name, items in saved.items() if isinstance(items, list)}
        except (TypeError, ValueError):
            pass
        return {}

    def set_profile(self, profile: ProfileData | None) -> None:
        if self.profile is profile:
            return
        self.profile = profile
        self.default_button.setEnabled(profile is not None)
        self.choices = set(self.file_choices.get(os.path.normcase(str(profile.path)), self.default_choices)) if profile is not None else set()
        with QSignalBlocker(self.list):
            self.list.clear()
            if profile is not None:
                for key in profile.fields:
                    item = QListWidgetItem(field_label(key))
                    item.setData(FILE_ROLE, key)
                    item.setToolTip(f"{field_label(key)}\n{field_description(key[0])}\n{tr(field_category(key[0]))}")
                    item.setCheckState(Qt.CheckState.Checked if key in self.choices else Qt.CheckState.Unchecked)
                    self.list.addItem(item)
        self._filter_fields()

    def active_keys(self) -> tuple[FieldKey, ...]:
        if self.profile is None:
            return ()
        return tuple(key for key in self.profile.fields if key in self.choices)

    def _filter_fields(self) -> None:
        query = self.filter.text().strip().casefold()
        visible = 0
        for index in range(self.list.count()):
            item = self.list.item(index)
            checked = item.checkState() == Qt.CheckState.Checked
            shown = (not self.checked_only.isChecked() or checked) and query in item.toolTip().casefold()
            item.setHidden(not shown)
            visible += shown
        selected = len(self.active_keys())
        if self.profile is None:
            self.count.setText(tr("打开 CSV 后选择字段"))
        elif not visible and query:
            self.count.setText(tr("无匹配字段 · 已选 {0}", selected))
        else:
            self.count.setText(tr("已选 {0} / {1} 个字段", selected, self.list.count()))

    def _check_changed(self, item: QListWidgetItem) -> None:
        key = tuple(item.data(FILE_ROLE))
        if item.checkState() == Qt.CheckState.Checked:
            self.choices.add(key)
        else:
            self.choices.discard(key)
        self._save_choices()

    def _select_visible(self) -> None:
        with QSignalBlocker(self.list):
            for index in range(self.list.count()):
                item = self.list.item(index)
                if not item.isHidden():
                    item.setCheckState(Qt.CheckState.Checked)
                    self.choices.add(tuple(item.data(FILE_ROLE)))
        self._save_choices()

    def _clear_visible_file(self) -> None:
        with QSignalBlocker(self.list):
            for index in range(self.list.count()):
                item = self.list.item(index)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.choices.discard(tuple(item.data(FILE_ROLE)))
        self._save_choices()

    def _save_choices(self) -> None:
        if self.profile is None:
            return
        self.file_choices[os.path.normcase(str(self.profile.path))] = set(self.choices)
        stored = {name: sorted(choices) for name, choices in self.file_choices.items()}
        self.settings.setValue("customFieldsByFile", json.dumps(stored, ensure_ascii=False))
        self._filter_fields()
        self.columnsChanged.emit()

    def _save_default(self) -> None:
        if self.profile is not None:
            self.default_choices = set(self.active_keys())
            self.settings.setValue("customFieldsDefault", json.dumps(sorted(self.default_choices), ensure_ascii=False))
            self.count.setText(tr("已保存默认列 · {0} 个字段", len(self.default_choices)))

    def _populate_preset_menu(self) -> None:
        self.preset_save_action.setEnabled(bool(self.active_keys()))
        apply = self.preset_apply_menu
        apply.clear()
        apply.setEnabled(self.profile is not None and bool(self.presets))
        delete = self.preset_delete_menu
        delete.clear()
        delete.setEnabled(bool(self.presets))
        for name in sorted(self.presets, key=str.casefold):
            apply.addAction(name).triggered.connect(lambda _checked=False, text=name: self.apply_preset(text))
            delete.addAction(name).triggered.connect(lambda _checked=False, text=name: self._delete_preset(text))

    def _name_preset(self) -> None:
        name, accepted = QInputDialog.getText(self, tr("保存字段模板"), tr("模板名称"))
        name = name.strip()
        if not accepted or not name:
            return
        existing = next((label for label in self.presets if label.casefold() == name.casefold()), name)
        if existing in self.presets and QMessageBox.question(
            self, tr("更新字段模板"), tr("是否替换「{0}」里的字段？", existing)
        ) != QMessageBox.StandardButton.Yes:
            return
        self.save_preset(existing)

    def save_preset(self, name: str) -> None:
        selected = set(self.active_keys())
        if name.strip() and selected:
            self.presets[name.strip()] = selected
            self._store_presets()
            self.count.setText(tr("已保存模板「{0}」", name.strip()))

    def apply_preset(self, name: str) -> None:
        if self.profile is None or name not in self.presets:
            return
        preset = self.presets[name]
        choices = preset.intersection(self.profile.fields)
        if not choices:
            self.count.setText(tr("当前文件没有该模板的字段"))
            return
        self.choices = choices
        with QSignalBlocker(self.list):
            for index in range(self.list.count()):
                item = self.list.item(index)
                item.setCheckState(Qt.CheckState.Checked if tuple(item.data(FILE_ROLE)) in choices else Qt.CheckState.Unchecked)
        self._save_choices()
        self.count.setText(tr("已套用「{0}」 · {1} / {2} 个字段", name, len(choices), len(preset)))

    def _delete_preset(self, name: str) -> None:
        if QMessageBox.question(self, tr("删除字段模板"), tr("是否删除「{0}」？", name)) == QMessageBox.StandardButton.Yes:
            self.presets.pop(name, None)
            self._store_presets()

    def _store_presets(self) -> None:
        stored = {name: sorted(choices) for name, choices in self.presets.items()}
        self.settings.setValue("customFieldPresets", json.dumps(stored, ensure_ascii=False))


class Workspace(QWidget):
    reloadRequested = Signal()
    openSessionRequested = Signal()
    saveSessionRequested = Signal()
    languageRequested = Signal(str)

    def __init__(self, settings: QSettings):
        super().__init__()
        self.captures: dict[str, Capture] = {}
        self.active: str | None = None
        self.sequences: dict[str, int] = {}
        self.category_fields: dict[str, tuple[FieldKey, ...]] = {}
        self._build_ui(settings)

    @property
    def profile(self) -> ProfileData | None:
        capture = self.captures.get(self.active)
        return capture.profile if capture is not None else None

    def _build_ui(self, settings: QSettings) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 8, 11, 4)
        layout.setSpacing(8)
        file_bar = QFrame()
        file_bar.setObjectName("fileBanner")
        file_layout = QHBoxLayout(file_bar)
        file_layout.setContentsMargins(9, 5, 9, 5)
        file_layout.addWidget(plain_label(tr("当前文件")))
        self.active_file = QComboBox()
        self.active_file.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.active_file.setMinimumContentsLength(16)
        self.active_file.setMaximumWidth(350)
        self.active_file.currentIndexChanged.connect(self._file_changed)
        file_layout.addWidget(self.active_file)
        self.reload_button = action_button(tr("重新读取"), self.reloadRequested.emit)
        self.reload_button.setEnabled(False)
        file_layout.addWidget(self.reload_button)
        self.file_info = plain_label(tr("拖入 CSV 开始分析"), "subtleText")
        self.file_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        file_layout.addWidget(self.file_info, 1)
        self.session_button = QToolButton()
        self.session_button.setText(tr("对比会话"))
        self.session_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        session_menu = QMenu(self.session_button)
        session_menu.addAction(tr("打开会话…"), self.openSessionRequested.emit)
        self.save_session_action = session_menu.addAction(tr("保存会话…"), self.saveSessionRequested.emit)
        self.save_session_action.setEnabled(False)
        self.session_button.setMenu(session_menu)
        file_layout.addWidget(self.session_button)
        self.language_button = QToolButton()
        self.language_button.setText(tr("语言"))
        self.language_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.language_menu = QMenu(self.language_button)
        for code, label in LANGUAGES.items():
            action = self.language_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(code == language())
            action.setEnabled(code != language())
            action.triggered.connect(lambda _checked=False, selected=code: self.languageRequested.emit(selected))
        self.language_button.setMenu(self.language_menu)
        file_layout.addWidget(self.language_button)
        layout.addWidget(file_bar)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("primaryTabs")
        self.tabs.tabBar().setObjectName("primaryTabBar")
        self.analysis = AnalysisPage()
        self.analysis.activeRequested.connect(self.activate)
        self.analysis.framePicked.connect(self._curve_picked)
        self.analysis.scopeChanged.connect(self._update_table_scopes)
        self.analysis.frameTableRequested.connect(self._view_classified)
        self.tabs.addTab(self.analysis, tr("曲线分析"))

        category_page = QWidget()
        category_layout = QVBoxLayout(category_page)
        category_layout.setContentsMargins(6, 6, 6, 6)
        self.categories = QTabBar()
        self.categories.setObjectName("categoryTabs")
        self.categories.setExpanding(False)
        self.categories.setUsesScrollButtons(True)
        self.categories.currentChanged.connect(self._update_category)
        category_layout.addWidget(self.categories)
        self.classified = FrameGrid()
        self.classified.sequenceSelected.connect(self._table_picked)
        self.classified.viewInChart.connect(self._view_curve)
        category_layout.addWidget(self.classified, 1)
        self.tabs.addTab(category_page, tr("分类数据"))

        self.custom = CustomFields(settings)
        self.custom.columnsChanged.connect(self._update_custom)
        self.custom.table.sequenceSelected.connect(self._table_picked)
        self.custom.table.viewInChart.connect(self._view_curve)
        self.tabs.addTab(self.custom, tr("自定义表头"))

        dictionary = QWidget()
        dictionary_layout = QVBoxLayout(dictionary)
        self.dictionary_search = QLineEdit()
        self.dictionary_search.setPlaceholderText(tr("搜索英文表头、中文说明或分类"))
        self.dictionary_search.textChanged.connect(self._update_dictionary)
        dictionary_layout.addWidget(self.dictionary_search)
        self.dictionary = TextModel((tr("英文表头"), tr("中文说明"), tr("分类")), self)
        dictionary_table = text_table(self.dictionary)
        dictionary_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        dictionary_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        dictionary_table.setColumnWidth(2, 143)
        dictionary_layout.addWidget(dictionary_table)
        self.tabs.addTab(dictionary, tr("字段说明"))
        self.regression = RegressionPage(self.analysis)
        self.regression.viewRequested.connect(self._view_regression_capture)
        self.analysis.scopeChanged.connect(self.regression.refresh)
        self.analysis.fps.valueChanged.connect(self.regression.refresh)
        self.tabs.addTab(self.regression, tr("版本回归"))
        layout.addWidget(self.tabs, 1)

    def set_captures(self, captures: list[Capture], preferred: str | None = None) -> None:
        self.captures = {capture.identifier: capture for capture in captures}
        self.sequences = {key: sequence for key, sequence in self.sequences.items() if key in self.captures}
        active = preferred if preferred in self.captures else self.active
        if active not in self.captures:
            active = captures[0].identifier if captures else None
        self.analysis.set_captures(captures, active)
        with QSignalBlocker(self.active_file):
            self.active_file.clear()
            if not captures:
                self.active_file.addItem(tr("尚未载入"))
            for capture in captures:
                self.active_file.addItem(self.analysis.names[capture.identifier], capture.identifier)
                self.active_file.setItemData(self.active_file.count() - 1, str(capture.profile.path), Qt.ItemDataRole.ToolTipRole)
            self.active_file.setCurrentIndex(max(0, self.active_file.findData(active)))
        self.active_file.setEnabled(bool(captures))
        self.save_session_action.setEnabled(bool(captures))
        self.activate(active)
        self.regression.set_captures(captures)

    def session_content(self, path: Path) -> dict:
        sources = []
        indices = {}
        for index, (identifier, capture) in enumerate(self.captures.items()):
            indices[identifier] = index
            data = capture.profile
            anchor = self.analysis.anchors.get(data)
            choices = self.custom.file_choices.get(os.path.normcase(str(data.path)), self.custom.default_choices)
            sources.append({
                "path": file_reference(data.path, path), "stamp": capture.stamp, "frame": self.sequences.get(identifier),
                "hidden": identifier in self.analysis.hidden, "group": self.regression.groups.get(identifier),
                "anchor": [anchor.sequence, anchor.event] if anchor is not None else None,
                "fields": sorted(choices.intersection(data.fields)),
            })
        return {
            "files": sources, "active": indices.get(self.active), "baseline": indices.get(self.analysis.baseline),
            "view": self.analysis.view_settings(), "regression_scoped": self.regression.use_scope.isChecked(),
            "tab": self.tabs.currentIndex(),
        }

    def restore_session(self, session: Session, captures: list[Capture]) -> int:
        identifiers = {capture.identifier for capture in captures}
        self.analysis.hidden.clear()
        self.analysis.anchors.clear()
        self.sequences.clear()
        groups = {}
        changed_anchors = 0
        for capture in captures:
            identifier, profile = capture.identifier, capture.profile
            _, entry = session.sources[identifier]
            if entry.get("hidden") is True:
                self.analysis.hidden.add(identifier)
            stamp = entry.get("stamp")
            unchanged = capture.stamp is not None and isinstance(stamp, list) and list(capture.stamp) == stamp
            frame, anchor, group = entry.get("frame"), entry.get("anchor"), entry.get("group")
            if unchanged and type(frame) is int and profile.row_for(frame) is not None:
                self.sequences[identifier] = frame
            if isinstance(anchor, list) and len(anchor) == 2 and type(anchor[0]) is int and isinstance(anchor[1], str):
                if unchanged and profile.elapsed is not None and profile.row_for(anchor[0]) is not None:
                    self.analysis.anchors[profile] = EventAnchor(*anchor)
                else:
                    changed_anchors += 1
            if isinstance(group, str) and group in GROUPS:
                groups[identifier] = group
            if isinstance(entry.get("fields"), list):
                self.custom.file_choices[identifier] = self.custom._decode_choices(entry["fields"])
        baseline = session.source_id("baseline")
        self.analysis.baseline = baseline if baseline in identifiers else None
        self.custom.set_profile(None)
        active = session.source_id("active")
        self.set_captures(captures, active if active in identifiers else captures[0].identifier)
        self.regression.groups = groups
        with QSignalBlocker(self.regression.use_scope):
            self.regression.use_scope.setChecked(session.state.get("regression_scoped") is True)
        saved_view = session.state.get("view")
        self.analysis.restore_view(saved_view if isinstance(saved_view, dict) else {}, has_baseline=baseline in identifiers)
        self._sync_selection(move_tables=True)
        tab = session.state.get("tab")
        self.tabs.setCurrentIndex(tab if type(tab) is int and 0 <= tab < self.tabs.count() else 0)
        return changed_anchors

    def _file_changed(self) -> None:
        self.activate(self.active_file.currentData())

    def activate(self, identifier: str | None) -> None:
        if identifier is not None and identifier not in self.captures:
            return
        changed = identifier != self.active
        self.active = identifier
        profile = self.profile
        self.reload_button.setEnabled(profile is not None)
        with QSignalBlocker(self.active_file):
            self.active_file.setCurrentIndex(max(0, self.active_file.findData(identifier)))
        self.analysis.set_active(identifier)
        gpu_note = profile.gpu_status() if profile is not None else ""
        if profile is not None:
            text = tr("{0} · 有效帧 {1:,}/{2:,} · {3:,} 个字段", profile.platform, profile.valid_frames, len(profile), len(profile.fields))
            if profile.skipped:
                text += tr(" · 跳过 {0:,} 行", profile.skipped)
            if profile.short_rows:
                text += tr(" · {0:,} 行补空", profile.short_rows)
            if gpu_note:
                text += f" · {gpu_note}"
            self.file_info.setText(text)
            notes = [profile.source_details(), text, tr("元数据行 {0}", profile.metadata_rows), *profile.row_notices]
            if profile.skipped + profile.short_rows > len(profile.row_notices):
                notes.append(tr("以上列出前 24 条异常行。"))
            self.file_info.setToolTip("\n".join(notes))
            sequence = self.sequences.get(identifier)
            if len(profile) and (sequence is None or profile.row_for(sequence) is None):
                self.sequences[identifier] = int(profile.sequences[0])
        else:
            self.file_info.setText(tr("拖入 CSV 开始分析"))
            self.file_info.setToolTip("")
        if changed or self.classified.model.profile is not profile:
            self._populate_categories(profile)
            self.custom.set_profile(profile)
            self._update_dictionary()
            self._update_category()
            self._update_custom()
        self._sync_selection(move_tables=changed)

    def _populate_categories(self, profile: ProfileData | None) -> None:
        grouped: dict[str, list[FieldKey]] = {}
        if profile is not None:
            for key in profile.fields:
                grouped.setdefault(field_category(key[0]), []).append(key)
        self.category_fields = {name: tuple(grouped[name]) for name in CATEGORY_ORDER if name in grouped}
        previous = self.categories.tabData(self.categories.currentIndex()) if self.categories.count() else ""
        with QSignalBlocker(self.categories):
            while self.categories.count():
                self.categories.removeTab(0)
            for name in self.category_fields:
                index = self.categories.addTab(tr(name).replace("&", "&&"))
                self.categories.setTabData(index, name)
            if previous in self.category_fields:
                self.categories.setCurrentIndex(list(self.category_fields).index(previous))

    def _update_category(self) -> None:
        name = self.categories.tabData(self.categories.currentIndex()) if self.categories.count() else ""
        self.classified.set_content(self.profile, self.category_fields.get(name, ()), self.sequences.get(self.active))
        self._update_table_scopes()

    def _update_custom(self) -> None:
        self.custom.table.set_content(self.profile, self.custom.active_keys(), self.sequences.get(self.active))
        self._update_table_scopes()

    def _update_dictionary(self) -> None:
        profile = self.profile
        query = self.dictionary_search.text().strip().casefold()
        rows = []
        if profile is not None:
            for key in profile.fields:
                row = (field_label(key), field_description(key[0]), tr(field_category(key[0])))
                if not query or any(query in text.casefold() for text in row):
                    rows.append(row)
        self.dictionary.set_rows(rows)

    def _update_table_scopes(self) -> None:
        profile = self.profile
        if profile is not None:
            scope = self.analysis.scope_for(profile)
            scoped = self.analysis.is_scoped
            self.classified.set_scope(scope, scoped)
            self.custom.table.set_scope(scope, scoped)

    def _sync_selection(self, *, move_tables: bool, origin: FrameGrid | None = None) -> None:
        sequence = self.sequences.get(self.active)
        for table in (self.classified, self.custom.table):
            if table is not origin and (move_tables or table.selection != sequence):
                table.select_sequence(sequence)
        self.analysis.set_selected_frame(self.active, sequence)

    def _curve_picked(self, identifier: str, sequence: int) -> None:
        self.sequences[identifier] = sequence
        self.activate(identifier)
        self._sync_selection(move_tables=True)

    def _table_picked(self, sequence: int) -> None:
        if self.active is not None:
            self.sequences[self.active] = sequence
            self._sync_selection(move_tables=False, origin=self.sender())

    def _view_curve(self) -> None:
        self.tabs.setCurrentIndex(0)
        self.analysis.reveal_selected_frame()

    def _view_classified(self) -> None:
        self.tabs.setCurrentIndex(1)
        self.classified.select_sequence(self.sequences.get(self.active))

    def _view_regression_capture(self, identifier: str) -> None:
        self.activate(identifier)
        self.analysis.reveal_captures({identifier})
        self.tabs.setCurrentWidget(self.analysis)


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1470, 890)
        self.setMinimumSize(965, 600)
        self.setAcceptDrops(True)
        self.settings = settings if settings is not None else QSettings("Codex", "UnrealProfileAnalyzer")
        apply_qt_language(self.settings.value("uiLanguage", "zh_CN"))
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.pending: dict[str, LoadWorker] = {}
        self.pending_groups: dict[str, str] = {}
        self.session_import: SessionImport | None = None
        self.load_rows: dict[str, int] = {}
        self.captures: dict[str, Capture] = {}
        self.errors: list[str] = []
        self.cancelled_count = 0
        self.next_appearance = 0
        self.preferred: str | None = None
        self._build_content()
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.activated.connect(self.choose_csv)
        QApplication.instance().installEventFilter(self)

    def _build_content(self) -> None:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.history = HistoryPanel(self.settings)
        self.history.openRequested.connect(self.open_recent)
        self.history.compareRequested.connect(self.compare_recent)
        self.workspace = Workspace(self.settings)
        self.workspace.analysis.addRequested.connect(self.choose_csv)
        self.workspace.analysis.exportRequested.connect(self.export_report)
        self.workspace.analysis.copyRequested.connect(self.copy_report)
        self.workspace.analysis.removeRequested.connect(self.remove_capture)
        self.workspace.analysis.activeRequested.connect(self._clear_preferred)
        self.workspace.analysis.framePicked.connect(self._clear_preferred)
        self.workspace.active_file.activated.connect(self._clear_preferred)
        self.workspace.reloadRequested.connect(self.reload_current)
        self.workspace.openSessionRequested.connect(self.choose_session)
        self.workspace.saveSessionRequested.connect(self.save_comparison)
        self.workspace.regression.importRequested.connect(self.choose_group)
        self.workspace.languageRequested.connect(self.change_language)
        layout.addWidget(self.history)
        layout.addWidget(self.workspace, 1)
        self.setCentralWidget(container)
        for name in ("error_button", "cancel_button"):
            old = getattr(self, name, None)
            if old is not None:
                self.statusBar().removeWidget(old)
                old.deleteLater()
        self.error_button = action_button(tr("导入问题"), self.show_errors)
        self.error_button.setVisible(bool(self.errors))
        if self.errors:
            self.error_button.setText(tr("导入问题 ({0})", len(self.errors)))
        self.statusBar().addPermanentWidget(self.error_button)
        self.cancel_button = action_button(tr("取消导入"), self.cancel_imports)
        self.cancel_button.setToolTip(tr("取消正在读取和排队的 CSV。"))
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.cancel_button)
        self._status()

    def change_language(self, code: str) -> None:
        if code == language() or code not in LANGUAGES:
            return
        captures = list(self.workspace.captures.values())
        tab = self.workspace.tabs.currentIndex()
        collapsed = self.history.collapsed
        entry = self.workspace.categories.tabData(self.workspace.categories.currentIndex())
        state = json.loads(json.dumps(self.workspace.session_content(Path.cwd() / SESSION_SUFFIX), ensure_ascii=False))
        sources = {capture.identifier: (capture.profile.path, fields)
                   for capture, fields in zip(captures, state["files"])}
        apply_qt_language(code)
        self.settings.setValue("uiLanguage", code)
        self.settings.sync()
        self._build_content()
        if captures:
            self.workspace.restore_session(Session(sources, state), captures)
        else:
            self.workspace.tabs.setCurrentIndex(tab)
        if entry in self.workspace.category_fields:
            self.workspace.categories.setCurrentIndex(list(self.workspace.category_fields).index(entry))
        if collapsed:
            self.history.toggle_collapsed()

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop) and isinstance(watched, QWidget) and watched.window() is self:
            mime = event.mimeData()
            files = [url.toLocalFile() for url in mime.urls()
                     if url.isLocalFile() and is_capture_file(Path(url.toLocalFile()))]
            if files:
                event.setDropAction(Qt.DropAction.CopyAction)
                event.accept()
                if kind == QEvent.Type.Drop:
                    self.queue_files(files)
                return True
        return super().eventFilter(watched, event)

    def choose_csv(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, tr("添加性能采样"), "", tr("CSV 文件 (*.csv *.csv.gz)"),
                                               options=FILE_DIALOG_OPTIONS)
        if names:
            self.queue_files(names)

    def choose_group(self, group: str) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, tr("导入{0}", tr(GROUPS[group])), "", tr("CSV 文件 (*.csv *.csv.gz)"),
                                               options=FILE_DIALOG_OPTIONS)
        if names:
            self.queue_files(names, group=group)

    def export_report(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, tr("选择对比结果保存位置"), options=FILE_DIALOG_OPTIONS)
        if not directory:
            return
        try:
            analysis = self.workspace.analysis
            png, xlsx = export_comparison(Path(directory), analysis, comparison_report(analysis))
        except ImportError:
            QMessageBox.warning(self, tr("Excel 导出依赖缺失"), tr("请在程序目录运行 py -m pip install -r requirements.txt。"))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("导出对比结果失败"), str(error))
        else:
            self.statusBar().showMessage(tr("已导出 {0} 和 {1} · {2}", png.name, xlsx.name, directory), 12000)

    def copy_report(self) -> None:
        report = comparison_report(self.workspace.analysis)
        if report.runs:
            QApplication.clipboard().setText(report.summary())
            self.statusBar().showMessage(tr("已复制 {0} 份录制的对比摘要", len(report.runs)), 6000)

    def save_comparison(self) -> None:
        if not self.captures:
            return
        name, _ = QFileDialog.getSaveFileName(self, tr("保存性能对比会话"), tr("性能对比{0}", SESSION_SUFFIX), tr(SESSION_FILTER),
                                             options=FILE_DIALOG_OPTIONS)
        if not name:
            return
        path = Path(name)
        if not name.casefold().endswith(SESSION_SUFFIX):
            path = Path(name + SESSION_SUFFIX)
            if path.exists() and QMessageBox.question(
                self, tr("替换会话"), tr("是否替换现有文件「{0}」？", path.name)
            ) != QMessageBox.StandardButton.Yes:
                return
        try:
            write_session(path, self.workspace.session_content(path))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr("会话保存失败"), str(error))
        else:
            self.statusBar().showMessage(tr("已保存对比会话 · {0}", path.name), 6000)

    def choose_session(self) -> None:
        if self.pending:
            self.statusBar().showMessage(tr("当前正在导入 CSV，完成后可打开会话。"), 6000)
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("打开性能对比会话"), "", tr(SESSION_FILTER), options=FILE_DIALOG_OPTIONS)
        if path:
            self.load_comparison(Path(path))

    def load_comparison(self, path: Path) -> None:
        if self.pending:
            self.statusBar().showMessage(tr("当前正在导入 CSV，完成后可打开会话。"), 6000)
            return
        try:
            session = read_session(path)
        except (OSError, ValueError, RecursionError) as error:
            QMessageBox.warning(self, tr("无法打开对比会话"), str(error))
            return
        self.errors.clear()
        self.error_button.hide()
        self.cancelled_count = 0
        self.preferred = None
        self.session_import = SessionImport(session)
        for appearance, (identifier, (source, _entry)) in enumerate(session.sources.items()):
            try:
                if not source.is_file():
                    raise OSError(tr("找不到会话引用的 CSV。"))
                stamp = file_stamp(source)
            except OSError as error:
                self._record_error(source, str(error))
                continue
            cached = self.captures.get(identifier)
            if cached is not None and cached.stamp == stamp:
                self.session_import.ready[identifier] = Capture(identifier, cached.profile, appearance, stamp)
            else:
                self._start_read(identifier, source, appearance)
        self._status()
        self._finish_session_import()

    def _finish_session_import(self) -> None:
        pending = self.session_import
        if pending is None or self.pending:
            return
        self.session_import = None
        if pending.cancelled or not pending.ready:
            self._status()
            message = tr("已取消打开会话") if pending.cancelled else tr("会话引用的 CSV 均未载入")
            self.statusBar().showMessage(tr("{0} · 已保留当前对比", message), 8000)
            return
        captures = sorted(pending.ready.values(), key=lambda capture: capture.appearance)
        self.captures = {capture.identifier: capture for capture in captures}
        self.next_appearance = max(capture.appearance for capture in captures) + 1
        anchors = self.workspace.restore_session(pending.session, captures)
        for capture in captures:
            self.history.add_file(capture.profile.path)
        self._status()
        message = tr("已打开对比会话 · {0} 份 CSV", len(captures))
        if self.errors:
            message += tr(" · {0} 份未载入", len(self.errors))
        if anchors:
            message += tr(" · {0} 个锚点需重新设置", anchors)
        baseline = pending.session.source_id("baseline")
        if baseline is not None and baseline not in self.captures:
            message += tr(" · 原基准未载入，差值已关闭")
        self.statusBar().showMessage(message, 12000)

    def open_recent(self, path: str) -> None:
        self.queue_files([path], activate=True)

    def compare_recent(self, paths: list[str]) -> None:
        self.workspace.tabs.setCurrentIndex(0)
        self.queue_files(paths)

    def _clear_preferred(self, *_args) -> None:
        self.preferred = None

    def reload_current(self) -> None:
        profile = self.workspace.profile
        if profile is not None:
            self.queue_files([str(profile.path)], activate=True, force=True)

    def queue_files(self, names: list[str], *, activate: bool = False, force: bool = False, group: str | None = None) -> None:
        if self.session_import is not None:
            self.statusBar().showMessage(tr("会话正在打开，加载完成后可继续添加 CSV。"), 6000)
            return
        if not self.pending:
            self.errors.clear()
            self.error_button.hide()
            self.cancelled_count = 0
        if activate:
            self.preferred = None
        requested = None
        revealed = set()
        already_loaded = []
        for name in names:
            try:
                path = Path(os.path.abspath(name))
                if not path.is_file() or not is_capture_file(path):
                    raise ValueError(tr("请指定有效的 .csv 或 .csv.gz 文件。"))
                stamp = file_stamp(path)
            except (OSError, ValueError) as error:
                self._record_error(Path(name), str(error))
                continue
            identifier = os.path.normcase(str(path))
            revealed.add(identifier)
            if requested is None:
                requested = identifier
            saved = self.captures.get(identifier)
            if identifier in self.pending:
                if group is not None:
                    self.pending_groups[identifier] = group
                continue
            if saved is not None and saved.stamp == stamp and not force:
                already_loaded.append(identifier)
                continue
            appearance = saved.appearance if saved is not None else self.next_appearance
            if saved is None:
                self.next_appearance += 1
            if group is not None:
                self.pending_groups[identifier] = group
            self._start_read(identifier, path, appearance)
        if group is not None and already_loaded:
            self.workspace.regression.assign(already_loaded, group)
        self.workspace.analysis.reveal_captures(revealed)
        if requested is not None and (activate or self.workspace.active is None and self.preferred is None):
            if requested in self.captures:
                self.workspace.activate(requested)
                self.history.add_file(self.captures[requested].profile.path)
            else:
                self.preferred = requested
        self._status()

    def _start_read(self, identifier: str, path: Path, appearance: int) -> None:
        worker = LoadWorker(identifier, path, appearance)
        worker.signals.finished.connect(self.profile_loaded)
        worker.signals.failed.connect(self.profile_failed)
        worker.signals.progress.connect(self.profile_progress)
        worker.signals.cancelled.connect(self.profile_cancelled)
        self.pending[identifier] = worker
        self.load_rows[identifier] = 0
        self.pool.start(worker)

    def profile_loaded(self, identifier: str, capture: Capture) -> None:
        worker = self.pending.get(identifier)
        if worker is None:
            return
        if worker.stop.is_set():
            self.profile_cancelled(identifier)
            return
        self.pending.pop(identifier, None)
        self.load_rows.pop(identifier, None)
        if self.session_import is not None:
            self.session_import.ready[identifier] = capture
            self._status()
            self._finish_session_import()
            return
        self.captures[identifier] = capture
        selected = identifier if identifier == self.preferred else None
        if selected is not None:
            self.preferred = None
        self.history.add_file(capture.profile.path)
        self._sync_captures(selected)
        group = self.pending_groups.pop(identifier, None)
        if group is not None:
            self.workspace.regression.assign([identifier], group)
        self._status()

    def profile_failed(self, identifier: str, message: str) -> None:
        existing_worker = self.pending.get(identifier)
        if existing_worker is not None and existing_worker.stop.is_set():
            self.profile_cancelled(identifier)
            return
        worker = self.pending.pop(identifier, None)
        self.load_rows.pop(identifier, None)
        self.pending_groups.pop(identifier, None)
        if self.preferred == identifier:
            self.preferred = None
        if identifier in self.captures and self.session_import is None:
            message = tr("重读失败，当前显示此前的快照。{0}", message)
        self._record_error(worker.path if worker is not None else Path(identifier), message)
        self._status()
        self._finish_session_import()

    def profile_progress(self, identifier: str, rows: int) -> None:
        if identifier in self.pending and not self.pending[identifier].stop.is_set():
            self.load_rows[identifier] = rows
            self._status()

    def profile_cancelled(self, identifier: str) -> None:
        if self.pending.pop(identifier, None) is None:
            return
        self.load_rows.pop(identifier, None)
        self.pending_groups.pop(identifier, None)
        if self.preferred == identifier:
            self.preferred = None
        self.cancelled_count += 1
        self._status()
        self._finish_session_import()

    def cancel_imports(self) -> None:
        if self.session_import is not None:
            self.session_import.cancelled = True
        for worker in self.pending.values():
            worker.stop.set()
        self._status()

    def _record_error(self, path: Path, message: str) -> None:
        self.errors.append(f"{path}\n{message}")
        self.error_button.setVisible(True)
        self.error_button.setText(tr("导入问题 ({0})", len(self.errors)))

    def show_errors(self) -> None:
        dialog = QMessageBox(QMessageBox.Icon.Warning, tr("CSV 导入问题"), tr("{0} 个文件读取失败。", len(self.errors)), parent=self)
        dialog.setDetailedText("\n\n".join(self.errors))
        dialog.exec()

    def _status(self) -> None:
        total = len(self.captures)
        self.cancel_button.setVisible(bool(self.pending))
        self.cancel_button.setEnabled(any(not worker.stop.is_set() for worker in self.pending.values()))
        if self.pending:
            if all(worker.stop.is_set() for worker in self.pending.values()):
                message = tr("正在取消 {0} 份导入 · 已载入 {1} 份", len(self.pending), total)
            else:
                message = tr("正在读取 {0} 份 CSV · 已扫描 {1:,} 条记录 · 已载入 {2} 份", len(self.pending), sum(self.load_rows.values()), total)
        elif total or self.errors or self.cancelled_count:
            message = tr("已载入 {0} 份 CSV", total)
            if self.errors:
                message += tr(" · {0} 份导入失败", len(self.errors))
            if self.cancelled_count:
                message += tr(" · 已取消 {0} 份", self.cancelled_count)
        else:
            message = tr("可将一个或多个 CSV 拖到窗口内。")
        self.statusBar().showMessage(message)

    def _sync_captures(self, preferred: str | None = None) -> None:
        captures = sorted(self.captures.values(), key=lambda capture: capture.appearance)
        self.workspace.set_captures(captures, preferred)

    def remove_capture(self, identifier: str) -> None:
        if self.session_import is not None:
            self.statusBar().showMessage(tr("会话正在打开，加载完成后可编辑对比文件。"), 6000)
            return
        if identifier in self.pending:
            self.pending[identifier].stop.set()
        self.captures.pop(identifier, None)
        self._sync_captures()
        self._status()

    def closeEvent(self, event) -> None:
        self.cancel_imports()
        super().closeEvent(event)


def stylesheet() -> str:
    return """
    QWidget { background: #f6f8fb; color: #1e293b; font-size: 13px; }
    #historyPanel { background: #edf1f6; border-right: 1px solid #d7e0ea; }
    #historyPanel QLabel { background: transparent; }
    #panelTitle { font-size: 14px; font-weight: 600; color: #17243a; }
    #fileBanner, #plotReadout { background: #ffffff; border: 1px solid #dce3ed; border-radius: 6px; }
    #fileBanner QLabel { background: transparent; }
    #plotReadout { padding: 4px 9px; color: #3a4c66; }
    #frameReadout { background: #ffffff; padding: 8px; color: #26384f; }
    #subtleText { color: #526176; }
    QTabWidget::pane { border: 1px solid #dce3ed; }
    QTabBar::tab { background: #e9edf3; color: #526176; padding: 7px 15px; margin-right: 2px; }
    QTabBar::tab:selected { background: #ffffff; color: #174ca8; border-bottom: 2px solid #2e6fdb; }
    QTabBar#primaryTabBar::tab { padding: 9px 20px; border-top-left-radius: 5px; border-top-right-radius: 5px; }
    QTabBar#categoryTabs::tab { background: #f6f8fb; padding: 6px 12px; }
    QTabBar#categoryTabs::tab:selected { background: #eaf2ff; color: #174ca8; }
    QToolButton { background: #ffffff; border: 1px solid #c9d5e4; padding: 5px 8px; border-radius: 5px; }
    QToolButton:hover { background: #eaf2ff; }
    QToolButton:checked { background: #dbeafe; color: #174ca8; border-color: #5285dc; }
    QToolButton:disabled { color: #8794a7; background: #f4f6f9; border-color: #dce3ed; }
    QToolButton#primaryButton { background: #2458c6; color: #ffffff; border-color: #2458c6; font-weight: 600; }
    QToolButton#primaryButton:hover { background: #174ca8; }
    QLineEdit, QComboBox, QDoubleSpinBox { background: #ffffff; border: 1px solid #c9d5e4; border-radius: 5px; padding: 4px 7px; min-height: 19px; }
    QComboBox { padding-right: 18px; }
    QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border-color: #2e6fdb; }
    QComboBox:editable QLineEdit { border: 0; padding: 0; }
    QTreeWidget, QListWidget, QTableView { background: #ffffff; alternate-background-color: #f6f8fb; border: 1px solid #dce3ed; gridline-color: #e6ebf1; }
    QTreeWidget { background: transparent; border: 0; }
    QTreeWidget::item, QListWidget::item { padding: 5px 3px; }
    QTreeWidget::item:selected, QListWidget::item:selected, QTableView::item:selected { background: #dceaff; color: #173a78; }
    QTableView#frameTable { border-radius: 0; }
    QHeaderView::section { background: #f0f3f8; color: #34445b; border: 0; border-right: 1px solid #dce3ed; border-bottom: 1px solid #dce3ed; padding: 5px; }
    QSplitter::handle { background: #dce3ed; width: 3px; height: 3px; }
    """


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setFont(QFont("Microsoft YaHei UI", 9))
    app.setStyleSheet(stylesheet())
    pg.setConfigOptions(antialias=False)
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        files = [value for value in sys.argv[1:] if is_capture_file(Path(value))]
        if files:
            window.queue_files(files)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
