from __future__ import annotations

from statistics import median

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QHeaderView, QSizePolicy, QVBoxLayout, QWidget

from profile_charts import AnalysisPage, Capture, _difference, _number
from profile_data import FrameStats, summarize
from profile_i18n import tr
from profile_tables import TextModel, action_button, plain_label, text_table


GROUPS = {"baseline": "基准组", "candidate": "对比组"}


def round_metric(values: list[float]) -> tuple[float | None, str, str]:
    if not values:
        return None, "—", "—"
    low, high = min(values), max(values)
    return median(values), f"{low:.2f}–{high:.2f}", f"{high - low:.2f}"


class RegressionPage(QWidget):
    importRequested = Signal(str)
    viewRequested = Signal(str)

    def __init__(self, analysis: AnalysisPage):
        super().__init__()
        self.analysis = analysis
        self.captures: list[Capture] = []
        self.groups: dict[str, str] = {}
        self.file_ids: list[str] = []
        self._cache: dict[str, tuple[tuple, FrameStats]] = {}

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        for key, label in GROUPS.items():
            controls.addWidget(action_button(tr("导入{0}…", tr(label)),
                                             lambda _checked=False, group=key: self.importRequested.emit(group)))
        self.use_scope = QCheckBox(tr("使用曲线区间"))
        self.use_scope.setToolTip(tr("按曲线分析的对齐方式和有效范围取样。共同覆盖跟随曲线页勾选的文件。"))
        self.use_scope.toggled.connect(self.refresh)
        controls.addWidget(self.use_scope)
        self.scope_label = plain_label("", "subtleText")
        self.scope_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        controls.addWidget(self.scope_label, 1)
        layout.addLayout(controls)

        layout.addWidget(plain_label(tr("按录制轮次汇总"), "panelTitle"))
        self.summary_model = TextModel(
            (tr("组别"), tr("有效轮 / 总轮"), tr("P95 中位数 (ms)"), tr("P95 最低–最高 (ms)"), tr("P95 极差 (ms)"),
             tr("超预算率中位数 (%)"), tr("超预算率最低–最高 (%)"), tr("超预算率极差 (百分点)")), self
        )
        self.summary_table = text_table(self.summary_model)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.summary_table.setFixedHeight(114)
        layout.addWidget(self.summary_table)

        note = plain_label(tr("每份录制为一轮 · 每轮权重相同 · 极差为最高减最低"), "subtleText")
        note.setToolTip(tr("用相同设备、场景与画质采样。若选区内没有有效帧，该轮仅计入总轮数。"))
        layout.addWidget(note)

        actions = QHBoxLayout()
        self.assign_buttons = []
        for key, label in (*GROUPS.items(), ("", tr("取消分组"))):
            text = tr("加入{0}", tr(label)) if key else label
            button = action_button(text, lambda _checked=False, group=key: self.assign(self._selected(), group))
            actions.addWidget(button)
            self.assign_buttons.append(button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.run_model = TextModel(
            (tr("文件"), tr("分组"), tr("平台"), tr("有效帧 / 记录"), tr("平均 FPS"), "P95 (ms)", "P99 (ms)", tr("超预算率 (%)"),
             tr("峰值内存 (MB)")), self
        )
        self.run_table = text_table(self.run_model)
        self.run_table.setColumnWidth(0, 190)
        self.run_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.run_table.setColumnWidth(1, 82)
        self.run_table.setColumnWidth(2, 90)
        self.run_table.selectionModel().selectionChanged.connect(self._update_buttons)
        self.run_table.doubleClicked.connect(self._view_file)
        layout.addWidget(self.run_table, 1)
        self.refresh()

    def set_captures(self, captures: list[Capture]) -> None:
        self.captures = captures
        identifiers = {capture.identifier for capture in captures}
        self.groups = {identifier: group for identifier, group in self.groups.items() if identifier in identifiers}
        self._cache = {identifier: value for identifier, value in self._cache.items() if identifier in identifiers}
        self.refresh()

    def assign(self, identifiers: list[str], group: str) -> None:
        for identifier in identifiers:
            if group in GROUPS:
                self.groups[identifier] = group
            else:
                self.groups.pop(identifier, None)
        self.refresh()

    def _selected(self) -> list[str]:
        return [self.file_ids[index.row()] for index in self.run_table.selectionModel().selectedRows()]

    def _update_buttons(self) -> None:
        enabled = self.run_table.selectionModel().hasSelection()
        for button in self.assign_buttons:
            button.setEnabled(enabled)

    def _view_file(self, index) -> None:
        if index.isValid():
            self.viewRequested.emit(self.file_ids[index.row()])

    def _run_stats(self, capture: Capture) -> FrameStats:
        profile = capture.profile
        rows = self.analysis.scope_for(profile) if self.use_scope.isChecked() else slice(0, len(profile))
        key = (profile, rows.start, rows.stop, self.analysis.target_fps)
        cached = self._cache.get(capture.identifier)
        if cached is None or cached[0] != key:
            cached = (key, summarize(profile, rows, self.analysis.target_fps))
            self._cache[capture.identifier] = cached
        return cached[1]

    def refresh(self) -> None:
        selected = set(self._selected())
        rows = []
        grouped: dict[str, list[FrameStats]] = {group: [] for group in GROUPS}
        for capture in self.captures:
            group = self.groups.get(capture.identifier)
            sample = self._run_stats(capture) if group is not None else None
            name = self.analysis.names.get(capture.identifier, capture.profile.path.name)
            metrics = (
                f"{sample.valid:,} / {sample.records:,}", _number(sample.fps), _number(sample.p95, 3),
                _number(sample.p99, 3), _number(sample.over_percent), _number(sample.memory_peak),
            ) if sample is not None else ("—",) * 6
            rows.append((name, tr(GROUPS.get(group, "未分组")), capture.profile.platform, *metrics))
            if sample is not None:
                grouped[group].append(sample)
        self.file_ids = [capture.identifier for capture in self.captures]
        self.run_model.set_rows(rows)
        selection = self.run_table.selectionModel()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row, identifier in enumerate(self.file_ids):
            if identifier in selected:
                selection.select(self.run_model.index(row, 0), flags)
        self._update_buttons()

        summary = []
        centers = []
        for key, label in GROUPS.items():
            runs = grouped[key]
            p95, p95_range, p95_spread = round_metric([run.p95 for run in runs if run.p95 is not None])
            over, over_range, over_spread = round_metric([run.over_percent for run in runs if run.over_percent is not None])
            centers.append((p95, over))
            summary.append((tr(label), f"{sum(run.valid > 0 for run in runs)} / {len(runs)}", _number(p95),
                            p95_range, p95_spread, _number(over), over_range, over_spread))
        (base_p95, base_over), (new_p95, new_over) = centers
        summary.append((tr("对比组 − 基准组"), "—", _difference(new_p95, base_p95), "—", "—",
                        _difference(new_over, base_over), "—", "—"))
        self.summary_model.set_rows(summary)
        scope = self.analysis.scope_label.text().removeprefix(tr("统计范围  ")) if self.use_scope.isChecked() else tr("各文件全程")
        self.scope_label.setText(tr("{0} · 目标 {1:g} FPS", scope, self.analysis.target_fps))
        self.scope_label.setToolTip(self.scope_label.text())
