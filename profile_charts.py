from __future__ import annotations

import math
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from html import escape

import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QHeaderView,
    QFrame, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QScrollArea, QSizePolicy, QSplitter,
    QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"
import pyqtgraph as pg

from profile_data import (
    CORE_FIELDS, FPS_FIELD, FRAME_TIME, KEY_METRICS, FieldKey, FrameStats, ProfileData,
    describe_frame, field_category, field_description, field_label, field_unit, finite_values, over_budget_runs, summarize,
)
from profile_i18n import tr
from profile_sessions import saved_field, saved_range
from profile_tables import FrozenTextTable, TextModel, action_button, plain_label, text_table


FILE_COLORS = ("#2458c6", "#c75521", "#137c69", "#8a39a6", "#aa253d", "#775309", "#00688d", "#4b5068")
LINE_STYLES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DashDotLine, Qt.PenStyle.DotLine)
CORE_COLORS = dict(zip(KEY_METRICS, ("#202b40", "#2458c6", "#137c69", "#8a39a6", "#c75521")))
CORE_TRENDS = ("核心耗时合览（当前文件）", -1)
CHARTS = (("趋势曲线", "trend"), ("分布直方图", "histogram"), ("累计分布", "cdf"),
          ("分位数柱状图", "percentiles"), ("多指标联动图", "linked"))
AXIS_LABELS = {"frame": "源文件帧序号", "time": "录制经过时间", "event": "相对事件时间（0 = 锚点）"}


@dataclass(eq=False)
class Capture:
    identifier: str
    profile: ProfileData
    appearance: int
    stamp: tuple[int, int, int] | None = None

    @property
    def color(self) -> str:
        return FILE_COLORS[self.appearance % len(FILE_COLORS)]

    @property
    def style(self):
        return LINE_STYLES[self.appearance % len(LINE_STYLES)]


@dataclass
class Trend:
    capture: Capture
    field: FieldKey
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class EventAnchor:
    sequence: int
    event: str = ""


class EventPicker(QDialog):
    def __init__(self, profile: ProfileData, name: str, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(tr("选择事件锚点"))
        self.resize(660, 400)
        layout = QVBoxLayout(self)
        source = plain_label(name, "panelTitle")
        source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        source.setToolTip(str(profile.path))
        layout.addWidget(source)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("搜索事件文字或源帧序号"))
        layout.addWidget(self.search)

        self.markers = profile.event_markers()
        model = TextModel((tr("源帧序号"), tr("录制时间 (s)"), "EVENTS"), self)
        model.set_rows((str(profile.sequences[row]), f"{profile.elapsed[row]:.3f}", label)
                       for row, label in self.markers)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setFilterKeyColumn(-1)
        self.table = text_table(self.proxy)
        self.table.setColumnWidth(0, 94)
        self.table.setColumnWidth(1, 115)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(self.accept)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox()
        self.confirm = buttons.addButton(tr("设为锚点"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("取消"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.table.selectionModel().currentChanged.connect(
            lambda current, _previous: self.confirm.setEnabled(current.isValid())
        )
        self.search.textChanged.connect(self._filter_events)
        self._filter_events("")
        self.search.setFocus()

    def _filter_events(self, text: str) -> None:
        self.proxy.setFilterFixedString(text.strip())
        if self.proxy.rowCount() and not self.table.currentIndex().isValid():
            self.table.selectRow(0)
        self.confirm.setEnabled(self.table.currentIndex().isValid())

    def selected_marker(self) -> tuple[int, str] | None:
        index = self.proxy.mapToSource(self.table.currentIndex())
        return self.markers[index.row()] if index.isValid() else None


class RangeViewBox(pg.ViewBox):
    rangeDragged = Signal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.selecting = False

    def mouseDragEvent(self, event, axis=None) -> None:
        if self.selecting and axis is None and event.button() == Qt.MouseButton.LeftButton:
            first = self.mapSceneToView(event.buttonDownScenePos()).x()
            last = self.mapSceneToView(event.scenePos()).x()
            event.accept()
            self.rangeDragged.emit(first, last, event.isFinish())
            return
        super().mouseDragEvent(event, axis)


class NativeUnitAxis(pg.AxisItem):
    def updateAutoSIPrefix(self) -> None:
        # CSV axes use explicit units. In particular, switching from a small
        # elapsed-time range must never scale subsequent source frame numbers.
        self.autoSIPrefixScale = 1.0
        self.labelUnitPrefix = ""
        self._updateLabel()


def trend_axis(plot: pg.PlotWidget, axis: str, key: FieldKey) -> None:
    plot.setLabel("bottom", tr(AXIS_LABELS[axis]), units=None if axis == "frame" else "s")
    label = tr("核心耗时") if key == CORE_TRENDS else escape(field_label(key))
    plot.setLabel("left", label, units="ms" if key == CORE_TRENDS else field_unit(key))


def plot_series(plot: pg.PlotWidget, trend: Trend, *, core: bool = False, rows: slice = slice(None)) -> None:
    x, y = trend.x[rows], trend.y[rows]
    finite = np.isfinite(y)
    if not finite.any():
        return
    sequences = trend.capture.profile.sequences[rows]
    gaps = np.flatnonzero(np.diff(sequences) > 1) + 1
    plot_x = np.insert(x, gaps, x[gaps]) if gaps.size else x
    plot_y = np.insert(y, gaps, np.nan) if gaps.size else y
    color = CORE_COLORS[trend.field[0]] if core else trend.capture.color
    style = Qt.PenStyle.SolidLine if core else trend.capture.style
    symbols = len(x) <= 24 or np.count_nonzero(finite) == 1
    curve = plot.plot(plot_x, plot_y, pen=pg.mkPen(color, width=2, style=style), connect="finite",
                      symbol="o" if symbols else None, symbolSize=5,
                      symbolPen=pg.mkPen(color), symbolBrush=pg.mkBrush(color))
    if not symbols and (gaps.size or not finite.all()):
        adjacent = (np.diff(sequences) == 1) & finite[1:] & finite[:-1]
        isolated = finite & ~np.r_[False, adjacent] & ~np.r_[adjacent, False]
        if isolated.any():
            plot.addItem(pg.ScatterPlotItem(x=x[isolated], y=y[isolated], size=6,
                                            pen=pg.mkPen(color), brush=pg.mkBrush(color)))
    if len(x) > 1000 and not gaps.size and finite.all():
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)


@dataclass(eq=False)
class LinkedPlot:
    view: RangeViewBox
    plot: pg.PlotWidget
    trends: list[Trend]
    hover: pg.InfiniteLine | None = None
    lock: pg.InfiniteLine | None = None
    region: pg.LinearRegionItem | None = None


def _caption(layout: QHBoxLayout, title: str, widget: QWidget, stretch: int = 0) -> None:
    label = plain_label(title)
    label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
    layout.addWidget(label)
    layout.addWidget(widget, stretch)


def _number(value: float | None, decimals: int = 2, suffix: str = "") -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:,.{decimals}f}{suffix}"


def _difference(value: float | None, base: float | None, decimals: int = 2) -> str:
    return "—" if value is None or base is None or not math.isfinite(value - base) else f"{value - base:+,.{decimals}f}"


def _axis_value(value: float, axis: str, *, compact: bool = False) -> str:
    if axis == "frame" or float(value).is_integer():
        return str(round(value))
    return f"{value:.10g}" if compact else repr(float(value))


def _icon(capture: Capture) -> QIcon:
    pixmap = QPixmap(25, 14)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QPen(QColor(capture.color), 2, capture.style))
    painter.drawLine(1, 7, 24, 7)
    painter.end()
    return QIcon(pixmap)


class AnalysisPage(QWidget):
    addRequested = Signal()
    removeRequested = Signal(str)
    activeRequested = Signal(str)
    framePicked = Signal(str, int)
    scopeChanged = Signal()
    frameTableRequested = Signal()
    exportRequested = Signal()
    copyRequested = Signal()

    def __init__(self):
        super().__init__()
        self.captures: dict[str, Capture] = {}
        self.names: dict[str, str] = {}
        self.hidden: set[str] = set()
        self.active: str | None = None
        self.selected: tuple[str, int] | None = None
        self.baseline: str | None = None
        self.interval: tuple[float, float] | None = None
        self.axis_intervals: dict[str, tuple[float, float] | None] = {}
        self.anchors: dict[ProfileData, EventAnchor] = {}
        self.anchor_preview: str | None = None
        self._committed_metric: FieldKey = FRAME_TIME
        self.linked_keys: list[FieldKey | None] = [None, None]
        self.linked_defaults: tuple[FieldKey | None, FieldKey | None] = (None, None)
        self.trends: list[Trend] = []
        self.distributions: list[tuple[Capture, np.ndarray, np.ndarray]] = []
        self.extent: tuple[float, float] | None = None
        self.region = None
        self.hover_line = None
        self.lock_line = None
        self.hovered = None
        self.stutter_context: tuple[ProfileData, str, float, slice, int | None] | None = None
        self.stutter_runs = np.empty((0, 2), dtype=np.intp)
        self.stutter_edges = np.empty((0, 2))
        self.stutter_anchor: int | None = None
        self.stutter_marks = None
        self.stutter_region = None
        self._build_ui()
        self._refresh()

    @property
    def chart(self) -> str:
        return self.chart_type.currentData()

    @property
    def timeline(self) -> bool:
        return self.anchor_preview is not None or self.chart in ("trend", "linked")

    @property
    def linked_fields(self) -> tuple[FieldKey | None, ...]:
        return tuple(key or default for key, default in zip(self.linked_keys, self.linked_defaults))

    def timeline_groups(self) -> list[tuple[FieldKey, list[Trend]]]:
        groups = [(self.metric, self.trends)]
        if self.chart == "linked":
            groups.extend((key, pane.trends) for key, pane in zip(self.linked_fields, self.linked_plots) if key is not None)
        return groups

    @property
    def axis(self) -> str:
        return self.axis_type.currentData()

    @property
    def metric(self) -> FieldKey:
        return self._committed_metric

    @property
    def is_scoped(self) -> bool:
        return self._effective_bounds() is not None

    @property
    def target_fps(self) -> float:
        return self.fps.value()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(7)

        settings = QHBoxLayout()
        add = action_button(tr("添加 CSV…"), self.addRequested.emit)
        add.setObjectName("primaryButton")
        settings.addWidget(add)
        self.chart_type = QComboBox()
        for name, chart in CHARTS:
            self.chart_type.addItem(tr(name), chart)
        self.chart_type.currentIndexChanged.connect(self._refresh)
        _caption(settings, tr("图表"), self.chart_type)
        self.metric_type = QComboBox()
        self.metric_type.setEditable(True)
        self.metric_type.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.metric_type.lineEdit().setPlaceholderText(tr("搜索并选择字段"))
        self.metric_type.lineEdit().editingFinished.connect(self._commit_metric_text)
        self.metric_type.setMinimumWidth(120)
        self.metric_type.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.metric_type.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.metric_type.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.metric_type.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.metric_type.currentIndexChanged.connect(self._metric_changed)
        _caption(settings, tr("指标"), self.metric_type, 1)
        self.axis_type = QComboBox()
        self.axis_type.addItem(tr("源帧序号"), "frame")
        self.axis_type.addItem(tr("录制经过时间"), "time")
        self.axis_type.addItem(tr("按事件对齐"), "event")
        self.axis_type.currentIndexChanged.connect(self._axis_changed)
        _caption(settings, tr("对齐"), self.axis_type)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 1000)
        self.fps.setDecimals(2)
        self.fps.setSingleStep(5)
        self.fps.setKeyboardTracking(False)
        self.fps.setValue(60)
        self.fps.setToolTip(tr("每帧预算使用 1000 ÷ 目标 FPS 的完整精度计算。"))
        self.fps.valueChanged.connect(self._budget_changed)
        _caption(settings, tr("目标 FPS"), self.fps)
        layout.addLayout(settings)

        self.linked_bar = QWidget()
        linked_layout = QHBoxLayout(self.linked_bar)
        linked_layout.setContentsMargins(0, 0, 0, 0)
        self.linked_metrics = []
        self.linked_values = []
        for index, label in enumerate((tr("图 2 指标"), tr("图 3 指标"))):
            editor = QComboBox()
            editor.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            editor.setMinimumContentsLength(14)
            editor.currentIndexChanged.connect(lambda _idx, slot=index: self._linked_metric_changed(slot))
            self.linked_metrics.append(editor)
            _caption(linked_layout, label, editor, 1)
            value = plain_label("—", "subtleText")
            value.setFixedWidth(96)
            linked_layout.addWidget(value)
            self.linked_values.append(value)
        self.expand_chart = action_button(tr("收起明细"), self._set_chart_expanded, checkable=True)
        self.expand_chart.setToolTip(tr("腾出空间显示联动图，也可拖动图下方的分隔条。"))
        linked_layout.addWidget(self.expand_chart)
        layout.addWidget(self.linked_bar)

        self.anchor_bar = QWidget()
        anchor_layout = QHBoxLayout(self.anchor_bar)
        anchor_layout.setContentsMargins(0, 0, 0, 0)
        anchor_layout.addWidget(plain_label(tr("当前文件锚点")))
        self.choose_event = action_button(tr("选择事件…"), self._choose_recorded_event)
        anchor_layout.addWidget(self.choose_event)
        self.pick_anchor = action_button(tr("曲线上选帧"), self._toggle_anchor_preview, checkable=True)
        anchor_layout.addWidget(self.pick_anchor)
        self.clear_anchor = action_button(tr("清除锚点"), self._clear_anchor)
        anchor_layout.addWidget(self.clear_anchor)
        self.anchor_status = plain_label("", "subtleText")
        self.anchor_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        anchor_layout.addWidget(self.anchor_status, 1)
        layout.addWidget(self.anchor_bar)
        self.cancel_anchor = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.cancel_anchor.activated.connect(self.pick_anchor.click)

        range_bar = QHBoxLayout()
        self.range_toggle = action_button(tr("框选区间"), self._set_drag_mode, checkable=True)
        self.range_toggle.setToolTip(tr("开启后在趋势图上按住左键拖选范围。"))
        range_bar.addWidget(self.range_toggle)
        self.range_start = QLineEdit()
        self.range_end = QLineEdit()
        for edit, hint in ((self.range_start, tr("起点")), (self.range_end, tr("终点"))):
            edit.setPlaceholderText(hint)
            edit.setFixedWidth(76)
            edit.returnPressed.connect(self._apply_range_text)
            range_bar.addWidget(edit)
        self.apply_range = action_button(tr("应用区间"), self._apply_range_text)
        range_bar.addWidget(self.apply_range)
        self.clear_range = action_button(tr("清除区间"), self._clear_interval)
        range_bar.addWidget(self.clear_range)
        self.common_scope = QCheckBox(tr("共同覆盖"))
        self.common_scope.setToolTip(tr("按可用文件的共同采样坐标范围计算。仍可用起点和终点继续缩小范围。"))
        self.common_scope.toggled.connect(self._scope_mode_changed)
        range_bar.addWidget(self.common_scope)
        self.scope_label = plain_label("", "subtleText")
        self.scope_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        range_bar.addWidget(self.scope_label, 1)
        range_bar.addWidget(action_button(tr("适应视图"), self._fit))
        self.report_button = QToolButton()
        self.report_button.setText(tr("对比结果"))
        self.report_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        report_menu = QMenu(self.report_button)
        report_menu.addAction(tr("导出 PNG 和 Excel…"), self.exportRequested.emit)
        report_menu.addAction(tr("复制对比摘要"), self.copyRequested.emit)
        self.report_button.setMenu(report_menu)
        range_bar.addWidget(self.report_button)
        layout.addLayout(range_bar)

        self.stutter_bar = QWidget()
        stutter_layout = QHBoxLayout(self.stutter_bar)
        stutter_layout.setContentsMargins(0, 0, 0, 0)
        stutter_layout.addWidget(plain_label(tr("卡顿跳转")))
        self.previous_stutter = action_button(tr("上一处"), lambda: self._jump_stutter(-1))
        self.next_stutter = action_button(tr("下一处"), lambda: self._jump_stutter(1))
        stutter_layout.addWidget(self.previous_stutter)
        stutter_layout.addWidget(self.next_stutter)
        self.stutter_status = plain_label("", "subtleText")
        self.stutter_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        stutter_layout.addWidget(self.stutter_status, 1)
        layout.addWidget(self.stutter_bar)

        self.core_controls = QWidget()
        core_layout = QHBoxLayout(self.core_controls)
        core_layout.setContentsMargins(0, 0, 0, 0)
        self.core_checks = {}
        for key, color in CORE_COLORS.items():
            checkbox = QCheckBox(key)
            checkbox.setChecked(True)
            checkbox.setStyleSheet(f"QCheckBox {{ color: {color}; }}")
            checkbox.toggled.connect(self._refresh)
            self.core_checks[key] = checkbox
            core_layout.addWidget(checkbox)
        core_layout.addStretch(1)
        layout.addWidget(self.core_controls)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.chart_splitter = splitter
        splitter.setChildrenCollapsible(False)
        chart_panel = QWidget()
        chart_layout = QHBoxLayout(chart_panel)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout = QVBoxLayout()
        plot_layout.setSpacing(5)
        self.readout = plain_label("", "plotReadout")
        self.readout.setFixedHeight(31)
        self.readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        plot_layout.addWidget(self.readout)
        self.view = RangeViewBox()
        self.view.rangeDragged.connect(self._drag_interval)
        self.view.sigYRangeChanged.connect(self._position_stutter_marks)
        axes = {side: NativeUnitAxis(orientation=side) for side in ("left", "bottom")}
        self.plot = pg.PlotWidget(viewBox=self.view, axisItems=axes, background="#ffffff")
        self.plot.setMinimumHeight(190)
        self.plot.plotItem.layout.setContentsMargins(0, 0, 0, 9)
        self.plot.showGrid(x=True, y=True, alpha=0.13)
        self.plot.getAxis("left").setWidth(68)
        self.plot.getAxis("bottom").setHeight(45)
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).setPen(pg.mkPen("#708198"))
            self.plot.getAxis(axis).setTextPen(pg.mkPen("#46556a"))
        self.plot.scene().sigMouseClicked.connect(self._chart_clicked)
        self._hover_proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=45, slot=self._chart_hovered)
        self.linked_plots: list[LinkedPlot] = []
        self._linked_hover_proxies = []
        self.plot.viewport().installEventFilter(self)
        self.plot_pages = QStackedWidget()
        single_page = QWidget()
        self.single_layout = QVBoxLayout(single_page)
        self.single_layout.setContentsMargins(0, 0, 0, 0)
        self.single_layout.addWidget(self.plot)
        self.plot_pages.addWidget(single_page)
        self.linked_scroll = QScrollArea()
        self.linked_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.linked_scroll.setWidgetResizable(True)
        self.linked_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        linked_stack = QWidget()
        self.linked_stack_layout = QVBoxLayout(linked_stack)
        self.linked_stack_layout.setContentsMargins(0, 0, 0, 0)
        self.linked_stack_layout.setSpacing(4)
        self.linked_scroll.setWidget(linked_stack)
        self.plot_pages.addWidget(self.linked_scroll)
        plot_layout.addWidget(self.plot_pages, 1)
        for _ in self.linked_metrics:
            view = RangeViewBox()
            view.rangeDragged.connect(self._drag_interval)
            axes = {side: NativeUnitAxis(orientation=side) for side in ("left", "bottom")}
            plot = pg.PlotWidget(viewBox=view, axisItems=axes, background="#ffffff")
            plot.plotItem.layout.setContentsMargins(0, 0, 0, 9)
            plot.setMinimumHeight(106)
            plot.showGrid(x=True, y=True, alpha=0.13)
            plot.getAxis("left").setWidth(68)
            plot.getAxis("bottom").setHeight(38)
            for axis in ("left", "bottom"):
                plot.getAxis(axis).setPen(pg.mkPen("#708198"))
                plot.getAxis(axis).setTextPen(pg.mkPen("#46556a"))
                plot.getAxis(axis).enableAutoSIPrefix(False)
            plot.setXLink(self.view)
            pane = LinkedPlot(view, plot, [])
            self.linked_plots.append(pane)
            plot.scene().sigMouseClicked.connect(lambda event, source=pane: self._chart_clicked(event, source))
            self._linked_hover_proxies.append(pg.SignalProxy(
                plot.scene().sigMouseMoved, rateLimit=45, slot=lambda args, source=pane: self._chart_hovered(args, source)
            ))
            plot.viewport().installEventFilter(self)
            self.linked_stack_layout.addWidget(plot, 1)
        chart_layout.addLayout(plot_layout, 1)

        sources = QWidget()
        sources.setMinimumWidth(157)
        sources.setMaximumWidth(250)
        source_layout = QVBoxLayout(sources)
        source_layout.setContentsMargins(3, 0, 0, 0)
        source_layout.addWidget(plain_label(tr("对比文件"), "panelTitle"))
        self.files = QListWidget()
        self.files.setAlternatingRowColors(True)
        self.files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.files.itemChanged.connect(self._visibility_changed)
        self.files.currentItemChanged.connect(self._file_current_changed)
        source_layout.addWidget(self.files, 1)
        file_buttons = QHBoxLayout()
        self.only_button = action_button(tr("仅看当前"), self._only_current)
        file_buttons.addWidget(self.only_button)
        self.show_all = action_button(tr("全部显示"), self._show_all)
        file_buttons.addWidget(self.show_all)
        source_layout.addLayout(file_buttons)
        self.remove_button = action_button(tr("移出对比"), self._remove_current)
        source_layout.addWidget(self.remove_button)
        chart_layout.addWidget(sources)
        splitter.addWidget(chart_panel)

        self.details = QTabWidget()
        stats_page = QWidget()
        stats_layout = QVBoxLayout(stats_page)
        stats_layout.setContentsMargins(5, 5, 5, 5)
        stats_bar = QHBoxLayout()
        self.base_file = QComboBox()
        self.base_file.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.base_file.setMinimumContentsLength(18)
        self.base_file.setMaximumWidth(290)
        self.base_file.setToolTip(tr("选择 A/B 基准。比较时请核对设备、场景和画质是否相同。"))
        self.base_file.currentIndexChanged.connect(self._baseline_changed)
        _caption(stats_bar, tr("对比基准"), self.base_file)
        self.delta_mode = QCheckBox(tr("显示相对基准差值"))
        self.delta_mode.toggled.connect(self._refresh_stats)
        stats_bar.addWidget(self.delta_mode)
        self.budget_label = plain_label("", "subtleText")
        self.budget_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stats_bar.addWidget(self.budget_label, 1)
        stats_layout.addLayout(stats_bar)
        self.stats_notice = plain_label("", "subtleText")
        self.stats_notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        stats_layout.addWidget(self.stats_notice)
        self.stats_model = TextModel((), self)
        self.stats_grid = FrozenTextTable(self.stats_model)
        self.stats_table = self.stats_grid.data
        self.stats_grid.names.doubleClicked.connect(self._stats_clicked)
        self.stats_table.doubleClicked.connect(self._stats_clicked)
        stats_layout.addWidget(self.stats_grid, 1)
        self.details.addTab(stats_page, tr("对比统计"))

        frame_page = QWidget()
        frame_layout = QHBoxLayout(frame_page)
        frame_layout.setContentsMargins(5, 5, 5, 5)
        frame_card = QVBoxLayout()
        self.frame_title = plain_label(tr("尚未选择帧"), "panelTitle")
        self.frame_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        frame_card.addWidget(self.frame_title)
        self.frame_text = plain_label(tr("点击趋势曲线或数据表中的帧。"), "frameReadout")
        self.frame_text.setWordWrap(True)
        self.frame_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.frame_text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll.setWidget(self.frame_text)
        frame_card.addWidget(scroll, 1)
        self.frame_table_button = action_button(tr("查看该帧分类数据"), self.frameTableRequested.emit)
        frame_card.addWidget(self.frame_table_button, 0, Qt.AlignmentFlag.AlignLeft)
        frame_layout.addLayout(frame_card, 2)
        self.frame_model = TextModel((tr("分类"), tr("字段"), tr("源数值")), self)
        self.frame_table = text_table(self.frame_model)
        self.frame_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.frame_table.setColumnWidth(0, 105)
        self.frame_table.setColumnWidth(2, 102)
        frame_layout.addWidget(self.frame_table, 3)
        self.details.addTab(frame_page, tr("当前帧"))
        splitter.addWidget(self.details)
        splitter.setSizes([425, 240])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

    def set_captures(self, captures: list[Capture], active: str | None) -> None:
        preview = self.captures.get(self.anchor_preview)
        self.captures = {capture.identifier: capture for capture in captures}
        self.active = active
        if preview is not self.captures.get(active):
            self.anchor_preview = None
        self.anchors = {capture.profile: self.anchors[capture.profile] for capture in captures
                        if capture.profile in self.anchors}
        self.hidden.intersection_update(self.captures)
        counts = Counter(capture.profile.path.name.casefold() for capture in captures)
        self.names = {}
        with QSignalBlocker(self.files):
            self.files.clear()
            for capture in captures:
                profile = capture.profile
                name = profile.path.name
                if counts[name.casefold()] > 1:
                    name = f"{name} ({profile.path.parent.name} · {capture.appearance + 1})"
                self.names[capture.identifier] = name
                item = QListWidgetItem(_icon(capture), name)
                item.setData(Qt.ItemDataRole.UserRole, capture.identifier)
                info = "\n".join(filter(None, (profile.source_details(), profile.gpu_status())))
                item.setToolTip(info)
                item.setCheckState(Qt.CheckState.Unchecked if capture.identifier in self.hidden else Qt.CheckState.Checked)
                self.files.addItem(item)
                if capture.identifier == active:
                    self.files.setCurrentItem(item)
        self._populate_metrics()
        self._populate_baselines()
        self._refresh()
        if preview is not None and self.anchor_preview is None:
            self._fit()
        self._refresh_frame()
        self.scopeChanged.emit()

    def _metric_index(self, key: FieldKey) -> int:
        return next((index for index in range(self.metric_type.count()) if self.metric_type.itemData(index) == key), -1)

    def _metric_changed(self, index: int) -> None:
        key = self.metric_type.itemData(index) if index >= 0 else None
        if key is not None and self._committed_metric != tuple(key):
            self._committed_metric = tuple(key)
            self._refresh()

    def _commit_metric_text(self) -> None:
        editor = self.metric_type.lineEdit()
        query = editor.text().strip()
        index = self.metric_type.findText(query, Qt.MatchFlag.MatchFixedString)
        if index >= 0:
            self.metric_type.setCurrentIndex(index)
            self._metric_changed(index)
            editor.setText(self.metric_type.itemText(self.metric_type.currentIndex()))
            return
        selected = self._metric_index(self.metric)
        with QSignalBlocker(self.metric_type):
            self.metric_type.setCurrentIndex(selected)
            editor.setText(self.metric_type.itemText(selected) if selected >= 0 else "")
        if query and selected >= 0:
            self._readout_text(tr("未匹配字段 {0} · 当前指标 {1}", query, field_label(self.metric)))

    def _populate_metrics(self) -> None:
        previous = self.metric
        keys = dict.fromkeys(key for capture in self.captures.values() for key in capture.profile.fields
                             if key[0].casefold() != "events")
        preferred = [(name, 1) for name in CORE_FIELDS if (name, 1) in keys]
        others = sorted((key for key in keys if key not in preferred), key=lambda key: (key[0].casefold(), key[1]))
        with QSignalBlocker(self.metric_type):
            self.metric_type.clear()
            ordered = [*preferred, *([FPS_FIELD] if FRAME_TIME in keys else []), *others]
            if any((name, 1) in keys for name in KEY_METRICS):
                ordered.append(CORE_TRENDS)
            for key in ordered:
                self.metric_type.addItem(field_label(key), key)
                tooltip = tr("当前文件的 Game、Render、RHI、GPU 和整帧耗时") if key == CORE_TRENDS else field_description(key[0])
                self.metric_type.setItemData(self.metric_type.count() - 1, tooltip, Qt.ItemDataRole.ToolTipRole)
            index = self._metric_index(previous)
            if index < 0:
                index = self._metric_index(FRAME_TIME)
            self.metric_type.setCurrentIndex(max(0, index))
            selected = self.metric_type.currentData()
            self._committed_metric = tuple(selected) if selected is not None else FRAME_TIME
        memory = next((key for key in ordered if key[0] in ("VirtualUsedMB", "ExtendedUsedMB")
                       or field_category(key[0]) == "内存与渲染资源"), None)
        if ("PhysicalUsedMB", 1) in keys:
            memory = ("PhysicalUsedMB", 1)
        io = next((key for key in ordered if field_category(key[0]) == "文件IO与加载"), None)
        self.linked_defaults = (memory, io)
        for index, (editor, default) in enumerate(zip(self.linked_metrics, self.linked_defaults)):
            label = field_label(default) if default is not None else (tr("无内存字段") if index == 0 else tr("无读盘字段"))
            with QSignalBlocker(editor):
                editor.clear()
                editor.addItem(tr("自动 · {0}", label), None)
                for key in ordered:
                    if key != CORE_TRENDS:
                        editor.addItem(field_label(key), key)
                        editor.setItemData(editor.count() - 1, field_description(key[0]), Qt.ItemDataRole.ToolTipRole)
                editor.setCurrentIndex(self._linked_index(index, self.linked_keys[index]))
                self.linked_keys[index] = editor.currentData()

    def _linked_index(self, slot: int, key: FieldKey | None) -> int:
        editor = self.linked_metrics[slot]
        return next((index for index in range(editor.count()) if editor.itemData(index) == key), 0)

    def _linked_metric_changed(self, slot: int) -> None:
        self.linked_keys[slot] = self.linked_metrics[slot].currentData()
        self._refresh_plot()

    def view_settings(self) -> dict:
        zoom = self.view.viewRange()[0] if self.timeline and self.extent is not None and self.anchor_preview is None else None
        return {
            "chart": self.chart, "axis": self.axis, "metric": self.metric, "linked": self.linked_keys[:],
            "fps": self.target_fps, "ranges": self.axis_intervals.copy(), "zoom": zoom,
            "common": self.common_scope.isChecked(), "delta": self.delta_mode.isChecked(),
            "detail_tab": self.details.currentIndex(),
            "core": [key for key, checkbox in self.core_checks.items() if checkbox.isChecked()],
        }

    def restore_view(self, state: dict, *, has_baseline: bool) -> None:
        axis = state.get("axis", "frame")
        if not isinstance(axis, str) or axis not in AXIS_LABELS:
            axis = "frame"
        ranges = state.get("ranges")
        self.axis_intervals = {kind: saved_range(ranges.get(kind), kind) for kind in AXIS_LABELS} if isinstance(ranges, dict) else {}
        chart = state.get("chart")
        metric = saved_field(state.get("metric"))
        linked = state.get("linked")
        fps = state.get("fps")
        self.anchor_preview = None
        self.range_toggle.setChecked(False)
        self._set_drag_mode(False)
        with ExitStack() as blocked:
            for widget in (self.axis_type, self.chart_type, self.metric_type, *self.linked_metrics, self.fps,
                           self.common_scope, self.delta_mode, *self.core_checks.values()):
                blocked.enter_context(QSignalBlocker(widget))
            self.axis_type.setCurrentIndex(self.axis_type.findData(axis))
            self.chart_type.setCurrentIndex(max(0, self.chart_type.findData(chart)) if isinstance(chart, str) else 0)
            metric_index = self._metric_index(metric) if metric is not None else -1
            self.metric_type.setCurrentIndex(metric_index if metric_index >= 0 else max(0, self._metric_index(FRAME_TIME)))
            chosen = self.metric_type.currentData()
            self._committed_metric = tuple(chosen) if chosen is not None else FRAME_TIME
            for slot, control in enumerate(self.linked_metrics):
                key = saved_field(linked[slot]) if isinstance(linked, list) and slot < len(linked) else None
                control.setCurrentIndex(self._linked_index(slot, key))
                self.linked_keys[slot] = control.currentData()
            self.fps.setValue(fps if type(fps) in (int, float) and 1 <= fps <= 1000 else 60)
            self.common_scope.setChecked(state.get("common") is True)
            self.delta_mode.setChecked(has_baseline and state.get("delta") is True)
            core = state.get("core")
            for key, checkbox in self.core_checks.items():
                checkbox.setChecked(not isinstance(core, list) or key in core)
        self._set_interval(self.axis_intervals.get(self.axis), refresh=False)
        self._refresh()
        self._fit()
        zoom = saved_range(state.get("zoom"), "event")
        if self.timeline and zoom is not None and zoom[0] < zoom[1] and self.extent is not None:
            if zoom[0] <= self.extent[1] and zoom[1] >= self.extent[0]:
                self.view.setXRange(*zoom, padding=0)
        self.details.setCurrentIndex(1 if state.get("detail_tab") == 1 else 0)
        self._refresh_frame()
        self.scopeChanged.emit()

    def _visible(self) -> list[Capture]:
        return [capture for key, capture in self.captures.items() if key not in self.hidden]

    def _populate_baselines(self) -> None:
        with QSignalBlocker(self.base_file):
            self.base_file.clear()
            for capture in self.captures.values():
                name = self.names[capture.identifier]
                if capture.identifier in self.hidden:
                    name += tr("（已隐藏）")
                self.base_file.addItem(name, capture.identifier)
                self.base_file.setItemData(self.base_file.count() - 1, capture.profile.source_details(), Qt.ItemDataRole.ToolTipRole)
            index = self.base_file.findData(self.baseline)
            self.base_file.setCurrentIndex(max(0, index))
        self.baseline = self.base_file.currentData()

    def _baseline_changed(self) -> None:
        self.baseline = self.base_file.currentData()
        self._refresh_stats()

    def _file_current_changed(self, item: QListWidgetItem | None, _previous) -> None:
        if item is not None:
            self.activeRequested.emit(item.data(Qt.ItemDataRole.UserRole))

    def _visibility_changed(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden.discard(key)
        else:
            self.hidden.add(key)
        self._populate_baselines()
        self._refresh()
        self.scopeChanged.emit()

    def _set_visibility(self, hidden: set[str]) -> None:
        self.hidden = hidden
        with QSignalBlocker(self.files):
            for index in range(self.files.count()):
                item = self.files.item(index)
                check = item.data(Qt.ItemDataRole.UserRole) not in hidden
                item.setCheckState(Qt.CheckState.Checked if check else Qt.CheckState.Unchecked)
        self._populate_baselines()
        self._refresh()
        self.scopeChanged.emit()

    def reveal_captures(self, identifiers: set[str]) -> None:
        if self.hidden & identifiers:
            self._set_visibility(self.hidden - identifiers)

    def _only_current(self) -> None:
        if self.active is not None:
            self._set_visibility(set(self.captures) - {self.active})

    def _remove_current(self) -> None:
        item = self.files.currentItem()
        if item is not None:
            self.removeRequested.emit(item.data(Qt.ItemDataRole.UserRole))

    def set_active(self, identifier: str | None) -> None:
        changed = self.active != identifier
        self.active = identifier
        with QSignalBlocker(self.files):
            for index in range(self.files.count()):
                item = self.files.item(index)
                if item.data(Qt.ItemDataRole.UserRole) == identifier:
                    self.files.setCurrentItem(item)
                    break
        if changed:
            was_previewing = self.anchor_preview is not None
            self.anchor_preview = None
            if self.metric == CORE_TRENDS or was_previewing:
                self._refresh_plot()
                if was_previewing:
                    self._fit()
            else:
                self._refresh_anchor_controls()
                self._refresh_stutters()

    def _anchor_sequence(self, data: ProfileData) -> int | None:
        anchor = self.anchors.get(data) if self.axis == "event" else None
        return anchor.sequence if anchor is not None else None

    def _coordinates(self, data: ProfileData) -> np.ndarray | None:
        return data.coordinates(self.axis, self._anchor_sequence(data))

    def _extent(self, data: ProfileData) -> tuple[float, float] | None:
        return data.extent(self.axis, self._anchor_sequence(data))

    def scope_for(self, data: ProfileData) -> slice:
        bounds = self._effective_bounds()
        if bounds is not None and bounds[0] > bounds[1]:
            return slice(0, 0)
        return data.rows_in(self.axis, bounds, self._anchor_sequence(data))

    def _effective_bounds(self) -> tuple[float, float] | None:
        if not self.common_scope.isChecked() or len(self._visible()) < 2:
            return self.interval
        scopes = [extent for capture in self._visible() if (extent := self._extent(capture.profile)) is not None]
        if len(scopes) < 2:
            return self.interval
        if self.interval is not None:
            scopes.append(self.interval)
        return max(start for start, _ in scopes), min(end for _, end in scopes)

    def _scope_mode_changed(self) -> None:
        self._refresh()
        self.scopeChanged.emit()

    def _show_all(self) -> None:
        self._set_visibility(set())

    def _axis_changed(self) -> None:
        self.anchor_preview = None
        self._set_interval(self.axis_intervals.get(self.axis), refresh=False)
        self._refresh()
        self._fit()
        self.scopeChanged.emit()

    def _refresh_anchor_controls(self) -> None:
        show = self.axis == "event"
        previewing = self.anchor_preview is not None
        self.anchor_bar.setVisible(show)
        minimum = 132 if show else 190
        if self.chart == "linked" and not previewing and any(key is not None for key in self.linked_fields):
            minimum = 78
        self.plot.setMinimumHeight(minimum)
        self.chart_type.setEnabled(not previewing)
        self.metric_type.setEnabled(not previewing)
        self.cancel_anchor.setEnabled(previewing)
        with QSignalBlocker(self.pick_anchor):
            self.pick_anchor.setChecked(previewing)
            self.pick_anchor.setText(tr("取消选帧") if previewing else tr("曲线上选帧"))
        self._set_drag_mode(self.view.selecting)
        with QSignalBlocker(self.files):
            for row in range(self.files.count()):
                item = self.files.item(row)
                identifier = item.data(Qt.ItemDataRole.UserRole)
                profile = self.captures[identifier].profile
                name = self.names[identifier]
                if show:
                    mark = tr("已对齐") if profile in self.anchors else (tr("缺少录制时间") if profile.elapsed is None else tr("待设锚点"))
                    name = f"{name} · {mark}"
                item.setText(name)
        if not show:
            return
        capture = self.captures.get(self.active)
        data = capture.profile if capture is not None else None
        anchor = self.anchors.get(data)
        can_set = data is not None and data.elapsed is not None
        has_events = data is not None and any(key[0].casefold() == "events" for key in data.fields)
        self.choose_event.setEnabled(can_set and has_events and not previewing)
        self.choose_event.setToolTip(tr("在 EVENTS 中搜索标记") if has_events else tr("此文件没有 EVENTS 字段"))
        self.pick_anchor.setEnabled(can_set)
        self.pick_anchor.setToolTip(tr("先预览当前文件，点击所需帧。选帧时可按 Esc 取消。"))
        self.clear_anchor.setEnabled(anchor is not None and not previewing)
        count = tr("已对齐 {0}/{1}", len(self.anchors), len(self.captures))
        if data is None:
            text = tr("添加 CSV 后可设置事件锚点")
        elif not can_set:
            text = tr("{0} · 当前文件需要完整的 FrameTime 才能按秒对齐", count)
        elif previewing:
            text = tr("{0} · 在预览曲线上选一帧，按 Esc 取消", count)
        elif anchor is None:
            hint = tr("选择事件或在曲线上选帧") if has_events else tr("此文件无 EVENTS，可在曲线上选帧")
            text = f"{count} · {hint}"
        else:
            label = " ".join(anchor.event.splitlines()) or tr("手动选帧")
            text = tr("{0} · 第 {1:,} 帧 = 0 秒 · {2}", count, anchor.sequence, label)
        if capture is not None and capture.identifier in self.hidden and not previewing:
            text += tr(" · 当前文件已隐藏")
        self.anchor_status.setText(text)
        self.anchor_status.setToolTip(f"{text}\n{data.path}" if data is not None else text)

    def _choose_recorded_event(self) -> None:
        capture = self.captures.get(self.active)
        if capture is None or capture.profile.elapsed is None:
            return
        profile = capture.profile
        if not profile.event_markers():
            QMessageBox.information(self, tr("没有事件标记"), tr("这个文件的 EVENTS 为空，可以用「曲线上选帧」设置锚点。"))
            return
        dialog = EventPicker(profile, self.names[capture.identifier], self)
        marker = dialog.selected_marker() if dialog.exec() == QDialog.DialogCode.Accepted else None
        dialog.deleteLater()
        if marker is not None:
            row, label = marker
            self._set_anchor(capture, EventAnchor(int(profile.sequences[row]), label))

    def _toggle_anchor_preview(self, checked: bool) -> None:
        self.anchor_preview = self.active if checked else None
        self.range_toggle.setChecked(False)
        self._set_drag_mode(False)
        self._refresh_plot()
        self._fit()

    def _clear_anchor(self) -> None:
        capture = self.captures.get(self.active)
        if capture is not None:
            self._set_anchor(capture, None)

    def _set_anchor(self, capture: Capture, anchor: EventAnchor | None) -> None:
        if self.captures.get(capture.identifier) is not capture:
            return
        if anchor is None:
            self.anchors.pop(capture.profile, None)
        else:
            self.anchors[capture.profile] = anchor
        self.anchor_preview = None
        self._refresh()
        self._fit()
        self.scopeChanged.emit()
        if anchor is not None and capture.identifier == self.active:
            self.framePicked.emit(capture.identifier, anchor.sequence)

    def _budget_changed(self) -> None:
        self._refresh()
        self._refresh_frame()

    def _set_drag_mode(self, checked: bool) -> None:
        self.view.selecting = checked
        crosshair = checked or self.anchor_preview is not None
        self.plot.viewport().setCursor(Qt.CursorShape.CrossCursor if crosshair else Qt.CursorShape.ArrowCursor)
        for pane in self.linked_plots:
            pane.view.selecting = checked
            pane.plot.viewport().setCursor(Qt.CursorShape.CrossCursor if checked else Qt.CursorShape.ArrowCursor)

    def _fit(self) -> None:
        if self.chart == "linked" and self.anchor_preview is None and self.extent is not None:
            for view in (self.view, *(pane.view for pane in self.linked_plots)):
                view.enableAutoRange(axis=pg.ViewBox.YAxis)
            first, last = self.extent
            if first == last:
                first, last = first - 0.5, last + 0.5
            self.view.setXRange(first, last, padding=0.04)
        else:
            self.view.enableAutoRange()

    def _apply_range_text(self) -> None:
        try:
            left, right = (float(edit.text().strip()) for edit in (self.range_start, self.range_end))
            if not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError
            if self.axis == "frame" and (left < 1 or right < 1 or not left.is_integer() or not right.is_integer()):
                raise ValueError
            if self.axis == "time" and min(left, right) < 0:
                raise ValueError
        except ValueError:
            unit = {"frame": tr("大于 0 的整数帧号"), "time": tr("非负秒数"), "event": tr("有效的相对秒数")}[self.axis]
            self.scope_label.setText(tr("请输入{0}。", unit))
            return
        self._set_interval(tuple(sorted((left, right))))

    def _clear_interval(self) -> None:
        self._set_interval(None)

    def _drag_interval(self, first: float, last: float, finished: bool) -> None:
        if self.extent is None:
            return
        low, high = self.extent
        bounds = tuple(sorted(min(high, max(low, value)) for value in (first, last)))
        if self.axis == "frame":
            bounds = tuple(round(value) for value in bounds)
        if finished:
            self.range_toggle.setChecked(False)
            self._set_drag_mode(False)
            self._set_interval(bounds)
        else:
            self._display_region(bounds)

    def _set_interval(self, bounds: tuple[float, float] | None, *, refresh: bool = True) -> None:
        changed = self.interval != bounds
        self.interval = bounds
        self.axis_intervals[self.axis] = bounds
        for index, edit in enumerate((self.range_start, self.range_end)):
            text = "" if bounds is None else _axis_value(bounds[index], self.axis)
            edit.setText(text)
            edit.setToolTip(text)
        self._update_scope_label()
        if refresh:
            if self.timeline:
                self._display_scope()
                self._refresh_stutters()
            else:
                self._refresh_plot()
            self._refresh_stats()
        if changed:
            self.scopeChanged.emit()

    def _update_scope_label(self) -> None:
        previewing = self.anchor_preview is not None
        visible = self._visible()
        count = sum(capture.profile in self.anchors for capture in visible) if self.axis == "event" else len(visible)
        for control in (self.range_start, self.range_end, self.apply_range):
            control.setEnabled(not previewing)
        self.clear_range.setEnabled(not previewing and self.interval is not None)
        self.common_scope.setEnabled(not previewing and count >= 2)
        bounds = self._effective_bounds()
        if bounds is None:
            text = tr("统计范围  已对齐文件全程") if self.axis == "event" else tr("统计范围  各文件全程")
        elif bounds[0] > bounds[1]:
            text = tr("统计范围  无共同覆盖")
        else:
            unit = tr("帧") if self.axis == "frame" else tr("秒")
            first, last = (_axis_value(value, self.axis, compact=True) for value in bounds)
            text = tr("统计范围  {0}–{1} {2}", first, last, unit)
        self.scope_label.setText(text)
        self.scope_label.setToolTip(text)

    def _display_scope(self) -> None:
        if self.anchor_preview is not None:
            return
        bounds = self._effective_bounds()
        if bounds is not None and self.extent is not None:
            low, high = max(bounds[0], self.extent[0]), min(bounds[1], self.extent[1])
            bounds = (low, high) if low <= high else None
        self._display_region(bounds)

    def _display_region(self, bounds: tuple[float, float] | None) -> None:
        if not self.timeline or self.extent is None:
            return
        if self.region is None and bounds is not None:
            self.region = pg.LinearRegionItem(values=bounds, brush=(46, 111, 219, 32), pen=pg.mkPen("#2e6fdb"))
            self.region.setZValue(-4)
            self.region.sigRegionChangeFinished.connect(self._region_finished)
            self.plot.addItem(self.region, ignoreBounds=True)
        if self.region is not None:
            self.region.setVisible(bounds is not None)
            if bounds is not None:
                with QSignalBlocker(self.region):
                    self.region.setRegion(bounds)
        if self.chart == "linked":
            for pane in self.linked_plots:
                if pane.plot.isHidden():
                    continue
                if pane.region is None and bounds is not None:
                    pane.region = pg.LinearRegionItem(values=bounds, movable=False, brush=(46, 111, 219, 32),
                                                      pen=pg.mkPen(None))
                    pane.region.setZValue(-4)
                    pane.plot.addItem(pane.region, ignoreBounds=True)
                if pane.region is not None:
                    pane.region.setVisible(bounds is not None)
                    if bounds is not None:
                        pane.region.setRegion(bounds)

    def _region_finished(self) -> None:
        bounds = self.region.getRegion()
        if self.axis == "frame":
            bounds = tuple(max(1, round(value)) for value in bounds)
        elif self.axis == "time":
            bounds = tuple(max(0.0, value) for value in bounds)
        self._set_interval(bounds)

    def _refresh_stutters(self) -> None:
        capture = self.captures.get(self.active)
        show = (
            self.timeline and self.anchor_preview is None and capture is not None
            and (self.axis != "event" or capture.profile in self.anchors)
        )
        self.stutter_bar.setVisible(show)
        context = None
        if show and self.active not in self.hidden:
            profile = capture.profile
            if self._coordinates(profile) is not None:
                context = (profile, self.axis, self.target_fps, self.scope_for(profile), self._anchor_sequence(profile))
        changed = context != self.stutter_context
        if changed:
            self.stutter_context = context
            self.stutter_anchor = None
            self.stutter_runs = np.empty((0, 2), dtype=np.intp)
            self.stutter_edges = np.empty((0, 2))
            if context is not None:
                profile, axis, target_fps, rows, anchor = context
                self.stutter_runs = over_budget_runs(profile, rows, target_fps)
                first, last = self.stutter_runs.T
                x = profile.coordinates(axis, anchor)
                if axis == "frame":
                    self.stutter_edges = np.column_stack((x[first] - 0.5, x[last] + 0.5))
                else:
                    self.stutter_edges = np.column_stack((x[first], x[last] + profile.numbers(FRAME_TIME)[last] / 1000.0))

        draw = bool(len(self.stutter_edges)) and self.extent is not None
        if draw and (changed or self.stutter_marks is None):
            if self.stutter_marks is None:
                self.stutter_marks = pg.PlotCurveItem(pen=pg.mkPen("#bd681b", width=4), connect="pairs")
                self.stutter_marks.setZValue(1)
                self.plot.addItem(self.stutter_marks, ignoreBounds=True)
            edges = self.stutter_edges.ravel()
            self.stutter_marks.setData(x=edges, y=np.zeros_like(edges))
        if self.stutter_marks is not None:
            self.stutter_marks.setVisible(draw)
            self._position_stutter_marks()
        self._refresh_stutter_readout()

    def _position_stutter_marks(self) -> None:
        if self.stutter_marks is not None:
            low, high = self.view.viewRange()[1]
            self.stutter_marks.setPos(0, low + 0.035 * (high - low))

    def _stutter_indices(self) -> tuple[int | None, int, int]:
        if self.stutter_anchor is None or not len(self.stutter_runs):
            return None, -1, 0
        before = int(self.stutter_runs[:, 0].searchsorted(self.stutter_anchor, side="right")) - 1
        if before >= 0 and self.stutter_anchor <= self.stutter_runs[before, 1]:
            return before, before - 1, before + 1
        return None, before, before + 1

    def _refresh_stutter_readout(self) -> None:
        current, previous, following = self._stutter_indices()
        count = len(self.stutter_runs)
        self.previous_stutter.setEnabled(previous >= 0)
        self.next_stutter.setEnabled(following < count)
        if self.stutter_region is not None:
            self.stutter_region.hide()
        if self.stutter_bar.isHidden():
            return
        capture = self.captures[self.active]
        profile = capture.profile
        tip = f"{self.names[capture.identifier]}\n{profile.path}"
        if self.active in self.hidden:
            text = tr("请在对比文件中勾选当前文件")
        elif self.stutter_context is None:
            text = tr("当前文件缺少完整录制时间，可切换到源帧序号")
        elif not count:
            rows = self.stutter_context[3]
            valid = np.any(profile.numbers(FRAME_TIME)[rows] > 0)
            text = tr("当前范围无超预算帧") if valid else tr("当前范围无有效 FrameTime")
        elif current is None:
            text = tr("当前范围 {0:,} 段超预算 · 橙色条为卡顿位置", count)
        else:
            first, last = self.stutter_runs[current]
            values = profile.numbers(FRAME_TIME)[first:last + 1]
            peak = first + int(values.argmax())
            start_sequence, end_sequence = profile.sequences[[first, last]]
            sequence = f"{start_sequence:,}" if first == last else f"{start_sequence:,}–{end_sequence:,}"
            text = (tr("{0:,}/{1:,} 段 · 第 {2} 帧 · 持续 {3:,.2f} ms · 峰值 {4} ms", current + 1, count, sequence, values.sum(), profile.raw(FRAME_TIME, peak)))
            tip += tr("\n该段共 {0:,} 帧，峰值在第 {1:,} 帧。", last - first + 1, profile.sequences[peak])
            if self.extent is not None:
                edges = tuple(self.stutter_edges[current])
                if self.stutter_region is None:
                    self.stutter_region = pg.LinearRegionItem(
                        values=edges, movable=False, pen=pg.mkPen(None), brush=pg.mkBrush(189, 104, 27, 38),
                    )
                    self.stutter_region.setZValue(-3)
                    self.plot.addItem(self.stutter_region, ignoreBounds=True)
                self.stutter_region.setRegion(edges)
                self.stutter_region.show()
        self.stutter_status.setText(text)
        self.stutter_status.setToolTip(
            tr("{0}\n{1}\n按目标 FPS 标记当前统计范围内连续的超预算帧。", text, tip)
        )

    def _jump_stutter(self, direction: int) -> None:
        _, previous, following = self._stutter_indices()
        index = previous if direction < 0 else following
        if not 0 <= index < len(self.stutter_runs):
            return
        capture = self.captures[self.active]
        profile = capture.profile
        first, last = self.stutter_runs[index]
        peak = first + int(profile.numbers(FRAME_TIME)[first:last + 1].argmax())
        if not any(series.capture is capture and np.isfinite(series.y[peak]) for series in self.trends):
            self.metric_type.setCurrentIndex(self._metric_index(FRAME_TIME))
        self._pick_chart_frame(capture, peak)
        coordinates = self._coordinates(profile)
        surrounding = max(4, (last - first + 1) // 6)
        edges = self.stutter_edges[index]
        left = min(edges[0], coordinates[max(0, first - surrounding)])
        right = max(edges[1], coordinates[min(len(coordinates) - 1, last + surrounding)])
        self.view.enableAutoRange(axis=pg.ViewBox.YAxis)
        self.view.setXRange(float(left), float(right), padding=0.05)

    def _readout_text(self, text: str, tooltip: str = "") -> None:
        self.readout.setText(text)
        self.readout.setToolTip(tooltip or text)

    def _readout_default(self, text: str, tooltip: str = "") -> None:
        self._default_readout = (text, tooltip)
        self._readout_text(text, tooltip)

    def _set_chart_expanded(self, checked: bool) -> None:
        expanded = checked and self.chart == "linked" and self.anchor_preview is None
        self.details.setVisible(not expanded)
        self.expand_chart.setText(tr("显示明细") if checked else tr("收起明细"))

    def _show_linked_layout(self, linked: bool) -> None:
        changed = self.plot_pages.currentIndex() != int(linked)
        if changed:
            if linked:
                self.linked_stack_layout.insertWidget(0, self.plot, 1)
            else:
                self.single_layout.addWidget(self.plot)
            self.plot_pages.setCurrentIndex(int(linked))
            self.plot.show()
        self._set_chart_expanded(self.expand_chart.isChecked())
        if changed and linked:
            self.chart_splitter.setSizes([500, 170])

    def _refresh(self) -> None:
        self._refresh_plot()
        self._refresh_stats()

    def _refresh_plot(self) -> None:
        previous_chart = getattr(self, "_displayed_chart", None)
        self._displayed_chart = self.chart
        self.plot.clear()
        self.plot.setTitle(None)
        self.plot.getAxis("bottom").setTicks(None)
        self.plot.getAxis("left").setTicks(None)
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.trends = []
        self.distributions = []
        self.extent = self.region = self.hover_line = self.lock_line = self.hovered = None
        self.stutter_marks = self.stutter_region = None
        trend_chart = self.timeline
        previewing = self.anchor_preview is not None
        linked = self.chart == "linked" and not previewing
        self.linked_bar.setVisible(linked)
        active_panes = [pane for pane, key in zip(self.linked_plots, self.linked_fields) if linked and key is not None]
        for pane in self.linked_plots:
            pane.plot.clear()
            pane.trends = []
            pane.hover = pane.lock = pane.region = None
            pane.plot.setVisible(pane in active_panes)
        self._show_linked_layout(linked)
        key = FRAME_TIME if previewing else self.metric
        if key == CORE_TRENDS and self.chart != "trend":
            index = self._metric_index(FRAME_TIME)
            if index < 0:
                index = 0
            with QSignalBlocker(self.metric_type):
                self.metric_type.setCurrentIndex(index)
            chosen = self.metric_type.currentData()
            self._committed_metric = tuple(chosen) if chosen is not None and tuple(chosen) != CORE_TRENDS else FRAME_TIME
            key = self.metric
        self.core_controls.setVisible(trend_chart and key == CORE_TRENDS)
        visible = self._visible()
        can_scope = any(capture.profile in self.anchors for capture in visible) if self.axis == "event" else bool(visible)
        range_enabled = trend_chart and not previewing and can_scope
        self.range_toggle.setEnabled(range_enabled)
        if not range_enabled:
            self.range_toggle.setChecked(False)
            self._set_drag_mode(False)
        self._refresh_anchor_controls()
        self._update_scope_label()
        self.report_button.setEnabled(bool(visible) and not previewing)
        self.only_button.setEnabled(self.active is not None)
        self.remove_button.setEnabled(self.files.currentItem() is not None)
        self.show_all.setEnabled(bool(self.hidden))
        if trend_chart:
            self._draw_trend(key)
        else:
            self._draw_distribution(key)
        self.plot.showAxis("bottom", not active_panes)
        for pane in active_panes:
            pane.plot.showAxis("bottom", pane is active_panes[-1])
            pane.plot.setMinimumHeight(106 if pane is active_panes[-1] else 78)
        self._refresh_stutters()
        if previous_chart != self.chart or self.interval is None or not trend_chart:
            self._fit()
        if not linked:
            for pane in self.linked_plots:
                pane.view.setMouseEnabled(x=False)
        else:
            for pane in active_panes:
                pane.view.setMouseEnabled(x=True)
        self._update_marker()

    def _trend_group(self, plot: pg.PlotWidget, key: FieldKey, captures: list[Capture],
                     axis: str, preview: Capture | None = None) -> tuple[list[Trend], list[str]]:
        trend_axis(plot, axis, key)
        if self.chart == "linked" and preview is None:
            plot.setTitle(escape(field_label(key)), color="#334155", size="9pt")
            plot.setLabel("left", field_unit(key))
        else:
            plot.setTitle(None)
        core = key == CORE_TRENDS
        fields = [(name, 1) for name in KEY_METRICS if self.core_checks[name].isChecked()] if core else [key]
        trends = []
        unavailable = []
        for capture in captures:
            profile = capture.profile
            x = profile.elapsed if preview is not None else self._coordinates(profile)
            before = len(trends)
            if x is not None and len(x):
                for field in fields:
                    if field not in profile.positions and field != FPS_FIELD:
                        continue
                    y = profile.metric(field)
                    if not np.isfinite(y).any():
                        continue
                    trend = Trend(capture, field, x, y)
                    trends.append(trend)
                    plot_series(plot, trend, core=core)
            if len(trends) == before:
                unavailable.append(self.names[capture.identifier])
        return trends, unavailable

    @staticmethod
    def _trend_markers(plot: pg.PlotWidget, axis: str) -> tuple[pg.InfiniteLine, pg.InfiniteLine]:
        if axis == "event":
            zero = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#137c69", width=1, style=Qt.PenStyle.DashLine))
            zero.setZValue(-1)
            plot.addItem(zero, ignoreBounds=True)
        hover = pg.InfiniteLine(angle=90, pen=pg.mkPen("#94a3b8", width=1, style=Qt.PenStyle.DotLine))
        lock = pg.InfiniteLine(angle=90, pen=pg.mkPen("#a65f00", width=2))
        for line in (hover, lock):
            line.hide()
            plot.addItem(line, ignoreBounds=True)
        return hover, lock

    def _draw_trend(self, key: FieldKey) -> None:
        core = key == CORE_TRENDS
        preview = self.captures.get(self.anchor_preview)
        axis = "time" if preview is not None else self.axis
        captures = [preview] if preview is not None else [
            capture for capture in self._visible() if not core or capture.identifier == self.active
        ]
        self.trends, unavailable = self._trend_group(self.plot, key, captures, axis, preview)
        if self.chart == "linked" and preview is None:
            for pane, field in zip(self.linked_plots, self.linked_fields):
                if field is not None:
                    pane.trends, _ = self._trend_group(pane.plot, field, captures, axis)
                    pane.hover, pane.lock = self._trend_markers(pane.plot, axis)
        all_trends = [series for _, group in self.timeline_groups() for series in group]
        if all_trends:
            self.extent = (min(float(series.x[0]) for series in all_trends), max(float(series.x[-1]) for series in all_trends))
            if key in (FRAME_TIME, FPS_FIELD, CORE_TRENDS):
                fps_references = dict.fromkeys((30.0, 60.0, self.target_fps))
                for fps in fps_references:
                    value = fps if key == FPS_FIELD else 1000.0 / fps
                    color = "#924b08" if fps == self.target_fps else "#9eacbe"
                    reference = pg.InfiniteLine(pos=value, angle=0, pen=pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine))
                    reference.setZValue(-1)
                    self.plot.addItem(reference, ignoreBounds=True)
            self.hover_line, self.lock_line = self._trend_markers(self.plot, axis)
            self._display_scope()
            text = tr("悬停查看原值 · 点击锁定帧 · 滚轮缩放 · 拖动平移")
        elif not self.captures:
            text = tr("拖入 CSV，或从历史文件加入对比。")
        elif not captures:
            text = tr("请在对比文件中勾选要显示的文件。")
        else:
            text = tr("当前指标或对齐方式没有可绘制的采样。")
        if preview is not None:
            self._readout_default(tr("选帧预览 · {0} · FrameTime · 滚轮放大后按横轴选帧", self.names[preview.identifier]))
        elif self.axis == "event" and unavailable:
            qualifier = tr("有文件缺少锚点或当前指标的有效数值。") if all_trends else tr("选中文件并设置锚点后，即可按事件对齐。")
            self._readout_default(qualifier, tr("当前图表未绘制 {0}", '、'.join(unavailable)))
        elif unavailable:
            missing = "、".join(unavailable)
            qualifier = tr("部分文件缺少有效采样或录制时间。") if all_trends else text
            self._readout_default(qualifier, tr("当前图表未绘制 {0}", missing))
        else:
            self._readout_default(text)

    def _draw_distribution(self, key: FieldKey) -> None:
        self.distributions, text, tooltip = self.plot_distribution(self.plot, key)
        self._readout_default(text, tooltip)

    def plot_distribution(self, plot: pg.PlotWidget, key: FieldKey) -> tuple[list, str, str]:
        scope = [(capture, finite_values(capture.profile.metric(key)[self.scope_for(capture.profile)]))
                 for capture in self._visible() if self.axis != "event" or capture.profile in self.anchors]
        samples = [(capture, values) for capture, values in scope if values.size]
        distributions = []
        field = escape(field_label(key))
        unit = field_unit(key)
        if self.chart == "percentiles":
            plot.setLabel("bottom", tr("分位数"))
            plot.getAxis("bottom").setTicks([[(0, "P50"), (1, "P95"), (2, "P99")]])
            plot.setLabel("left", field, units=unit)
            width = 0.80 / max(1, len(samples))
            for index, (capture, values) in enumerate(samples):
                positions = np.arange(3) + (index - (len(samples) - 1) / 2) * width
                quantiles = np.percentile(values, [50, 95, 99])
                distributions.append((capture, positions, quantiles))
                bars = pg.BarGraphItem(x=positions, height=quantiles, width=width * 0.92,
                                       brush=pg.mkBrush(capture.color), pen=pg.mkPen(capture.color))
                plot.addItem(bars)
            text = tr("P50 为中位数。P95、P99 用于观察高耗时尾部。")
        elif self.chart == "histogram":
            plot.setLabel("bottom", field, units=unit)
            plot.setLabel("left", tr("每档占有效采样"), units="%")
            if samples:
                low = min(float(values.min()) for _, values in samples)
                high = max(float(values.max()) for _, values in samples)
                if low == high:
                    margin = max(0.001, abs(low) * 0.01)
                    low, high = low - margin, high + margin
                bins = min(40, max(6, int(math.sqrt(max(len(values) for _, values in samples)))))
                edges = np.linspace(low, high, num=bins + 1)
                for capture, values in samples:
                    counts, _ = np.histogram(values, bins=edges)
                    percentages = counts * 100.0 / len(values)
                    distributions.append((capture, edges, percentages))
                    plot.plot(np.repeat(edges, 2)[1:-1], np.repeat(percentages, 2),
                              pen=pg.mkPen(capture.color, width=2, style=capture.style))
            text = tr("各文件使用相同的分档宽度。纵轴按各自有效采样数归一化。")
        else:
            plot.setLabel("bottom", field, units=unit)
            plot.setLabel("left", tr("小于或等于该值的采样"), units="%")
            if samples:
                low = min(float(values.min()) for _, values in samples)
                high = max(float(values.max()) for _, values in samples)
                if low == high:
                    margin = max(abs(low) * 0.01, 0.001)
                    low, high = low - margin, high + margin
            for capture, values in samples:
                x, counts = np.unique(values, return_counts=True)
                cumulative = np.cumsum(counts) * 100.0 / len(values)
                distributions.append((capture, x, cumulative))
                y = np.empty(2 * len(x))
                y[::2] = np.r_[0.0, cumulative[:-1]]
                y[1::2] = cumulative
                plot.plot(np.r_[low, np.repeat(x, 2), high], np.r_[0.0, y, 100.0],
                          pen=pg.mkPen(capture.color, width=2, style=capture.style))
            text = tr("纵轴为低于或等于横轴数值的有效采样比例。")
        if not samples:
            text = (tr("为对比文件设置锚点后，可查看相对时间范围内的分布。")
                    if self.axis == "event" and not scope else tr("当前指标和统计范围没有有效数值。"))
        omitted = [self.names[capture.identifier] for capture, values in scope if not values.size]
        return distributions, text, tr("没有有效数值 {0}", '、'.join(omitted)) if omitted else ""

    @staticmethod
    def _nearest_row(x: np.ndarray, position: float) -> int:
        right = min(int(x.searchsorted(position)), len(x) - 1)
        left = max(0, right - 1)
        return left if position - x[left] <= x[right] - position else right

    def _locate(self, scene_position, pane: LinkedPlot | None = None) -> tuple[Trend, int] | None:
        view, trends = (self.view, self.trends) if pane is None else (pane.view, pane.trends)
        if not view.sceneBoundingRect().contains(scene_position):
            return None
        pos = view.mapSceneToView(scene_position)
        if self.anchor_preview is not None and trends:
            series = trends[0]
            position = pos.x()
            margin = 3 * abs(view.viewPixelSize()[0])
            if not series.x[0] - margin <= position <= series.x[-1] + margin:
                return None
            return series, self._nearest_row(series.x, position)
        candidates = []
        pixel_width, pixel_height = (abs(value) for value in view.viewPixelSize())
        if not (math.isfinite(pixel_width) and math.isfinite(pixel_height)) or not pixel_width or not pixel_height:
            return None
        hit_radius = 12.0
        for series in trends:
            x = series.x
            margin = pixel_width * hit_radius
            start = max(0, int(x.searchsorted(pos.x() - margin)) - 1)
            stop = min(len(x), int(x.searchsorted(pos.x() + margin, side="right")) + 1)
            if stop <= start:
                continue
            px = (x[start:stop] - pos.x()) / pixel_width
            py = (series.y[start:stop] - pos.y()) / pixel_height
            good = np.isfinite(py)
            point_distance = np.where(good, np.hypot(px, py), np.inf)
            best = int(np.argmin(point_distance))
            distance = point_distance[best]
            seq = series.capture.profile.sequences[start:stop]
            joined = np.flatnonzero(good[:-1] & good[1:] & (np.diff(seq) == 1))
            if joined.size:
                dx, dy = px[joined + 1] - px[joined], py[joined + 1] - py[joined]
                length_squared = dx * dx + dy * dy
                projection = np.divide(-(px[joined] * dx + py[joined] * dy), length_squared,
                                       out=np.zeros_like(dx), where=length_squared > 0).clip(0, 1)
                segment_distance = np.hypot(px[joined] + projection * dx, py[joined] + projection * dy)
                closest = int(np.argmin(segment_distance))
                if segment_distance[closest] < distance:
                    distance = segment_distance[closest]
                    best = int(joined[closest]) + int(projection[closest] >= 0.5)
            if distance <= hit_radius:
                candidates.append((distance, series.capture.identifier != self.active, series, start + best))
        if not candidates:
            if self.chart == "linked":
                position = pos.x()
                sources = [series for _, displayed in self.timeline_groups() for series in displayed
                           if series.x[0] - pixel_width <= position <= series.x[-1] + pixel_width]
                if sources:
                    series = next((item for item in sources if item.capture.identifier == self.active), sources[0])
                    return series, self._nearest_row(series.x, position)
            return None
        _, _, series, row = min(candidates, key=lambda result: result[:2])
        return series, row

    def _chart_hovered(self, args, pane: LinkedPlot | None = None) -> None:
        if pane is not None and (self.chart != "linked" or pane.plot.isHidden()):
            return
        if not self.timeline:
            self._distribution_hovered(args[0])
            return
        result = self._locate(args[0], pane)
        if result is None:
            self._clear_hover()
            return
        series, row = result
        profile = series.capture.profile
        sequence = int(profile.sequences[row])
        hover = (series.capture.identifier, sequence, series.field)
        if hover == self.hovered:
            return
        self.hovered = hover
        for line in (self.hover_line, *(pane.hover for pane in self.linked_plots)):
            if line is not None:
                line.setValue(series.x[row])
                line.show()
        time = ""
        if self.axis == "event":
            seconds = series.x[row]
            time = f"  ·  {seconds:.3f} s" if self.anchor_preview is not None or seconds == 0 else f"  ·  {seconds:+.3f} s"
        if self.chart == "linked" and self.anchor_preview is None:
            self._set_linked_values(series.capture, row)
            key = self.metric
            primary = next((item for item in self.trends if item.capture is series.capture), None)
            value = self._series_value(primary, row)
        else:
            key = series.field
            value = self._series_value(series, row)
        text = tr("{0}  ·  第 {1} 帧{2}  ·  {3} = {4}", self.names[series.capture.identifier], sequence, time, field_label(key), value)
        self._readout_text(text, f"{profile.path}\n{text}")

    @staticmethod
    def _series_value(series: Trend | None, row: int | None) -> str:
        if series is None or row is None or not np.isfinite(series.y[row]):
            return "—"
        raw = f"{series.y[row]:.2f}" if series.field == FPS_FIELD else series.capture.profile.raw(series.field, row)
        return f"{raw} {field_unit(series.field)}".rstrip()

    def _set_linked_values(self, capture: Capture | None, row: int | None) -> None:
        for label, pane, key in zip(self.linked_values, self.linked_plots, self.linked_fields):
            series = next((item for item in pane.trends if item.capture is capture), None)
            value = self._series_value(series, row)
            label.setText(value)
            name = self.names[capture.identifier] if capture is not None else ""
            label.setToolTip(f"{name}\n{field_label(key)} = {value}" if key is not None else "")

    def _distribution_hovered(self, scene_position) -> None:
        if not self.distributions or not self.view.sceneBoundingRect().contains(scene_position):
            self._clear_hover()
            return
        position = self.view.mapSceneToView(scene_position)
        metric = self.metric
        unit = field_unit(metric)
        candidates = []
        for capture, x, y in self.distributions:
            name = self.names[capture.identifier]
            if self.chart == "percentiles":
                index = int(np.argmin(abs(x - position.x())))
                if abs(x[index] - position.x()) > 0.45 / len(self.distributions):
                    continue
                description = f"{('P50', 'P95', 'P99')[index]} {field_label(metric)} = {y[index]:.4g} {unit}"
                distance = abs(x[index] - position.x())
            elif self.chart == "histogram":
                if not x[0] <= position.x() <= x[-1]:
                    continue
                index = min(len(y) - 1, int(x.searchsorted(position.x(), side="right")) - 1)
                description = tr("{0:.4g}–{1:.4g} {2} · 占比 {3:.2f}%", x[index], x[index + 1], unit, y[index])
                distance = abs(y[index] - position.y())
            else:
                index = int(x.searchsorted(position.x(), side="right")) - 1
                percent = y[index] if index >= 0 else 0.0
                description = f"≤ {position.x():.4g} {unit} · {percent:.2f}%"
                distance = abs(percent - position.y())
            candidates.append((distance, capture.identifier, index, f"{name}  ·  {description}"))
        if not candidates:
            self._clear_hover()
            return
        _, identifier, index, best = min(candidates, key=lambda result: result[0])
        hover = (self.chart, identifier, index, best)
        if hover != self.hovered:
            self.hovered = hover
            self._readout_text(best, "\n".join(candidate[-1] for candidate in candidates))

    def _clear_hover(self) -> None:
        if self.hovered is not None:
            self.hovered = None
            for line in (self.hover_line, *(pane.hover for pane in self.linked_plots)):
                if line is not None:
                    line.hide()
            if self.chart == "linked":
                self._update_marker()
            self._readout_text(*self._default_readout)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Leave and (
            watched is self.plot.viewport() or any(watched is pane.plot.viewport() for pane in self.linked_plots)
        ):
            self._clear_hover()
        return super().eventFilter(watched, event)

    def _chart_clicked(self, event, pane: LinkedPlot | None = None) -> None:
        if self.view.selecting or event.button() != Qt.MouseButton.LeftButton:
            return
        result = self._locate(event.scenePos(), pane)
        if result is not None:
            event.accept()
            series, row = result
            if self.anchor_preview is not None:
                self._set_anchor(series.capture, EventAnchor(int(series.capture.profile.sequences[row])))
            else:
                self._pick_chart_frame(series.capture, row)

    def _pick_chart_frame(self, capture: Capture, row: int) -> None:
        self.framePicked.emit(capture.identifier, int(capture.profile.sequences[row]))
        if self.stutter_context is not None and self.stutter_context[0] is capture.profile:
            self.stutter_anchor = row
            self._refresh_stutter_readout()
        self.details.setCurrentIndex(1)

    def set_selected_frame(self, identifier: str | None, sequence: int | None) -> None:
        selected = (identifier, sequence) if identifier is not None and sequence is not None else None
        if selected != self.selected:
            self.selected = selected
            self._refresh_frame()
        self._update_marker()

    def _update_marker(self) -> None:
        if self.lock_line is None:
            return
        position = None
        capture = None
        row = None
        if self.selected is not None:
            identifier, sequence = self.selected
            series = next((item for _, group in self.timeline_groups() for item in group
                           if item.capture.identifier == identifier), None)
            if series is not None:
                capture = series.capture
                row = capture.profile.row_for(sequence)
                if row is not None:
                    position = series.x[row]
        for line in (self.lock_line, *(pane.lock for pane in self.linked_plots)):
            if line is not None:
                line.setVisible(position is not None)
                if position is not None:
                    line.setValue(position)
        if self.chart == "linked" and self.hovered is None:
            self._set_linked_values(capture, row)

    def reveal_selected_frame(self) -> None:
        if self.selected is None:
            return
        if self.anchor_preview is not None:
            self._toggle_anchor_preview(False)
        identifier, sequence = self.selected
        profile = self.captures[identifier].profile
        if not self.timeline:
            self.chart_type.setCurrentIndex(self.chart_type.findData("trend"))
        if self.axis != "frame" and self._coordinates(profile) is None:
            fallback = "time" if profile.elapsed is not None else "frame"
            self.axis_type.setCurrentIndex(self.axis_type.findData(fallback))
        if identifier in self.hidden:
            self._set_visibility(self.hidden - {identifier})
        if not any(series.capture.identifier == identifier for series in self.trends):
            index = self._metric_index(FRAME_TIME)
            if index >= 0:
                self.metric_type.setCurrentIndex(index)
        row = profile.row_for(sequence)
        coordinates = self._coordinates(profile)
        if row is not None and coordinates is not None and self.lock_line is not None:
            position = coordinates[row]
            low, high = self.view.viewRange()[0]
            if position < low or position > high:
                radius = max((high - low) / 2, 0.5)
                self.view.setXRange(position - radius, position + radius, padding=0)
            self._update_marker()
        self.details.setCurrentIndex(1)

    def _refresh_frame(self) -> None:
        capture = self.captures.get(self.selected[0]) if self.selected is not None else None
        row = capture.profile.row_for(self.selected[1]) if capture is not None else None
        self.frame_table_button.setEnabled(row is not None)
        if capture is None or row is None:
            self.frame_title.setText(tr("尚未选择帧"))
            self.frame_text.setText(tr("点击趋势曲线或数据表中的帧。"))
            self.frame_model.set_rows(())
            return
        data = capture.profile
        self.frame_title.setText(tr("第 {0} 帧  ·  {1}", self.selected[1], self.names[capture.identifier]))
        self.frame_title.setToolTip(str(data.path))
        verdict, details = describe_frame(data, row, self.target_fps)
        lines = [verdict, ""]
        ft = data.numbers(FRAME_TIME)[row]
        if ft > 0:
            lines.append(tr("即时 FPS    {0:.2f}", 1000.0 / ft))
        for name in CORE_FIELDS:
            key = name, 1
            raw = data.raw(key, row)
            if raw:
                lines.append(f"{field_label(key)}    {raw} {field_unit(key)}".rstrip())
        self.frame_text.setText("\n".join(lines))
        self.frame_model.set_rows(details)

    def _coverage(self, data: ProfileData, rows: slice, bounds: tuple[float, float] | None) -> tuple[str, bool]:
        coordinates = self._coordinates(data)
        if coordinates is None:
            if self.axis == "event":
                return (tr("缺少录制时间") if data.elapsed is None else tr("待设锚点")), False
            return tr("时间不可用"), True
        if rows.start == rows.stop:
            return tr("范围内无样本"), True
        start, end = float(coordinates[rows.start]), float(coordinates[rows.stop - 1])
        partial = False
        if bounds is not None:
            tolerance = data.time_tolerance(*bounds) if self.axis != "frame" else 0
            partial = float(coordinates[0]) > bounds[0] + tolerance or float(coordinates[-1]) < bounds[1] - tolerance
        unit = tr("帧") if self.axis == "frame" else "s"
        first, last = (_axis_value(value, self.axis, compact=True) for value in (start, end))
        return f"{tr("部分 · ") if partial else ''}{first}–{last} {unit}", partial

    @staticmethod
    def _metric_summary(profile: ProfileData, key: FieldKey, scope: slice) -> tuple[int, float | None, float | None]:
        values = finite_values(profile.metric(key)[scope])
        if not len(values):
            return 0, None, None
        return len(values), float(values.mean()), float(np.percentile(values, 95))

    def _refresh_stats(self) -> None:
        active = self._visible()
        extents = {capture.identifier: self._extent(capture.profile) for capture in active}
        awaiting = {identifier for identifier, extent in extents.items() if extent is None} if self.axis == "event" else set()
        scopes = {capture.identifier: self.scope_for(capture.profile) for capture in active}
        stats = {
            capture.identifier: (FrameStats(0, 0) if capture.identifier in awaiting
                                 else summarize(capture.profile, scopes[capture.identifier], self.target_fps))
            for capture in active
        }
        self.delta_mode.setEnabled(len(self.captures) > 1)
        self.base_file.setEnabled(len(self.captures) > 1)
        self._stats_keys = list(stats)
        budget = 1000.0 / self.target_fps
        self.budget_label.setText(tr("帧预算 {0:.4f} ms · 平均 FPS = 1000 ÷ 平均帧耗时", budget))
        tip = tr("超预算比例以有效 FrameTime 为分母。内存均值和峰值取有效 PhysicalUsedMB。\n耗时趋势中的棕色虚线为目标帧预算，灰色虚线为 30 和 60 FPS 参考。")
        if len(active) > 1:
            origin = tr("各文件以事件锚点为 0 秒。") if self.axis == "event" else tr("各文件从录制起点对齐。")
            tip += tr("\n{0}选择相同设备、场景和画质的记录有助于评估变更。", origin)
        self.budget_label.setToolTip(tip)
        key = self.metric
        show_metric = key not in (FRAME_TIME, CORE_TRENDS)
        metrics = {
            capture.identifier: ((0, None, None) if capture.identifier in awaiting
                                 else self._metric_summary(capture.profile, key, scopes[capture.identifier]))
            for capture in active
        } if show_metric else {}
        source_counts = {capture.identifier: sum(name == key[0] for name, _ in capture.profile.fields) for capture in active}
        bounds = self._effective_bounds()
        coverage = {capture.identifier: self._coverage(capture.profile, scopes[capture.identifier], bounds) for capture in active}
        notices = []
        rows = []
        base = stats.get(self.baseline)
        want_difference = self.delta_mode.isChecked()
        difference = want_difference and base is not None and base.records > 0 and len(active) - len(awaiting) > 1
        if want_difference and self.baseline in self.hidden:
            notices.append(tr("基准已隐藏，显示该文件后恢复差值"))
        elif want_difference and self.baseline in awaiting:
            notices.append(tr("基准需要设置有效事件锚点"))
        elif want_difference and base is not None and base.records == 0:
            notices.append(tr("基准在当前范围没有样本"))
        if awaiting:
            notices.append(tr("{0} 个文件待对齐", len(awaiting)))
        if any(partial for _, partial in coverage.values()):
            notices.append(tr("部分文件的采样范围不足"))
        elif len({extent for identifier, extent in extents.items() if identifier not in awaiting}) > 1 and bounds is None:
            notices.append(tr("录制覆盖不同，可勾选共同覆盖"))
        if show_metric and len({count for identifier, count in source_counts.items() if identifier not in awaiting} - {0}) > 1:
            notices.append(tr("同名字段的重复列数不同，指标差值需核对源列"))
        if len(active) > 1 and any(0 < sample.valid < 100 for sample in stats.values()):
            notices.append(tr("部分文件的有效 FrameTime 少于 100 帧"))
        self.stats_notice.setText(" · ".join(notices))
        self.stats_notice.setToolTip("\n".join(notices))
        self.stats_notice.setVisible(bool(notices))
        prefix_headings = (tr("文件"), tr("帧耗时有效 / 记录"), tr("采样覆盖"))
        if difference:
            headings = (*prefix_headings, "Δ FPS", tr("Δ 平均 (ms)"), "Δ P95 (ms)", "Δ P99 (ms)",
                        tr("Δ 超预算 (百分点)"), tr("Δ 内存均值 (MB)"), tr("Δ 内存峰值 (MB)"))
        else:
            headings = (*prefix_headings, tr("平均 FPS"), tr("平均 (ms)"), "P50 (ms)", "P90 (ms)", "P95 (ms)",
                        "P99 (ms)", tr("最大 (ms)"), tr("超预算"), tr("内存均值 (MB)"), tr("内存峰值 (MB)"))
        if show_metric:
            unit = f" ({field_unit(key)})" if field_unit(key) else ""
            label = field_label(key)
            formatted = "Δ " if difference else ""
            headings = (*headings[:3], tr("{0} 有效 / 记录", label), tr("{0}{1} 均值{2}", formatted, label, unit),
                        f"{formatted}{label} P95{unit}", *headings[3:])
        for capture in active:
            identifier = capture.identifier
            sample = stats[identifier]
            name = self.names[identifier]
            if difference and identifier == self.baseline:
                name = tr("{0}（基准）", name)
            prefix = (name, f"{sample.valid:,} / {sample.records:,}", coverage[identifier][0])
            if show_metric:
                count, mean, p95 = metrics[identifier]
                if difference:
                    _, base_mean, base_p95 = metrics[self.baseline]
                    if source_counts[identifier] != source_counts[self.baseline]:
                        base_mean = base_p95 = None
                    mean_text, p95_text = _difference(mean, base_mean, 4), _difference(p95, base_p95, 4)
                else:
                    mean_text, p95_text = _number(mean, 4), _number(p95, 4)
                prefix = (*prefix, f"{count:,} / {sample.records:,}", mean_text, p95_text)
            if difference:
                row = (*prefix, *self._stats_difference(sample, base))
            else:
                over = "—" if sample.over_percent is None else f"{sample.over_percent:.1f}% ({sample.over_budget:,})"
                row = (*prefix, _number(sample.fps), _number(sample.mean_ms, 3), _number(sample.p50, 3), _number(sample.p90, 3),
                       _number(sample.p95, 3), _number(sample.p99, 3), _number(sample.max_ms, 3), over,
                       _number(sample.memory_mean), _number(sample.memory_peak))
            rows.append(row)
        self.stats_model.set_rows(rows, headings)
        self.stats_grid.update_columns()

    @staticmethod
    def _stats_difference(value: FrameStats, base: FrameStats) -> tuple[str, ...]:
        return (_difference(value.fps, base.fps), _difference(value.mean_ms, base.mean_ms, 3),
                _difference(value.p95, base.p95, 3), _difference(value.p99, base.p99, 3),
                _difference(value.over_percent, base.over_percent), _difference(value.memory_mean, base.memory_mean),
                _difference(value.memory_peak, base.memory_peak))

    def _stats_clicked(self, index) -> None:
        if index.isValid():
            self.activeRequested.emit(self._stats_keys[index.row()])
