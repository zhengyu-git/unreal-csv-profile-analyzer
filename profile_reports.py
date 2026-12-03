from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGridLayout, QVBoxLayout, QWidget

from profile_charts import (
    AXIS_LABELS, CORE_COLORS, CORE_TRENDS, AnalysisPage, Capture, NativeUnitAxis,
    _difference, _number, pg, plot_series, trend_axis,
)
from profile_data import FPS_FIELD, FRAME_TIME, FieldKey, FrameStats, field_label, field_unit, summarize
from profile_i18n import tr
from profile_tables import plain_label


@dataclass(frozen=True)
class ReportRun:
    capture: Capture
    name: str
    scope: slice
    coverage: str
    stats: FrameStats
    metrics: dict[FieldKey, tuple[int, float | None, float | None]]
    anchor: tuple[int, str] | None


@dataclass(frozen=True)
class ComparisonReport:
    chart: str
    axis: str
    scope: str
    fps: float
    fields: tuple[FieldKey, ...]
    baseline: str
    reference: ReportRun | None
    runs: list[ReportRun]

    def summary(self) -> str:
        lines = [tr("性能对比 · {0}", self.chart),
                 tr("{0} · {1} · 目标 {2:g} FPS", self.axis, self.scope, self.fps),
                 tr("基准 {0}", self.baseline)]
        for run in self.runs:
            sample = run.stats
            text = (tr("{0}  |  {1}  |  有效帧 {2:,}/{3:,}  |  P95 {4} ms  |  超预算率 {5}%", run.name, run.coverage, sample.valid, sample.records, _number(sample.p95, 3), _number(sample.over_percent, 2)))
            if self.reference is not None:
                reference = self.reference.stats
                text += (tr("  |  ΔP95 {0} ms  |  Δ超预算率 {1} 个百分点", _difference(sample.p95, reference.p95, 3), _difference(sample.over_percent, reference.over_percent)))
            lines.append(text)
        return "\n".join(lines)


def comparison_report(analysis: AnalysisPage) -> ComparisonReport:
    fields = [key for key, _ in analysis.timeline_groups()] if analysis.timeline else [analysis.metric]
    if fields == [CORE_TRENDS]:
        fields = [(key, 1) for key, control in analysis.core_checks.items() if control.isChecked()]
    fields = tuple(dict.fromkeys(fields))
    bounds = analysis._effective_bounds()
    runs = []
    for capture in analysis._visible():
        profile = capture.profile
        scope = analysis.scope_for(profile)
        stats = summarize(profile, scope, analysis.target_fps) if scope.start != scope.stop else FrameStats(0, 0)
        coverage, _partial = analysis._coverage(profile, scope, bounds)
        anchor = analysis.anchors.get(profile)
        runs.append(ReportRun(
            capture, analysis.names[capture.identifier], scope, coverage, stats,
            {key: analysis._metric_summary(profile, key, scope) if scope.start != scope.stop else (0, None, None)
             for key in fields},
            (anchor.sequence, anchor.event) if anchor is not None else None,
        ))
    reference = next((run for run in runs if run.capture.identifier == analysis.baseline and run.stats.records), None)
    baseline = analysis.names.get(analysis.baseline, tr("未设置"))
    if analysis.baseline in analysis.hidden:
        baseline += tr("（已隐藏）")
    elif reference is None and analysis.baseline is not None:
        baseline += tr("（范围内无样本）")
    return ComparisonReport(analysis.chart_type.currentText(),
                            tr(AXIS_LABELS[analysis.axis]), analysis.scope_label.text().removeprefix(tr("统计范围  ")),
                            analysis.target_fps, fields, baseline, reference, runs)


def _write_excel(path: Path, report: ComparisonReport) -> None:
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    meta = book.active
    meta.title = tr("统计口径")
    stats = book.create_sheet(tr("对比统计"))
    deltas = book.create_sheet(tr("基准差值"))
    metrics = book.create_sheet(tr("指标统计"))

    def append(sheet, values) -> None:
        sheet.append(tuple(ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value for value in values))
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            elif isinstance(cell.value, float):
                cell.number_format = "0.0000"

    def delta(a: float | None, b: float | None) -> float | None:
        return a - b if a is not None and b is not None else None

    append(meta, (tr("项目"), tr("值")))
    for item in (
        (tr("图表"), report.chart), (tr("横轴"), report.axis), (tr("统计范围"), report.scope), (tr("目标 FPS"), report.fps),
        (tr("帧预算 (ms)"), 1000 / report.fps), (tr("基准"), report.baseline),
        (tr("指标"), "、".join(field_label(field) for field in report.fields)),
        (tr("超预算率"), tr("超过帧预算的有效 FrameTime 数 ÷ 有效 FrameTime 数 × 100")),
        (tr("平均 FPS"), tr("1000 ÷ 平均帧耗时")), (tr("基准差值"), tr("当前文件减基准，超预算率差值使用百分点")),
    ):
        append(meta, item)
    append(stats, (tr("文件"), tr("平台"), tr("构建版本"), tr("源文件路径"), tr("采样覆盖"), tr("有效帧"), tr("记录帧"), tr("平均 FPS"),
                   tr("平均 (ms)"), "P50 (ms)", "P95 (ms)", "P99 (ms)", tr("峰值 (ms)"), tr("超预算帧"), tr("超预算率 (%)"),
                   tr("平均内存 (MB)"), tr("峰值内存 (MB)"), tr("锚点源帧"), tr("锚点事件")))
    append(deltas, (tr("文件"), tr("基准"), "Δ FPS", tr("Δ 平均 (ms)"), "Δ P95 (ms)", "Δ P99 (ms)",
                    tr("Δ 超预算率 (百分点)"), tr("Δ 平均内存 (MB)"), tr("Δ 峰值内存 (MB)")))
    append(metrics, (tr("文件"), tr("指标"), tr("单位"), tr("有效样本"), tr("记录帧"), tr("均值"), "P95", tr("Δ 均值"), "Δ P95"))
    for run in report.runs:
        profile, sample = run.capture.profile, run.stats
        append(stats, (run.name, profile.platform, profile.metadata.get("buildversion"), str(profile.path),
                       run.coverage, sample.valid, sample.records, sample.fps, sample.mean_ms, sample.p50,
                       sample.p95, sample.p99, sample.max_ms, sample.over_budget, sample.over_percent,
                       sample.memory_mean, sample.memory_peak, *(run.anchor or (None, None))))
        reference = report.reference
        if reference is not None:
            names = ("fps", "mean_ms", "p95", "p99", "over_percent", "memory_mean", "memory_peak")
            append(deltas, (run.name, reference.name,
                            *(delta(getattr(sample, key), getattr(reference.stats, key)) for key in names)))
        else:
            append(deltas, (run.name, report.baseline))
        for key, (count, mean, p95) in run.metrics.items():
            _, ref_mean, ref_p95 = reference.metrics[key] if reference is not None else (0, None, None)
            if reference is not None:
                repeat = sum(name == key[0] for name, _ in profile.fields)
                ref_repeat = sum(name == key[0] for name, _ in reference.capture.profile.fields)
                if repeat != ref_repeat:
                    ref_mean = ref_p95 = None
            append(metrics, (run.name, field_label(key), field_unit(key), count, sample.records, mean, p95,
                             delta(mean, ref_mean), delta(p95, ref_p95)))
    for sheet in book:
        sheet.freeze_panes = "B2"
        if sheet is not meta:
            sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="203A61")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center")
        sheet.row_dimensions[1].height = 24
        for column in sheet.columns:
            width = max((len(str(cell.value or "")) for cell in column), default=12)
            sheet.column_dimensions[get_column_letter(column[0].column)].width = max(14, min(56, width + 7))
    book.save(path)
    book.close()


def _figure(analysis: AnalysisPage, report: ComparisonReport) -> QPixmap:
    canvas = QWidget()
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    canvas.setStyleSheet("QWidget { background: #ffffff; color: #1e293b; }")
    layout = QVBoxLayout(canvas)
    layout.setContentsMargins(18, 14, 18, 16)
    title = plain_label(tr("性能对比 · {0}", report.chart))
    title.setStyleSheet("font-size: 20px; font-weight: 600")
    layout.addWidget(title)
    layout.addWidget(plain_label(tr("{0} · {1} · 目标 {2:g} FPS · 基准 {3}", report.axis, report.scope, report.fps, report.baseline)))
    core = analysis.metric == CORE_TRENDS
    legend = QGridLayout()
    if core:
        current = analysis.names.get(analysis.active, "")
        legends = [(current, "#334155")]
        legends.extend((field_label(key), CORE_COLORS[key[0]]) for key in report.fields)
    else:
        legends = [(run.name, run.capture.color) for run in report.runs]
    for index, (text, color) in enumerate(legends):
        caption = plain_label(f"━  {text}")
        caption.setStyleSheet(f"color: {color}; font-weight: 600")
        legend.addWidget(caption, index // 3, index % 3)
    layout.addLayout(legend)

    groups = analysis.timeline_groups() if analysis.timeline else [(analysis.metric, [])]
    scopes = {run.capture.identifier: run.scope for run in report.runs}
    ranges = []
    plots = []
    for key, trends in groups:
        axes = {side: NativeUnitAxis(orientation=side) for side in ("left", "bottom")}
        plot = pg.PlotWidget(axisItems=axes, background="#ffffff")
        plot.getAxis("left").setWidth(85)
        plot.getAxis("bottom").setHeight(43)
        for axis in ("left", "bottom"):
            plot.getAxis(axis).setPen(pg.mkPen("#708198"))
            plot.getAxis(axis).setTextPen(pg.mkPen("#46556a"))
        plot.showGrid(x=True, y=True, alpha=0.16)
        plot.setMinimumHeight(200)
        plots.append(plot)
        layout.addWidget(plot, 1)
        if not analysis.timeline:
            analysis.plot_distribution(plot, key)
            continue
        trend_axis(plot, analysis.axis, key)
        for series in trends:
            rows = scopes[series.capture.identifier]
            x = series.x[rows]
            if len(x):
                plot_series(plot, series, core=core, rows=rows)
                ranges.append((float(x[0]), float(x[-1])))
        if analysis.axis == "event":
            plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#137c69", style=Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
        if key in (FRAME_TIME, CORE_TRENDS, FPS_FIELD):
            budget = report.fps if key == FPS_FIELD else 1000 / report.fps
            plot.addItem(pg.InfiniteLine(pos=budget, angle=0, pen=pg.mkPen("#924b08", style=Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
    if analysis.timeline and ranges:
        low = min(first for first, _ in ranges)
        high = max(last for _, last in ranges)
        if low == high:
            margin = 0.5 if analysis.axis == "frame" else 0.001
            low, high = low - margin, high + margin
        for plot in plots:
            plot.setXRange(low, high, padding=0.035)
    for plot in plots[:-1]:
        plot.showAxis("bottom", False)
    canvas.resize(1240, 98 + ((len(legends) + 2) // 3) * 24 + 245 * len(plots))
    canvas.show()
    layout.activate()
    result = canvas.grab()
    canvas.close()
    canvas.deleteLater()
    return result


def export_comparison(folder: Path, analysis: AnalysisPage, report: ComparisonReport) -> tuple[Path, Path]:
    if not report.runs:
        raise ValueError(tr("请勾选要导出的文件。"))
    name = tr("性能对比_{0:%Y%m%d_%H%M%S_%f}", datetime.now())
    png, xlsx = folder / f"{name}.png", folder / f"{name}.xlsx"
    written = []
    with TemporaryDirectory(prefix=".profile-report-", dir=folder) as staging:
        staged_png = Path(staging) / png.name
        staged_xlsx = Path(staging) / xlsx.name
        _write_excel(staged_xlsx, report)
        if not _figure(analysis, report).save(str(staged_png), "PNG"):
            raise OSError(tr("无法保存曲线图片。"))
        try:
            for staged, destination in ((staged_png, png), (staged_xlsx, xlsx)):
                if destination.exists():
                    raise FileExistsError(destination)
                staged.rename(destination)
                written.append(destination)
        except OSError:
            for destination in written:
                destination.unlink(missing_ok=True)
            raise
    return png, xlsx
