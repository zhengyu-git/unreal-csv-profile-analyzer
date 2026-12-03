from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QItemSelectionModel, QModelIndex, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPolygon
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QSizePolicy, QTableView, QToolButton, QVBoxLayout, QWidget,
)

from profile_data import FieldKey, ProfileData, field_description, field_is_numeric, field_label
from profile_i18n import tr


def plain_label(text: str = "", object_name: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(object_name)
    return label


def action_button(text: str, callback, checkable: bool = False) -> QToolButton:
    button = QToolButton()
    button.setText(text)
    button.setCheckable(checkable)
    button.clicked.connect(callback)
    return button


class TextModel(QAbstractTableModel):
    def __init__(self, headings: Iterable[str], parent=None):
        super().__init__(parent)
        self.headings = tuple(headings)
        self.rows: list[tuple[str, ...]] = []

    def set_rows(self, rows: Iterable[tuple[str, ...]], headings: Iterable[str] | None = None) -> None:
        self.beginResetModel()
        if headings is not None:
            self.headings = tuple(headings)
        self.rows = list(rows)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.headings)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self.rows[index.row()][index.column()]
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if 0 <= section < len(self.headings):
                return self.headings[section]
        return None


def text_table(model: TextModel) -> QTableView:
    table = QTableView()
    table.setModel(model)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(26)
    table.horizontalHeader().setDefaultSectionSize(115)
    return table


class FrozenTextTable(QWidget):
    def __init__(self, model: TextModel, first_column_width: int = 185):
        super().__init__()
        self.names = text_table(model)
        self.data = text_table(model)
        self.model = model
        self.first_column_width = first_column_width
        for view in (self.names, self.data):
            view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
            view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.names.setSelectionModel(self.data.selectionModel())
        self.names.setFixedWidth(first_column_width + 2)
        self.names.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.names.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.data.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.names.verticalScrollBar().valueChanged.connect(self.data.verticalScrollBar().setValue)
        self.data.verticalScrollBar().valueChanged.connect(self.names.verticalScrollBar().setValue)
        columns = QHBoxLayout(self)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(0)
        fixed = QVBoxLayout()
        fixed.setSpacing(0)
        fixed.addWidget(self.names, 1)
        spacer = QWidget()
        spacer.setFixedHeight(self.data.horizontalScrollBar().sizeHint().height())
        fixed.addWidget(spacer)
        columns.addLayout(fixed)
        columns.addWidget(self.data, 1)

    def update_columns(self) -> None:
        if not self.model.headings:
            return
        self.names.setColumnWidth(0, self.first_column_width)
        self.data.hideColumn(0)
        for index, heading in enumerate(self.model.headings[1:], 1):
            self.names.hideColumn(index)
            width = self.data.fontMetrics().horizontalAdvance(heading) + 20
            self.data.setColumnWidth(index, min(275, max(74, width)))


class FrameModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile: ProfileData | None = None
        self.fields: tuple[FieldKey, ...] = ()
        self.order = np.empty(0, dtype=np.int64)
        self.display_rows = np.empty(0, dtype=np.int64)
        self.sort_column = 0
        self.sort_order = Qt.SortOrder.AscendingOrder
        self.scope = slice(0, 0)
        self.scoped = False
        self.averages: dict[int, str] = {}

    def set_content(self, profile: ProfileData | None, fields: tuple[FieldKey, ...]) -> None:
        self.beginResetModel()
        self.profile = profile
        self.fields = fields
        self.order = np.arange(len(profile) if profile is not None else 0)
        self.display_rows = self.order.copy()
        self.sort_column = 0
        self.sort_order = Qt.SortOrder.AscendingOrder
        self.scope = slice(0, len(self.order))
        self.scoped = False
        self.averages.clear()
        self.endResetModel()

    def set_scope(self, scope: slice, scoped: bool) -> None:
        if self.scope == scope and self.scoped == scoped:
            return
        self.scope = scope
        self.scoped = scoped
        self.averages.clear()
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.fields))

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.fields) + 1

    def sequence(self, row: int) -> int:
        return int(self.profile.sequences[self.order[row]])

    def displayed_row(self, sequence: int) -> int | None:
        if self.profile is None:
            return None
        source_row = self.profile.row_for(sequence)
        return None if source_row is None else int(self.display_rows[source_row])

    def text_at(self, row: int, column: int) -> str:
        if not column:
            return str(self.sequence(row))
        return self.profile.raw(self.fields[column - 1], int(self.order[row]))

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or self.profile is None:
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self.text_at(index.row(), index.column())
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if index.column() == 0:
                return Qt.AlignmentFlag.AlignCenter
            if self.fields[index.column() - 1][0].casefold() != "events":
                return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        return None

    def labels(self, column: int) -> tuple[str, str]:
        if not column:
            return tr("序号"), tr("源文件帧序")
        key = self.fields[column - 1]
        return field_label(key), field_description(key[0])

    def average(self, column: int) -> str:
        if not column:
            return tr("选区均值") if self.scoped else tr("平均值")
        if self.profile is None:
            return "—"
        if column not in self.averages:
            self.averages[column] = self.profile.average(self.fields[column - 1], self.scope)
        return self.averages[column]

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and 0 <= section < self.columnCount():
            title, description = self.labels(section)
            if role == Qt.ItemDataRole.DisplayRole:
                return f"{title}\n{description}"
            if role == Qt.ItemDataRole.ToolTipRole:
                if not section:
                    return tr("点击按源文件帧序排序。均值取当前统计范围的有效数值。")
                return tr("{0}\n{1}\n均值 {2}", title, description, self.average(section))
        return None

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        if self.profile is None or not 0 <= column < self.columnCount():
            return
        ascending = order == Qt.SortOrder.AscendingOrder
        self.sort_column, self.sort_order = column, order
        if not column:
            new_order = np.arange(len(self.profile))
            if not ascending:
                new_order = new_order[::-1]
        else:
            key = self.fields[column - 1]
            raw = self.profile.values[:, self.profile.positions[key]]
            numeric = self.profile.numbers(key)
            valid = np.isfinite(numeric)
            count = int(np.count_nonzero(valid))
            empty = {"", "n/a", "na", "nan", "null", "none", "—", "-"}
            nonempty = sum(value.strip().casefold() not in empty for value in raw)
            as_number = key[0].casefold() != "events" and count > 0 and (field_is_numeric(key) or count >= nonempty * 0.75)
            if as_number and np.any(np.abs(numeric[valid]) >= 2 ** 53):
                ordered = sorted(np.flatnonzero(valid), key=lambda row: Decimal(raw[row].strip()), reverse=not ascending)
                new_order = np.r_[np.asarray(ordered, dtype=np.int64), np.flatnonzero(~valid)]
            else:
                values = numeric if as_number else [value.casefold() if value else None for value in raw]
                new_order = pd.Series(values).sort_values(ascending=ascending, kind="stable", na_position="last").index.to_numpy()
        self.layoutAboutToBeChanged.emit()
        old_indices = self.persistentIndexList()
        positions = [int(self.order[index.row()]) for index in old_indices]
        self.order = new_order
        self.display_rows = np.empty(len(new_order), dtype=np.int64)
        self.display_rows[new_order] = np.arange(len(new_order))
        self.changePersistentIndexList(old_indices, [self.index(int(self.display_rows[row]), index.column())
                                                    for row, index in zip(positions, old_indices)])
        self.layoutChanged.emit()


class AverageHeader(QHeaderView):
    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setSectionsClickable(True)
        self.setFixedHeight(73)

    def paintSection(self, painter, rect, logical_index) -> None:
        if not rect.isValid():
            return
        model: FrameModel = self.model()
        painter.save()
        painter.setClipRect(rect)
        title, description = model.labels(logical_index)
        top = QRect(rect.left(), rect.top(), rect.width(), rect.height() - 27)
        mean = QRect(rect.left(), top.bottom() + 1, rect.width(), 27)
        painter.fillRect(top, QColor("#f2f4f7"))
        painter.fillRect(mean, QColor("#edf5ff"))
        painter.setPen(QColor("#d9e1ea"))
        painter.drawLine(rect.topRight(), rect.bottomRight())
        painter.drawLine(top.bottomLeft(), top.bottomRight())
        painter.drawLine(mean.bottomLeft(), mean.bottomRight())
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        alignment = Qt.AlignmentFlag.AlignCenter if not logical_index else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        indicator = logical_index == model.sort_column
        heading_width = max(0, top.width() - (32 if indicator else 16))
        title_rect = QRect(top.left() + 8, top.top() + 3, heading_width, 20)
        painter.setPen(QColor("#1d2939"))
        painter.drawText(title_rect, alignment, painter.fontMetrics().elidedText(title, Qt.TextElideMode.ElideMiddle, heading_width))
        if indicator:
            x, y = top.right() - 13, top.top() + 13
            direction = -1 if model.sort_order == Qt.SortOrder.AscendingOrder else 1
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#175cd3"))
            painter.drawPolygon(QPolygon([QPoint(x - 4, y - direction * 2), QPoint(x + 4, y - direction * 2), QPoint(x, y + direction * 3)]))
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#526176"))
        description_rect = QRect(top.left() + 8, top.top() + 22, max(0, top.width() - 16), 21)
        painter.drawText(description_rect, alignment, painter.fontMetrics().elidedText(description, Qt.TextElideMode.ElideRight, description_rect.width()))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#175cd3"))
        average_alignment = Qt.AlignmentFlag.AlignCenter if not logical_index else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        painter.drawText(mean.adjusted(8, 0, -8, -1), average_alignment, model.average(logical_index))
        painter.restore()


class FrameGrid(QWidget):
    sequenceSelected = Signal(int)
    viewInChart = Signal()

    def __init__(self):
        super().__init__()
        self.model = FrameModel(self)
        self.sequence_view = self._make_view()
        self.data_view = self._make_view()
        self.sequence_view.setFixedWidth(101)
        self.sequence_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sequence_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.data_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.sequence_view.setSelectionModel(self.data_view.selectionModel())
        self.sequence_view.verticalScrollBar().valueChanged.connect(self.data_view.verticalScrollBar().setValue)
        self.data_view.verticalScrollBar().valueChanged.connect(self.sequence_view.verticalScrollBar().setValue)
        self.data_view.selectionModel().currentRowChanged.connect(self._selected)
        self.selection: int | None = None
        self._selecting = False
        self._find_cursor = -1
        self._field_cursor = -1
        self._find_state = None
        self._find_timer = QTimer(self)
        self._find_timer.timeout.connect(self._find_batch)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        tables = QHBoxLayout()
        tables.setSpacing(0)
        pinned = QVBoxLayout()
        pinned.setSpacing(0)
        pinned.addWidget(self.sequence_view, 1)
        bottom_spacer = QWidget()
        bottom_spacer.setFixedHeight(self.data_view.horizontalScrollBar().sizeHint().height())
        pinned.addWidget(bottom_spacer)
        tables.addLayout(pinned)
        tables.addWidget(self.data_view, 1)
        layout.addLayout(tables, 1)

        tools = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("输入字段或单元格内容"))
        self.search.setMinimumWidth(85)
        self.search.returnPressed.connect(self.find_next)
        self.search.textChanged.connect(self.reset_search)
        self.search_mode = QComboBox()
        self.search_mode.addItems((tr("单元格"), tr("字段")))
        self.search_mode.currentIndexChanged.connect(self.reset_search)
        tools.addWidget(self.search, 1)
        tools.addWidget(self.search_mode)
        tools.addWidget(action_button(tr("查找下一个"), self.find_next))
        tools.addSpacing(8)
        self.jump = QLineEdit()
        self.jump.setPlaceholderText(tr("帧序号"))
        self.jump.setFixedWidth(92)
        self.jump.returnPressed.connect(self.jump_to_sequence)
        tools.addWidget(self.jump)
        tools.addWidget(action_button(tr("跳转"), self.jump_to_sequence))
        self.chart_button = action_button(tr("定位曲线"), self.viewInChart.emit)
        self.chart_button.setEnabled(False)
        tools.addWidget(self.chart_button)
        layout.addLayout(tools)
        self.status = plain_label("", "subtleText")
        self.status.setFixedHeight(20)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.status)
        self._configure_columns()

    def _make_view(self) -> QTableView:
        table = QTableView()
        table.setObjectName("frameTable")
        table.setHorizontalHeader(AverageHeader(table))
        table.setModel(self.model)
        table.setAlternatingRowColors(True)
        table.setWordWrap(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(26)
        header = table.horizontalHeader()
        header.setDefaultSectionSize(205)
        header.setMinimumSectionSize(85)
        header.sectionClicked.connect(self._sort)
        return table

    def _configure_columns(self) -> None:
        self.data_view.hideColumn(0)
        self.sequence_view.setColumnWidth(0, 98)
        for column, key in enumerate(self.model.fields, 1):
            self.sequence_view.hideColumn(column)
            size = self.data_view.fontMetrics().horizontalAdvance(field_label(key)) + 34
            self.data_view.setColumnWidth(column, max(140, min(340, size)))
        self.sequence_view.horizontalHeader().viewport().update()
        self.data_view.horizontalHeader().viewport().update()

    def set_content(self, profile: ProfileData | None, fields: tuple[FieldKey, ...], sequence: int | None) -> None:
        if self.model.profile is not profile or self.model.fields != fields:
            self._selecting = True
            self.model.set_content(profile, fields)
            self._configure_columns()
            self._selecting = False
            self.reset_search()
        self.select_sequence(sequence)

    def set_scope(self, scope: slice, scoped: bool) -> None:
        self.model.set_scope(scope, scoped)
        self.sequence_view.horizontalHeader().viewport().update()
        self.data_view.horizontalHeader().viewport().update()

    def select_sequence(self, sequence: int | None, column: int | None = None, *, center: bool = True) -> bool:
        row = None if sequence is None else self.model.displayed_row(sequence)
        self.selection = sequence if row is not None else None
        self.chart_button.setEnabled(row is not None)
        self._selecting = True
        try:
            selection = self.data_view.selectionModel()
            if row is None:
                selection.clear()
                return False
            current = selection.currentIndex()
            if column is None:
                column = current.column() if current.isValid() else min(1, len(self.model.fields))
            column = min(column, len(self.model.fields))
            index = self.model.index(row, column)
            selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
            if center:
                if not column and self.model.fields:
                    horizontal = self.data_view.horizontalScrollBar()
                    offset = horizontal.value()
                    self.data_view.scrollTo(self.model.index(row, 1), QAbstractItemView.ScrollHint.PositionAtCenter)
                    horizontal.setValue(offset)
                else:
                    view = self.data_view if column else self.sequence_view
                    view.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
            return True
        finally:
            self._selecting = False

    def _selected(self, current, _previous) -> None:
        if current.isValid() and not self._selecting:
            self.selection = self.model.sequence(current.row())
            self.chart_button.setEnabled(True)
            self.sequenceSelected.emit(self.selection)

    def _sort(self, column: int) -> None:
        descending = column == self.model.sort_column and self.model.sort_order == Qt.SortOrder.AscendingOrder
        order = Qt.SortOrder.DescendingOrder if descending else Qt.SortOrder.AscendingOrder
        sequence = self.selection
        self._selecting = True
        self.model.sort(column, order)
        self._selecting = False
        self.reset_search()
        self.select_sequence(sequence)
        self.sequence_view.horizontalHeader().viewport().update()
        self.data_view.horizontalHeader().viewport().update()

    def jump_to_sequence(self) -> None:
        text = self.jump.text().strip()
        try:
            sequence = int(text)
        except ValueError:
            self.status.setText(tr("请输入有效的源文件帧序号。"))
            return
        if self.model.displayed_row(sequence) is None:
            self.status.setText(tr("当前文件没有序号 {0} 的帧记录。", sequence))
            return
        self.select_sequence(sequence, 0)
        self.sequenceSelected.emit(sequence)
        self.status.setText(tr("已定位第 {0} 帧", sequence))

    def reset_search(self) -> None:
        self._find_timer.stop()
        self._find_state = None
        self._find_cursor = self._field_cursor = -1
        self.status.clear()

    def find_next(self) -> None:
        query = self.search.text().strip().casefold()
        if not query:
            return
        if self.search_mode.currentIndex() == 1:
            matches = [column for column in range(self.model.columnCount())
                       if any(query in label.casefold() for label in self.model.labels(column))]
            if not matches:
                self.status.setText(tr("当前表格没有匹配字段。"))
                return
            self._field_cursor = (self._field_cursor + 1) % len(matches)
            column = matches[self._field_cursor]
            if self.selection is not None:
                self.select_sequence(self.selection, column)
            elif column:
                header = self.data_view.horizontalHeader()
                self.data_view.horizontalScrollBar().setValue(header.sectionPosition(column))
            self.status.setText(tr("匹配字段 {0}/{1} · {2}", self._field_cursor + 1, len(matches), self.model.labels(column)[0]))
            return
        total = self.model.rowCount() * self.model.columnCount()
        if not total:
            self.status.setText(tr("当前表格没有数据。"))
            return
        self._find_state = (query, (self._find_cursor + 1) % total, total, total)
        self.status.setText(tr("正在查找…"))
        self._find_timer.start(0)
        self._find_batch()

    def _find_batch(self) -> None:
        if self._find_state is None:
            self._find_timer.stop()
            return
        query, index, remaining, total = self._find_state
        columns = self.model.columnCount()
        for _ in range(min(4000, remaining)):
            row, column = divmod(index, columns)
            if query in self.model.text_at(row, column).casefold():
                self._find_timer.stop()
                self._find_state = None
                self._find_cursor = index
                sequence = self.model.sequence(row)
                self.select_sequence(sequence, column)
                self.sequenceSelected.emit(sequence)
                self.status.setText(tr("第 {0} 帧 · {1}", sequence, self.model.labels(column)[0]))
                return
            index = (index + 1) % total
            remaining -= 1
        self._find_state = (query, index, remaining, total) if remaining else None
        if not remaining:
            self._find_timer.stop()
            self.status.setText(tr("当前表格没有匹配内容。"))
