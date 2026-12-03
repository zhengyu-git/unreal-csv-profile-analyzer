from __future__ import annotations

import csv
import gzip
import math
import re
from array import array
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path

import numpy as np
import pandas as pd

from profile_i18n import LocalizedText, tr


FieldKey = tuple[str, int]
KEY_METRICS = ("FrameTime", "GameThreadTime", "RenderThreadTime", "RHIThreadTime", "GPUTime")
FRAME_TIME = ("FrameTime", 1)
GPU_TIME = ("GPUTime", 1)
FPS_FIELD = ("即时 FPS", 0)
CORE_FIELDS = (*KEY_METRICS, "RenderThreadTime_CriticalPath", "MaxFrameTime",
               "MemoryFreeMB", "PhysicalUsedMB", "VirtualUsedMB", "ExtendedUsedMB", "SystemMaxMB", "EVENTS")
MEMORY_FIELDS = frozenset(("MemoryFreeMB", "PhysicalUsedMB", "VirtualUsedMB", "ExtendedUsedMB", "SystemMaxMB"))


class LoadCancelled(Exception):
    pass


def is_capture_file(path: Path) -> bool:
    return path.name.casefold().endswith((".csv", ".csv.gz"))


class RawCells:
    """Store UTF-8 cells and offsets. Decode only the visible cells or an accessed column."""

    def __init__(self, width: int):
        self.width = width
        self._text = bytearray()
        self._ends = array("I", [0])

    def append(self, values: list[str]) -> None:
        encoded = [value.encode("utf-8") for value in values]
        packed = b"".join(encoded)
        start = len(self._text)
        if self._ends.typecode == "I" and start + len(packed) > 2 ** (8 * self._ends.itemsize) - 1:
            self._ends = array("Q", self._ends)
        offsets = accumulate(map(len, encoded), initial=start)
        next(offsets)
        self._ends.extend(offsets)
        self._text.extend(packed)

    def __len__(self) -> int:
        return (len(self._ends) - 1) // self.width

    @property
    def nbytes(self) -> int:
        return len(self._text) + len(self._ends) * self._ends.itemsize

    def _cell(self, row: int, column: int) -> str:
        offset = int(row) * self.width + column
        return self._text[self._ends[offset]:self._ends[offset + 1]].decode("utf-8")

    def __getitem__(self, index):
        rows, column = index
        if isinstance(rows, slice):
            selected = range(*rows.indices(len(self)))
            return np.fromiter((self._cell(row, column) for row in selected), dtype=object, count=len(selected))
        return self._cell(rows, column)

CATEGORY_ORDER = (
    "核心性能", "游戏线程", "渲染线程", "GPU与绘制", "Tick与对象更新", "Actor数量",
    "内存与渲染资源", "网络", "文件IO与加载", "物理与动画", "安卓专项", "Profiler与其他",
)

FIELD_DESCRIPTIONS = {
    "EVENTS": "帧事件或标记文本",
    "FrameTime": "整帧耗时（ms）",
    "GameThreadTime": "游戏线程耗时（ms）",
    "RenderThreadTime": "渲染线程耗时（ms）",
    "RenderThreadTime_CriticalPath": "渲染线程关键路径统计（ms）",
    "RHIThreadTime": "渲染硬件接口线程耗时（ms）",
    "GPUTime": "GPU 帧耗时（ms）",
    "MaxFrameTime": "源 CSV 的最大帧耗时统计（ms）",
    "MemoryFreeMB": "可用内存（MB）",
    "PhysicalUsedMB": "物理内存使用量（MB）",
    "VirtualUsedMB": "虚拟内存使用量（MB）",
    "ExtendedUsedMB": "扩展内存使用量（MB）",
    "SystemMaxMB": "系统最大内存统计（MB）",
    "RHI/DrawCalls": "本帧绘制调用数量",
    "RHI/PrimitivesDrawn": "本帧绘制图元数量",
    "GC/Count": "垃圾回收次数",
    FPS_FIELD[0]: "1000 ÷ 当前帧耗时（ms）",
}


def field_description(name: str) -> str:
    if name in FIELD_DESCRIPTIONS:
        return tr(FIELD_DESCRIPTIONS[name])
    descriptions = {
        "Exclusive/": "对应线程或阶段的独占 CPU 耗时",
        "Ticks/": "计入统计的 Tick 数值，口径随字段而定",
        "ActorCount/": "该类型 Actor 的实例数量",
        "DrawCall/": "该渲染阶段产生的绘制调用数量",
        "AndroidCPU/": "安卓 CPU 温度、热状态或频率指标",
        "AndroidMemory/": "安卓系统内存与回收压力指标",
        "RenderTargetProfiler/": "该渲染目标的估算内存占用",
        "RenderTargetWasteProfiler/": "该渲染目标的估算浪费内存",
        "TextureProfiler/": "该纹理的估算内存占用",
        "TextureWasteProfiler/": "该纹理的估算浪费内存",
        "Replication/": "网络复制系统指标",
        "FileIO/": "文件 I/O 指标",
        "IoDispatcher/": "异步 I/O 调度指标",
        "IoDispatcherFileBackend/": "异步 I/O 文件后端指标",
        "PSO/": "管线状态对象缓存指标",
        "GPUMem/": "GPU 显存统计",
    }
    return tr(next((description for prefix, description in descriptions.items() if name.startswith(prefix)),
                   "引擎或项目注册的 CSV 字段"))


def field_category(name: str) -> str:
    if name in CORE_FIELDS:
        return "核心性能"
    if name.startswith(("AndroidCPU/", "AndroidMemory/")):
        return "安卓专项"
    if name.startswith(("Exclusive/GameThread/", "NavigationBuildDetailed/GameThread/", "Basic/")):
        return "游戏线程"
    if name.startswith(("Exclusive/RenderThread/", "RenderThreadIdle/", "RDGCount/")) or name == "DrawSceneCommand_StartDelay":
        return "渲染线程"
    if name.startswith(("RHI/", "DrawCall/", "GPUMem/", "PSO/", "LightCount/", "Dynamic")):
        return "GPU与绘制"
    if name.startswith("Ticks/"):
        return "Tick与对象更新"
    if name.startswith("ActorCount/"):
        return "Actor数量"
    if name.startswith(("RenderTarget", "TextureProfiler/", "TextureWasteProfiler/", "TextureStreaming/", "FMemory/", "DistanceField/")):
        return "内存与渲染资源"
    if name.startswith(("Replication/", "Networking/")):
        return "网络"
    if name.startswith(("FileIO/", "IoDispatcher/", "IoDispatcherFileBackend/", "LevelStreamingPendingPurge/")):
        return "文件IO与加载"
    if name.startswith(("Chaos/", "ChaosPhysics/", "AnimationParallelEvaluation/")):
        return "物理与动画"
    return "Profiler与其他"


def field_unit(key: FieldKey) -> str:
    name = key[0]
    if key == FPS_FIELD:
        return "FPS"
    if name in (*KEY_METRICS, "RenderThreadTime_CriticalPath", "MaxFrameTime") or name.startswith("Exclusive/"):
        return "ms"
    for suffix in ("MHz", "MB", "KB", "Bytes", "MS"):
        if name.endswith(suffix):
            return {"MS": "ms", "Bytes": tr("字节")}.get(suffix, suffix)
    if name.startswith(("ActorCount/", "DrawCall/")) or name in {"RHI/DrawCalls", "RHI/PrimitivesDrawn"}:
        return tr("个")
    return ""


def field_is_numeric(key: FieldKey) -> bool:
    return bool(field_unit(key)) or field_category(key[0]) in {"物理与动画", "安卓专项"} or key[0] == "GC/Count"


def field_label(key: FieldKey) -> str:
    name, occurrence = key
    name = tr(name) if occurrence <= 0 else name or tr("空表头")
    return name if occurrence <= 1 else tr("{0} [重复 #{1}]", name, occurrence)


def field_keys(headers: list[str]) -> tuple[FieldKey, ...]:
    counts: Counter[str] = Counter()
    keys = []
    for header in headers:
        counts[header] += 1
        keys.append((header, counts[header]))
    return tuple(keys)


@dataclass(eq=False)
class ProfileData:
    path: Path
    fields: tuple[FieldKey, ...]
    values: RawCells | np.ndarray
    sequences: np.ndarray
    metadata: dict[str, str]
    skipped: int = 0
    metadata_rows: int = 0
    encoding: str = "utf-8-sig"
    short_rows: int = 0
    row_issues: tuple[LocalizedText, ...] = ()
    _numbers: OrderedDict[FieldKey, np.ndarray] = field(default_factory=OrderedDict, init=False, repr=False)
    _decimals: dict[FieldKey, int] = field(default_factory=dict, init=False, repr=False)
    _event_times: tuple[int, np.ndarray] | None = field(default=None, init=False, repr=False)
    _event_markers: tuple[tuple[int, str], ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.positions = {key: index for index, key in enumerate(self.fields)}
        self._platform, self._platform_source = identify_platform(self.fields, self.metadata)
        frame_times = self.metric(FRAME_TIME)
        self.valid_frames = int(np.count_nonzero(np.isfinite(frame_times)))
        self.elapsed = None
        if not self.skipped and len(self) and np.isfinite(frame_times).all():
            with np.errstate(over="ignore"):
                elapsed = np.r_[0.0, np.cumsum(frame_times[:-1], dtype=float) / 1000.0]
            if np.isfinite(elapsed).all():
                self.elapsed = elapsed
        self._gpu_note = self._capture_gpu_status()

    @property
    def platform(self) -> str:
        return tr(self._platform)

    @property
    def platform_source(self) -> str:
        return str(self._platform_source)

    @property
    def row_notices(self) -> tuple[str, ...]:
        return tuple(str(issue) for issue in self.row_issues)

    def __len__(self) -> int:
        return len(self.sequences)

    def raw(self, key: FieldKey, row: int) -> str:
        index = self.positions.get(key)
        return "" if index is None else self.values[row, index]

    def row_for(self, sequence: int) -> int | None:
        if not len(self) or sequence < self.sequences[0] or sequence > self.sequences[-1]:
            return None
        index = int(np.searchsorted(self.sequences, sequence))
        return index if index < len(self) and self.sequences[index] == sequence else None

    def numbers(self, key: FieldKey) -> np.ndarray:
        cached = self._numbers.get(key)
        if cached is not None:
            self._numbers.move_to_end(key)
            return cached
        index = self.positions.get(key)
        if index is None:
            return np.full(len(self), np.nan)
        numbers = pd.to_numeric(self.values[:, index], errors="coerce").astype(float, copy=False)
        numbers[~np.isfinite(numbers)] = np.nan
        self._numbers[key] = numbers
        if len(self._numbers) > 64:
            self._numbers.popitem(last=False)
        return numbers

    def metric(self, key: FieldKey) -> np.ndarray:
        if key == FPS_FIELD:
            frame_times = self.metric(FRAME_TIME)
            return np.divide(1000.0, frame_times, out=np.full(len(self), np.nan), where=frame_times > 0)
        values = self.numbers(key)
        if key[0] in (FRAME_TIME[0], GPU_TIME[0]):
            return np.where(values > 0, values, np.nan)
        if key[0] in KEY_METRICS or key[0] in MEMORY_FIELDS:
            return np.where(values >= 0, values, np.nan)
        return values

    def source_details(self) -> str:
        details = [str(self.path), self.platform_source]
        for key, label in (("devicename", tr("设备")), ("deviceprofile", tr("设备配置")), ("rhi", "RHI"),
                           ("buildversion", tr("构建版本")), ("buildconfiguration", tr("构建配置"))):
            if self.metadata.get(key):
                details.append(f"{label}  {self.metadata[key]}")
        return "\n".join(details)

    def event_markers(self) -> tuple[tuple[int, str], ...]:
        """Return source row indices and nonempty labels in CSV order."""
        if self._event_markers is None:
            markers = []
            for key, column in self.positions.items():
                if key[0].casefold() == "events":
                    markers.extend((row, label) for row, value in enumerate(self.values[:, column])
                                   if (label := value.strip()))
            self._event_markers = tuple(sorted(markers, key=lambda marker: marker[0]))
        return self._event_markers

    def coordinates(self, axis: str, anchor_sequence: int | None = None) -> np.ndarray | None:
        if axis != "event":
            return self.elapsed if axis == "time" else self.sequences
        if self.elapsed is None or anchor_sequence is None:
            return None
        if self._event_times is None or self._event_times[0] != anchor_sequence:
            row = self.row_for(anchor_sequence)
            if row is None:
                return None
            self._event_times = (anchor_sequence, self.elapsed - self.elapsed[row])
        return self._event_times[1]

    def extent(self, axis: str, anchor_sequence: int | None = None) -> tuple[float, float] | None:
        coordinates = self.coordinates(axis, anchor_sequence)
        if coordinates is None or not len(coordinates):
            return None
        return float(coordinates[0]), float(coordinates[-1])

    def time_tolerance(self, *coordinates: float) -> float:
        scale = max((abs(value) for value in coordinates), default=1.0)
        return max(1e-12, np.finfo(float).eps * (len(self) + 1) * scale)

    def rows_in(self, axis: str, bounds: tuple[float, float] | None, anchor_sequence: int | None = None) -> slice:
        coordinates = self.coordinates(axis, anchor_sequence)
        if coordinates is None:
            return slice(0, 0)
        if bounds is None:
            return slice(0, len(self))
        low, high = sorted(bounds)
        if axis in ("time", "event"):
            margin = self.time_tolerance(low, high)
            low, high = low - margin, high + margin
        return slice(int(coordinates.searchsorted(low, side="left")),
                     int(coordinates.searchsorted(high, side="right")))

    def average(self, key: FieldKey, rows: slice) -> str:
        if key[0].casefold() == "events":
            return "—"
        values = finite_values(self.metric(key)[rows])
        if not len(values):
            return "—"
        mean = float(values.mean())
        if not math.isfinite(mean):
            return "—"
        if key not in self._decimals:
            column = self.values[:512, self.positions[key]]
            # Sample the source's display precision. The calculation uses all eligible values.
            decimals = 0
            for value in column:
                mantissa = value.strip().lower().split("e", 1)[0]
                if "." in mantissa:
                    decimals = max(decimals, len(mantissa.split(".", 1)[1]))
            self._decimals[key] = min(8, decimals)
        decimals = self._decimals[key]
        if not mean.is_integer():
            decimals = max(decimals, 2)
        if mean and abs(mean) < 0.5 * 10 ** -decimals:
            return f"{mean:.4g}"
        return f"{mean:.{decimals}f}"

    def _capture_gpu_status(self) -> str:
        if GPU_TIME not in self.positions:
            return "源文件无 GPUTime 字段"
        values = self.numbers(GPU_TIME)
        if not np.any(values > 0):
            finite = finite_values(values)
            if len(finite) and np.all(finite == 0):
                return "GPUTime 全为 0，GPU 采样待确认"
            return "GPUTime 缺少有效采样"
        return ""

    def gpu_status(self, row: int | None = None) -> str:
        if self._gpu_note:
            return tr(self._gpu_note)
        if row is not None and not self.numbers(GPU_TIME)[row] > 0:
            return tr("本帧没有有效 GPUTime")
        return ""


_META_KEY = re.compile(r"\[([\w. -]+)\]\Z")
_KNOWN_META = {
    "platform", "platformname", "buildversion", "buildconfiguration", "configuration",
    "config", "deviceprofile", "devicename", "date", "datetime", "commandline", "hascountdata", "rhi",
}


def _metadata_record(record: list[str], frame_index: int | None, width: int) -> dict[str, str]:
    first = _META_KEY.fullmatch(record[0].strip())
    if not first:
        return {}
    marked = {}
    for index in range(0, len(record) - 1, 2):
        match = _META_KEY.fullmatch(record[index].strip())
        if match:
            marked[match[1].casefold()] = record[index + 1].strip()
    if len(marked) > 1 and all(record[index].strip() == "" or _META_KEY.fullmatch(record[index].strip())
                               for index in range(0, len(record), 2)):
        return marked
    if first[1].casefold() not in _KNOWN_META:
        return {}
    if frame_index is not None and frame_index < len(record):
        try:
            if math.isfinite(float(record[frame_index])) and len(record) >= min(2, width):
                return {}
        except ValueError:
            pass
    return marked


def identify_platform(fields: tuple[FieldKey, ...], metadata: dict[str, str]) -> tuple[str, LocalizedText]:
    platform = metadata.get("platform") or metadata.get("platformname") or ""
    lower = platform.casefold()
    if lower:
        info = LocalizedText("CSV 平台信息 {0}", (platform,))
        if "android" in lower:
            return "安卓", info
        if lower in {"ios", "iphoneos", "tvos", "ipados"}:
            return ("iOS" if lower in {"ios", "iphoneos", "ipados"} else "tvOS"), info
        if lower.startswith(("win", "linux", "mac", "pc")):
            return "PC", info
        return platform, LocalizedText("CSV 平台信息")
    names = [name.casefold() for name, _ in fields]
    if any(name.startswith(("androidcpu/", "androidmemory/", "android/")) for name in names):
        return "安卓", LocalizedText("按安卓字段识别")
    if any(name.startswith(("ios/", "ioscpu/", "iosmemory/")) for name in names):
        return "iOS", LocalizedText("按 iOS 字段识别")
    pc_signals = (any(name.startswith("gpumem/") for name in names),
                  any("lumen." in name or name.startswith("distancefield/") for name in names),
                  sum("background worker #" in name for name in names) >= 8)
    if sum(pc_signals) >= 2:
        return "PC（推测）", LocalizedText("按显存、渲染或工作线程字段推测")
    return "平台待确认", LocalizedText("CSV 缺少明确的平台信息")


def _open_profile(path: Path, mode: str, **options):
    if path.name.casefold().endswith(".csv.gz"):
        return gzip.open(path, mode, **options)
    return path.open(mode, **options)


def _read_profile(path: Path, encoding: str, progress: Callable[[int], None] | None,
                  cancelled: Callable[[], bool] | None) -> ProfileData:
    with _open_profile(path, "rt", encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, strict=True)
        headers = next((row for row in reader if any(cell.strip() for cell in row)), None)
        if headers is None:
            raise ValueError(tr("CSV 为空，没有可读取的表头。"))
        keys = field_keys(headers)
        frame_index = keys.index(FRAME_TIME) if FRAME_TIME in keys else None
        width = len(headers)
        values = RawCells(width)
        sequences: list[int] = []
        metadata: dict[str, str] = {}
        row_notices: list[LocalizedText] = []
        sequence = skipped = metadata_rows = short_rows = 0
        previous_line = reader.line_num
        try:
            for index, record in enumerate(reader, 1):
                first_line = previous_line + 1
                previous_line = reader.line_num
                if index % 128 == 0 and cancelled is not None and cancelled():
                    raise LoadCancelled
                if index % 256 == 0 and progress is not None:
                    progress(index)
                if not record or not any(record):
                    continue
                info = _metadata_record(record, frame_index, width)
                if info:
                    metadata.update(info)
                    metadata_rows += 1
                    continue
                sequence += 1
                if (len(record) > width and any(record[width:])) or record == headers:
                    skipped += 1
                    if len(row_notices) < 24:
                        reason = (LocalizedText("重复表头") if record == headers
                                  else LocalizedText("列数 {0}，表头 {1}", (len(record), width)))
                        row_notices.append(LocalizedText("CSV 第 {0} 行（序号 {1}）：{2}，已跳过", (first_line, sequence, reason)))
                    continue
                if len(record) < width:
                    short_rows += 1
                    if len(row_notices) < 24:
                        row_notices.append(LocalizedText("CSV 第 {0} 行（序号 {1}）：列数 {2}，表头 {3}，尾部补空",
                                                         (first_line, sequence, len(record), width)))
                values.append(record[:width] + [""] * max(0, width - len(record)))
                sequences.append(sequence)
        except csv.Error as exc:
            raise ValueError(tr("CSV 第 {0} 行无法解析。{1}", reader.line_num, exc)) from exc
    if cancelled is not None and cancelled():
        raise LoadCancelled
    return ProfileData(path, keys, values, np.asarray(sequences, dtype=np.int64), metadata,
                       skipped, metadata_rows, encoding, short_rows, tuple(row_notices))


def load_profile(path: Path, *, progress: Callable[[int], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> ProfileData:
    if cancelled is not None and cancelled():
        raise LoadCancelled
    with _open_profile(path, "rb") as stream:
        prefix = stream.read(4)
    encodings = ("utf-16",) if prefix.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030")
    for encoding in encodings:
        try:
            return _read_profile(path, encoding, progress, cancelled)
        except UnicodeDecodeError:
            continue
    raise ValueError(tr("CSV 编码无法识别。支持 UTF-8、UTF-16（带 BOM）和 GB18030。"))


def finite_values(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def over_budget_runs(data: ProfileData, rows: slice, target_fps: float) -> np.ndarray:
    """Return the inclusive first and last row of each consecutive over-budget run."""
    start, stop, _ = rows.indices(len(data))
    over = np.flatnonzero(data.numbers(FRAME_TIME)[start:stop] > 1000.0 / target_fps) + start
    if not over.size:
        return np.empty((0, 2), dtype=np.intp)
    split = np.flatnonzero(np.diff(data.sequences[over]) != 1) + 1
    return np.column_stack((over[np.r_[0, split]], over[np.r_[split, len(over)] - 1]))


@dataclass(frozen=True)
class FrameStats:
    records: int
    valid: int
    fps: float | None = None
    mean_ms: float | None = None
    p50: float | None = None
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None
    max_ms: float | None = None
    over_budget: int = 0
    over_percent: float | None = None
    memory_mean: float | None = None
    memory_peak: float | None = None


def summarize(data: ProfileData, rows: slice, target_fps: float) -> FrameStats:
    times = finite_values(data.metric(FRAME_TIME)[rows])
    memory = finite_values(data.metric(("PhysicalUsedMB", 1))[rows])
    mem_stats = {
        "memory_mean": float(memory.mean()) if memory.size else None,
        "memory_peak": float(memory.max()) if memory.size else None,
    }
    records = len(data.sequences[rows])
    if not times.size:
        return FrameStats(records, 0, **mem_stats)
    mean = float(times.mean())
    p50, p90, p95, p99 = (float(number) for number in np.percentile(times, [50, 90, 95, 99]))
    over = int(np.count_nonzero(times > 1000.0 / target_fps))
    return FrameStats(records, len(times), 1000.0 / mean, mean, p50, p90, p95, p99,
                      float(times.max()), over, 100.0 * over / len(times), **mem_stats)


def describe_frame(data: ProfileData, row: int, target_fps: float) -> tuple[str, list[tuple[str, str, str]]]:
    candidates = []
    for name in KEY_METRICS[1:]:
        value = data.numbers((name, 1))[row]
        if value > 0:
            candidates.append((name, value))
    candidates.sort(key=lambda candidate: candidate[1], reverse=True)
    frame_time = data.numbers(FRAME_TIME)[row]
    waits, work, ticks = [], [], []
    for column, key in enumerate(data.fields):
        name = key[0]
        if not name.startswith(("Exclusive/", "Ticks/")):
            continue
        raw = data.values[row, column]
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        if name.startswith("Ticks/"):
            group, target = tr("Tick 原始值"), ticks
        elif "/EventWait" in name:
            group, target = tr("等待"), waits
        else:
            group, target = tr("执行"), work
        target.append((value, group, field_label(key), raw))
    for group in (work, waits, ticks):
        group.sort(key=lambda item: item[0], reverse=True)
    if not candidates or not frame_time > 0:
        message = tr("当前帧采样不足，瓶颈待确认。")
    else:
        top_name, top_value = candidates[0]
        budget = 1000.0 / target_fps
        if frame_time <= budget:
            message = tr("在目标帧预算内。已采样线程中 {0} 耗时最高。", top_name)
        elif waits and waits[0][0] >= frame_time * 0.25:
            message = tr("超出帧预算，{0} 等待较长。可结合执行项检查等待来源。", waits[0][2])
        elif len(candidates) < 2 or top_value < frame_time * 0.65:
            message = tr("超出帧预算，{0} 为最高可用耗时。瓶颈待确认，可检查同步等待、限帧及采样覆盖。", top_name)
        else:
            close = [name for name, value in candidates if value >= top_value * 0.90]
            message = tr("超出帧预算，优先检查 {0}。", '、'.join(close))
    gpu_status = data.gpu_status(row)
    if gpu_status:
        message += "\n" + tr("{0}。", gpu_status)
    details = [(group, name, raw) for _, group, name, raw in (*work[:12], *waits[:8], *ticks[:8])]
    return message, details
