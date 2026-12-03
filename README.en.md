# Unreal CSV Profile Analyzer

[简体中文](README.md)

A Windows desktop tool for frame-by-frame analysis of Unreal Engine CSV Profiler captures from PC, Android, and iOS. Drop in captures to inspect thread timings, GPU, memory, and file I/O, navigate stutters, or compare the same part of a test across builds.

## Screenshots

These screenshots use synthetic captures.

### Linked charts and event alignment

![English interface showing linked charts, event alignment, and stutter marks](screenshot-charts-en.png)

### Frame inspection

![English frame table with range means and a locked source frame](screenshot-frames-en.png)

### Multi-run regression

![English regression view showing baseline and candidate groups and per-run statistics](screenshot-regression-en.png)

## Quick start

1. Clone this repository or download and extract the source ZIP.
2. Install 64-bit Python 3.11 or newer. This project was verified on Windows with Python 3.14.
3. From the application folder, install the dependencies.

```powershell
py -m pip install -r requirements.txt
```

Double-click `ProfileAnalyzer.pyw` to launch, or use `pythonw.exe` from the same Python installation. Select Simplified Chinese or English from **Language** in the top-right corner.

```powershell
pythonw.exe ProfileAnalyzer.pyw
```

Run `py app.py` to see startup errors in a terminal. You can drop one or more `.csv` or `.csv.gz` files directly into the window.

## Features

| Feature | What you can do |
|---|---|
| Multi-file comparison | Toggle captures individually. File colors and line styles identify them in trends, histograms, cumulative distributions, and percentile charts. |
| Linked metrics | Give frame time, memory, and I/O their own Y-axes. Zoom, hover, and lock a frame across a shared X-axis. |
| Event alignment | Choose an `EVENTS` marker or pick a frame on the preview. Set each capture's anchor to 0 seconds. Source frame number and elapsed-time views are also available. |
| Range statistics | Drag to select a range or enter start and end values. Restrict comparisons to common coverage and inspect valid sample counts, means, P95, P99, over-budget rates, and baseline deltas. |
| Stutter navigation | Set a target FPS to define the frame budget. Jump to consecutive over-budget spans, inspect span duration, and lock the peak frame. |
| Frame data | Keep source order and precision, sort by column, search cells or headers, and jump to a source frame. The frame number and mean row stay visible while scrolling. |
| Custom fields | Save selected fields per capture or name a reusable preset. Use the field glossary to look up original column names and their meaning. |
| Comparison sessions | Restore the file list, visibility, baseline, chart, range, event anchors, and regression groups. Sessions reference CSV files by path. Relative paths are supported for CSVs alongside the session. |
| Results and exports | Save a PNG of the selected range, export a spreadsheet with coverage and baseline deltas, or copy a text summary. |
| Multi-run regression | Group captures as baseline or candidate and review per-run P95, P99, over-budget rate, and peak memory. Compare group medians, min–max ranges, and spreads. |

## Example workflow

- **Compare builds.** Import baseline and candidate captures from the same device, scene, and quality settings. Choose a baseline in **Comparison stats**. To compare a specific action, align the `LoadStart` marks and select the same window around the event.
- **Inspect a stutter.** Enter a target FPS on the Charts tab. Use **Stutter navigation** to jump to a span and inspect its peak frame. The **Current frame** panel shows the available game, render, RHI and GPU timings alongside recorded waits and work.
- **Check reproducibility.** Capture several runs of each build and import them into the two groups on **Regression**. Inspect individual runs and group spreads, then use the group medians to compare builds. Enable **Use chart range** to apply the chart alignment and selection.

## Data and calculations

- Data records are displayed in source frame order with their original numeric text. The importer identifies metadata, short rows, and malformed records. It uses platform metadata when present and shows an inference or an unknown status otherwise.
- A valid `FrameTime` is finite and greater than zero. Mean FPS is `1000 ÷ mean frame time (ms)`. The over-budget rate divides over-budget frames by valid frame times. A/B rate deltas use percentage points.
- Elapsed time is computed from `FrameTime`. Full, valid frame timings are required for elapsed-time and event alignment. Source frame numbers remain available when time alignment is unavailable.
- The app flags missing, zero-only, or invalid `GPUTime` samples. Memory mean and peak use the available `PhysicalUsedMB` values.
- Regression summaries give every recording equal weight. P95 is the frame time at or below which about 95% of valid frame times fall. GPU, memory, and I/O coverage depend on what the CSV recorded.
- CSVs and sessions are processed locally. Exported spreadsheets include source paths for traceability.

## Support via WeChat

If the tool saves you time working with performance captures, you can optionally support the author through WeChat. Click the image to view it at full size.

<a href="wechat-sponsor.jpg"><img src="wechat-sponsor.jpg" alt="WeChat sponsor QR code for Zephyr Yard" width="280"></a>
