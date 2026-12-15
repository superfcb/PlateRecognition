"""Dark-themed Tkinter front end for Chinese license-plate recognition.

Notable behaviour:

* the window opens before PyTorch is imported, so the GUI is responsive while
  models load in a background worker;
* the fast mode works on CPU too and merely lowers the detector input size
  (and uses every second frame for video);
* video results are stabilised over a short voting window;
* results are saved under the visible ``results`` folder next to the app and
  shown in a list with colour and confidence.
"""

from __future__ import annotations

import csv
import ctypes
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from app_paths import app_root, default_output_dir, resource_path
from media import (
    cv_imread,
    media_kind,
    probe_video,
)
from tracking import color_label

LOGGER = logging.getLogger(__name__)
APP_TITLE = "车牌识别"
UI_FONT = "Microsoft YaHei UI"
PREVIEW_PLACEHOLDER = "选择文件后，识别结果将在这里显示"


def _set_windows_app_identity() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "ChineseLicensePlateRecognition.App"
            )
        except Exception:  # pragma: no cover - cosmetic only
            pass


def _setup_logging() -> None:
    """Log unexpected failures to a file (the windowed exe has no console)."""
    try:
        log_dir = app_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "plate_recognition.log"
        root_logger = logging.getLogger()
        if not any(
            isinstance(handler, RotatingFileHandler)
            and Path(getattr(handler, "baseFilename", "")).resolve() == log_file.resolve()
            for handler in root_logger.handlers
        ):
            handler = RotatingFileHandler(
                log_file, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
            )
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            )
            root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)
    except OSError:
        pass


class PlateRecognitionApp:
    """Tk application.  Model loading happens lazily in a worker thread."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.colors = {
            "background": "#0f172a",
            "sidebar": "#111c34",
            "card": "#17243d",
            "card_light": "#1e2e4d",
            "border": "#253657",
            "text": "#e6edf7",
            "muted": "#91a4c2",
            "accent": "#36c5f0",
            "accent_active": "#67d8f6",
            "success": "#37d67a",
            "danger": "#f26d6d",
        }
        self.root.title(APP_TITLE)
        self.root.configure(bg=self.colors["background"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.output_dir = default_output_dir()
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            LOGGER.exception("无法创建输出目录：%s", self.output_dir)

        self.selected_path = tk.StringVar(value="请选择图片或视频文件")
        self.status = tk.StringVar(value="请选择图片或视频文件")
        self.preview_info = tk.StringVar(value="尚未选择文件")
        self.result_count = tk.StringVar(value="尚未识别")
        self.device_label = tk.StringVar(value="启动识别时加载")
        self.progress = tk.DoubleVar(value=0)
        self.color_enabled = tk.BooleanVar(value=True)
        self.fast_mode = tk.BooleanVar(value=False)
        self.smooth_video = tk.BooleanVar(value=True)

        self.media_path: Path | None = None
        self.current_kind: str | None = None
        self.current_summary: list[dict] = []
        self.last_output_path: Path | None = None
        self.preview_image: Image.Image | None = None
        self.preview_photo = None
        self.pipeline = None
        self.running = False
        self.worker_thread: threading.Thread | None = None
        self.worker_queue: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self._close_deadline = 0.0

        self._set_window_icon()
        self._build_ui()
        self._center_window()
        self._refresh_buttons()
        self.root.bind("<Control-o>", lambda _event: self.select_file())
        self.root.bind("<F5>", lambda _event: self.start_recognition())
        self.root.bind("<Escape>", lambda _event: self.cancel_recognition())
        self.root.after(100, self._poll_worker)

    # ------------------------------------------------------------------ window
    def _set_window_icon(self) -> None:
        icon_png = resource_path("assets", "plate_icon.png")
        icon_ico = resource_path("assets", "plate_icon.ico")
        try:
            if icon_png.is_file():
                self.app_icon = ImageTk.PhotoImage(Image.open(icon_png))
                self.root.iconphoto(True, self.app_icon)
            if os.name == "nt" and icon_ico.is_file():
                self.root.iconbitmap(str(icon_ico))
        except Exception:  # icon problems must never prevent starting
            LOGGER.warning("无法设置窗口图标", exc_info=True)

    def _center_window(self) -> None:
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width = max(940, min(1180, screen_width - 80))
        height = max(580, min(680, screen_height - 140))
        width = min(width, screen_width)
        height = min(height, screen_height)
        x = max((screen_width - width) // 2, 0)
        y = max((screen_height - height) // 2 - 20, 0)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(min(940, screen_width), min(570, screen_height))

    # --------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        colors = self.colors
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("App.TFrame", background=colors["background"])
        style.configure("Sidebar.TFrame", background=colors["sidebar"])
        style.configure("Card.TFrame", background=colors["card"])
        style.configure(
            "Title.TLabel",
            background=colors["sidebar"],
            foreground=colors["text"],
            font=(UI_FONT, 22, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=colors["sidebar"],
            foreground=colors["muted"],
            font=(UI_FONT, 10),
        )
        style.configure(
            "SidebarSection.TLabel",
            background=colors["sidebar"],
            foreground=colors["muted"],
            font=(UI_FONT, 9),
        )
        style.configure(
            "SidebarText.TLabel",
            background=colors["sidebar"],
            foreground=colors["text"],
            font=(UI_FONT, 10),
        )
        style.configure(
            "SidebarMuted.TLabel",
            background=colors["sidebar"],
            foreground=colors["muted"],
            font=(UI_FONT, 9),
        )
        style.configure(
            "Heading.TLabel",
            background=colors["background"],
            foreground=colors["text"],
            font=(UI_FONT, 17, "bold"),
        )
        style.configure(
            "PageSubtitle.TLabel",
            background=colors["background"],
            foreground=colors["muted"],
            font=(UI_FONT, 9),
        )
        style.configure(
            "CardTitle.TLabel",
            background=colors["card"],
            foreground=colors["text"],
            font=(UI_FONT, 10, "bold"),
        )
        style.configure(
            "Muted.TLabel",
            background=colors["card"],
            foreground=colors["muted"],
            font=(UI_FONT, 9),
        )
        style.configure(
            "Hint.TLabel",
            background=colors["card"],
            foreground=colors["muted"],
            font=(UI_FONT, 8),
        )
        style.configure(
            "Footer.TLabel",
            background=colors["background"],
            foreground=colors["muted"],
            font=(UI_FONT, 9),
        )
        style.configure(
            "Accent.TButton",
            background=colors["accent"],
            foreground="#082032",
            font=(UI_FONT, 10, "bold"),
            padding=(14, 8),
            borderwidth=0,
        )
        style.map(
            "Accent.TButton",
            background=[("active", colors["accent_active"]), ("disabled", "#2c4a63")],
            foreground=[("disabled", "#7ea1b4")],
        )
        style.configure(
            "Secondary.TButton",
            background=colors["card_light"],
            foreground=colors["text"],
            font=(UI_FONT, 9),
            padding=(10, 7),
            borderwidth=0,
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#2a3e66"), ("disabled", "#1a2943")],
            foreground=[("disabled", "#647a99")],
        )
        style.configure(
            "Path.TEntry",
            fieldbackground=colors["card_light"],
            foreground=colors["text"],
            bordercolor=colors["border"],
            padding=8,
        )
        style.map(
            "Path.TEntry",
            fieldbackground=[("readonly", colors["card_light"])],
            foreground=[("readonly", colors["text"])],
        )
        style.configure(
            "App.Horizontal.TProgressbar",
            troughcolor=colors["card_light"],
            background=colors["success"],
            bordercolor=colors["card"],
            lightcolor=colors["success"],
            darkcolor=colors["success"],
        )
        style.configure(
            "Results.Treeview",
            background=colors["card_light"],
            fieldbackground=colors["card_light"],
            foreground=colors["text"],
            rowheight=28,
            font=(UI_FONT, 9),
            borderwidth=0,
        )
        style.map(
            "Results.Treeview",
            background=[("selected", colors["accent"])],
            foreground=[("selected", "#082032")],
        )
        style.configure(
            "Results.Treeview.Heading",
            background="#22314f",
            foreground=colors["text"],
            font=(UI_FONT, 9, "bold"),
            relief="flat",
        )
        style.map("Results.Treeview.Heading", background=[("active", "#2c3e63")])
        style.configure(
            "Vertical.TScrollbar",
            background=colors["card_light"],
            troughcolor=colors["card"],
            bordercolor=colors["card"],
            arrowcolor=colors["muted"],
        )

        shell = ttk.Frame(self.root, style="App.TFrame")
        shell.pack(fill=tk.BOTH, expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)

        # ------------------------------------------------------------- sidebar
        sidebar = ttk.Frame(shell, style="Sidebar.TFrame", padding=(22, 22, 22, 18))
        sidebar.grid(row=0, column=0, sticky="nsew")
        ttk.Label(sidebar, text="PLATE", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(sidebar, text="车牌智能识别", style="Subtitle.TLabel").pack(
            anchor=tk.W, pady=(2, 30)
        )
        ttk.Label(sidebar, text="识别流程", style="SidebarSection.TLabel").pack(
            anchor=tk.W
        )
        for text in ("01  选择媒体文件", "02  开始模型识别", "03  查看输出结果"):
            ttk.Label(sidebar, text=text, style="SidebarText.TLabel").pack(
                anchor=tk.W, pady=(14, 8) if text.startswith("01") else 8
            )
        ttk.Label(
            sidebar,
            text="支持蓝牌、黄牌、新能源、警牌、双层等常见车牌",
            style="SidebarMuted.TLabel",
            wraplength=170,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(10, 0))
        tk.Frame(sidebar, bg=colors["sidebar"]).pack(fill=tk.BOTH, expand=True)
        tk.Frame(sidebar, bg=colors["border"], height=1).pack(fill=tk.X, pady=(0, 12))
        ttk.Label(sidebar, text="运行设备", style="SidebarMuted.TLabel").pack(anchor=tk.W)
        ttk.Label(
            sidebar,
            textvariable=self.device_label,
            style="SidebarText.TLabel",
            wraplength=170,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(2, 0))

        # ------------------------------------------------------------- content
        content = ttk.Frame(shell, style="App.TFrame", padding=(26, 18, 26, 16))
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(3, weight=1)
        ttk.Label(content, text="开始识别", style="Heading.TLabel").grid(
            row=0, column=0, sticky=tk.W
        )
        ttk.Label(
            content,
            text="选择一张图片或一段视频，自动检测并识别车牌",
            style="PageSubtitle.TLabel",
        ).grid(row=1, column=0, sticky=tk.W, pady=(2, 12))

        controls = ttk.Frame(content, style="Card.TFrame", padding=(16, 14))
        controls.grid(row=2, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)

        input_header = ttk.Frame(controls, style="Card.TFrame")
        input_header.grid(row=0, column=0, sticky="ew")
        input_header.columnconfigure(0, weight=1)
        ttk.Label(input_header, text="输入文件", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky=tk.W
        )
        self.select_button = ttk.Button(
            input_header,
            text="选择图片 / 视频",
            command=self.select_file,
            style="Secondary.TButton",
        )
        self.select_button.grid(row=0, column=1, sticky=tk.E)
        ttk.Entry(
            controls,
            textvariable=self.selected_path,
            state="readonly",
            style="Path.TEntry",
        ).grid(row=1, column=0, sticky="ew", pady=(10, 12))

        options = ttk.Frame(controls, style="Card.TFrame")
        options.grid(row=2, column=0, sticky=tk.W)
        self.color_check = self._make_check(options, "识别车牌颜色", self.color_enabled)
        self.color_check.pack(side=tk.LEFT)
        self.fast_check = self._make_check(
            options, "快速模式（512 / 跳帧）", self.fast_mode
        )
        self.fast_check.pack(side=tk.LEFT, padx=(18, 0))
        self.smooth_check = self._make_check(
            options, "视频结果平滑", self.smooth_video
        )
        self.smooth_check.pack(side=tk.LEFT, padx=(18, 0))
        ttk.Label(
            controls,
            text="快速模式使用 512 输入；视频每隔一帧识别，输出视频仍保持原帧率。",
            style="Hint.TLabel",
        ).grid(row=3, column=0, sticky=tk.W, pady=(8, 12))

        actions = ttk.Frame(controls, style="Card.TFrame")
        actions.grid(row=4, column=0, sticky="ew")
        actions.columnconfigure(1, weight=1)
        self.start_button = ttk.Button(
            actions,
            text="开始识别",
            command=self.start_recognition,
            style="Accent.TButton",
        )
        self.start_button.grid(row=0, column=0, sticky=tk.W)
        self.cancel_button = ttk.Button(
            actions,
            text="停止",
            command=self.cancel_recognition,
            style="Secondary.TButton",
        )
        self.cancel_button.grid(row=0, column=2, padx=(8, 0))
        self.open_button = ttk.Button(
            actions,
            text="打开结果",
            command=self.open_output,
            style="Secondary.TButton",
        )
        self.open_button.grid(row=0, column=3, padx=(8, 0))
        self.open_folder_button = ttk.Button(
            actions,
            text="打开文件夹",
            command=self.open_output_folder,
            style="Secondary.TButton",
        )
        self.open_folder_button.grid(row=0, column=4, padx=(8, 0))

        # ---------------------------------------------------------- preview/results
        body = ttk.Frame(content, style="App.TFrame")
        body.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        body.columnconfigure(0, weight=1, minsize=280)
        body.columnconfigure(1, weight=0, minsize=336)
        body.rowconfigure(0, weight=1)

        preview_card = ttk.Frame(body, style="Card.TFrame", padding=(14, 12))
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        preview_card.columnconfigure(0, weight=1)
        preview_card.rowconfigure(2, weight=1)
        ttk.Label(preview_card, text="识别预览", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky=tk.W
        )
        ttk.Label(
            preview_card,
            textvariable=self.preview_info,
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky=tk.W, pady=(2, 8))
        self.preview_label = tk.Label(
            preview_card,
            bg=colors["card"],
            fg=colors["muted"],
            text=PREVIEW_PLACEHOLDER,
            font=(UI_FONT, 11),
            anchor=tk.CENTER,
            justify=tk.CENTER,
        )
        self.preview_label.grid(row=2, column=0, sticky="nsew")
        self.preview_label.bind("<Configure>", self._resize_preview)

        results_card = ttk.Frame(body, style="Card.TFrame", padding=(14, 12))
        results_card.grid(row=0, column=1, sticky="nsew")
        results_card.columnconfigure(0, weight=1)
        results_card.rowconfigure(1, weight=1)
        results_header = ttk.Frame(results_card, style="Card.TFrame")
        results_header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        results_header.columnconfigure(0, weight=1)
        ttk.Label(results_header, text="识别结果", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky=tk.W
        )
        ttk.Label(
            results_header,
            textvariable=self.result_count,
            style="Muted.TLabel",
        ).grid(row=0, column=1, sticky=tk.E)

        tree_frame = ttk.Frame(results_card, style="Card.TFrame")
        tree_frame.grid(row=1, column=0, sticky="nsew")
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        columns = ("plate", "color", "conf", "count")
        self.results_tree = ttk.Treeview(
            tree_frame,
            columns=columns,
            show="headings",
            style="Results.Treeview",
            selectmode="extended",
            height=7,
        )
        headings = {
            "plate": ("车牌号", 120, True),
            "color": ("颜色", 64, False),
            "conf": ("置信度", 52, False),
            "count": ("帧数", 44, False),
        }
        for column, (text, width, stretch) in headings.items():
            self.results_tree.heading(column, text=text, anchor=tk.CENTER)
            self.results_tree.column(
                column, width=width, minwidth=width, anchor=tk.CENTER, stretch=stretch
            )
        self.results_tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.results_tree.yview
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.results_tree.configure(yscrollcommand=scrollbar.set)

        results_actions = ttk.Frame(results_card, style="Card.TFrame")
        results_actions.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.copy_button = ttk.Button(
            results_actions,
            text="复制车牌",
            command=self.copy_results,
            style="Secondary.TButton",
        )
        self.copy_button.pack(side=tk.LEFT)
        self.export_button = ttk.Button(
            results_actions,
            text="导出 CSV",
            command=self.export_results,
            style="Secondary.TButton",
        )
        self.export_button.pack(side=tk.LEFT, padx=(8, 0))

        footer = ttk.Frame(content, style="App.TFrame")
        footer.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(
            footer,
            textvariable=self.status,
            style="Footer.TLabel",
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=560,
        )
        self.status_label.grid(row=0, column=0, sticky="w")
        ttk.Progressbar(
            footer,
            variable=self.progress,
            maximum=100,
            mode="determinate",
            style="App.Horizontal.TProgressbar",
            length=190,
        ).grid(row=0, column=1, sticky="e", padx=(12, 0))

    def _make_check(self, parent, text, variable) -> tk.Checkbutton:
        colors = self.colors
        return tk.Checkbutton(
            parent,
            text=text,
            variable=variable,
            bg=colors["card"],
            fg=colors["text"],
            activebackground=colors["card"],
            activeforeground=colors["text"],
            selectcolor=colors["accent"],
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            font=(UI_FONT, 9),
            anchor=tk.W,
        )

    # --------------------------------------------------------------- selection
    def select_file(self) -> None:
        if self.running:
            return
        path = filedialog.askopenfilename(
            title="选择图片或视频",
            filetypes=[
                (
                    "图片和视频",
                    "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff "
                    "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.webm *.mpg *.mpeg *.flv",
                ),
                ("图片", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("视频", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.webm *.mpg *.mpeg *.flv"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        source = Path(path)
        if not source.is_file():
            messagebox.showwarning("提示", "请选择有效的图片或视频文件")
            return
        try:
            kind = media_kind(source)
            if kind == "image":
                frame = cv_imread(source)
                if frame is None:
                    raise RuntimeError("图片无法解码")
                height, width = frame.shape[:2]
                info = f"{width}×{height} · 图片"
            elif kind == "video":
                meta = probe_video(source)
                if meta is None:
                    raise RuntimeError("视频无法打开或读取首帧")
                frame = meta["frame"]
                info = f"{meta['width']}×{meta['height']} · {meta['fps']:.1f} fps"
                if meta["duration"]:
                    info += f" · {meta['duration']:.1f} s"
            else:
                raise RuntimeError("不支持的文件格式")
        except Exception as exc:
            messagebox.showerror("无法预览", f"{source.name}\n{exc}")
            return

        self.media_path = source
        self.current_kind = kind
        self.selected_path.set(str(source))
        self.preview_info.set(info)
        self.preview_image = None
        self._show_preview(frame)
        self.current_summary = []
        self.last_output_path = None
        self._populate_results([])
        self.result_count.set("尚未识别")
        self.progress.set(0)
        self.status.set("已选择文件，点击“开始识别”")
        self._refresh_buttons()

    # -------------------------------------------------------------- recognition
    def start_recognition(self) -> None:
        if self.running:
            return
        source = self.media_path
        if source is None or not source.is_file():
            messagebox.showwarning("提示", "请先选择有效的图片或视频文件")
            return
        try:
            kind = self.current_kind or media_kind(source)
            if kind is None:
                raise RuntimeError("不支持的文件格式")
        except Exception as exc:
            messagebox.showerror("无法识别", str(exc))
            return

        self.current_kind = kind
        self.cancel_event.clear()
        self.progress.set(0)
        self.current_summary = []
        self.last_output_path = None
        self._populate_results([])
        self.result_count.set("识别中...")
        self.running = True
        self.status.set("正在加载模型...")
        self._refresh_buttons()

        is_color = bool(self.color_enabled.get())
        fast = bool(self.fast_mode.get())
        img_size = 512 if fast else 640
        stride = 2 if (fast and kind == "video") else 1
        smooth = bool(self.smooth_video.get()) and kind == "video"
        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(source, kind, is_color, img_size, stride, smooth),
            name="plate-recognition-worker",
            daemon=True,
        )
        self.worker_thread.start()

    def cancel_recognition(self) -> None:
        if not self.running or self.current_kind != "video":
            return
        self.cancel_event.set()
        if self.cancel_button.cget("state") != tk.DISABLED:
            self.cancel_button.configure(state=tk.DISABLED)
        self.status.set("正在停止，请稍候...")

    def _worker(
        self,
        source: Path,
        kind: str,
        is_color: bool,
        img_size: int,
        stride: int,
        smooth: bool,
    ) -> None:
        """Runs off the UI thread and communicates exclusively via the queue."""
        try:
            # Importing PyTorch is deliberately deferred until a run starts.
            from pipeline import RecognitionPipeline

            if self.pipeline is None:
                self.pipeline = RecognitionPipeline(
                    device="auto", is_color=is_color, img_size=img_size
                )
                self.worker_queue.put(("device", self.pipeline.device_label))
            else:
                self.pipeline.configure(is_color=is_color, img_size=img_size)

            def build_cpu_pipeline():
                return RecognitionPipeline(
                    device="cpu", is_color=is_color, img_size=img_size
                )

            def run(pipeline):
                if kind == "image":
                    return pipeline.process_image(source, output_dir=self.output_dir)
                return pipeline.process_video(
                    source,
                    output_dir=self.output_dir,
                    stride=stride,
                    smooth=smooth,
                    progress=self._make_progress_callback(),
                    cancel_event=self.cancel_event,
                )

            try:
                self.pipeline.load_models()
                result = run(self.pipeline)
            except Exception as exc:
                if not self._should_fallback_to_cpu(exc):
                    raise
                LOGGER.warning("GPU 运行失败，切换到 CPU 重试：%s", exc, exc_info=True)
                self.worker_queue.put(("status", "GPU 运行失败，正在切换到 CPU 重试..."))
                self.pipeline = build_cpu_pipeline()
                self.worker_queue.put(("device", self.pipeline.device_label))
                result = run(self.pipeline)

            payload = {
                "kind": kind,
                "annotated": result.annotated,
                "output": result.output,
                "summary": result.summary,
                "elapsed": result.elapsed,
                "cancelled": bool(getattr(result, "cancelled", False)),
                "frame_count": int(getattr(result, "frame_count", 1)),
                "inferred_frames": int(getattr(result, "inferred_frames", 1)),
            }
            self.worker_queue.put(("finished", payload))
            LOGGER.info(
                "识别完成：%s -> %s（%s 个号牌，%.1fs）",
                source,
                result.output,
                len(result.summary),
                result.elapsed,
            )
        except Exception as exc:
            LOGGER.exception("识别任务失败：%s", source)
            self.worker_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _should_fallback_to_cpu(self, exc: Exception) -> bool:
        pipeline = self.pipeline
        if pipeline is None or pipeline.device.type != "cuda":
            return False
        if not pipeline.loaded:
            return True
        message = str(exc).lower()
        return any(
            keyword in message
            for keyword in ("cuda", "cudnn", "out of memory", "gpu", "no kernel image")
        )

    def _make_progress_callback(self):
        state = {"last": 0.0}

        def callback(percent: float, done: int, total: int) -> None:
            now = time.monotonic()
            if (
                now - state["last"] >= 0.15
                or done == 1
                or (total > 0 and done >= total)
            ):
                state["last"] = now
                self.worker_queue.put(("progress", percent, done, total))

        return callback

    # ---------------------------------------------------------------- messages
    def _poll_worker(self) -> None:
        try:
            while True:
                try:
                    event = self.worker_queue.get_nowait()
                except queue.Empty:
                    break
                self._handle_worker_event(event)
        finally:
            self.root.after(100, self._poll_worker)

    def _handle_worker_event(self, event) -> None:
        kind = event[0]
        if kind == "status":
            self.status.set(event[1])
        elif kind == "device":
            self.device_label.set(event[1])
        elif kind == "progress":
            _percent, done, total = event[1], event[2], event[3]
            value = max(0.0, min(100.0, _percent))
            self.progress.set(value)
            if total > 0:
                self.status.set(f"正在识别视频：{value:.0f}%")
            else:
                self.status.set(f"正在识别视频：第 {done} 帧")
        elif kind == "finished":
            self._on_finished(event[1])
        elif kind == "error":
            self._on_error(event[1])

    def _on_finished(self, payload: dict) -> None:
        self.running = False
        summary = payload.get("summary") or []
        self.current_summary = summary
        output = payload.get("output")
        self.last_output_path = Path(output) if output else None
        annotated = payload.get("annotated")
        if annotated is not None:
            self._show_preview(annotated)
        self._populate_results(summary)
        if not summary:
            self.result_count.set("未识别到车牌")
        elapsed = float(payload.get("elapsed", 0.0))
        cancelled = bool(payload.get("cancelled"))
        kind = payload.get("kind", self.current_kind)
        if cancelled:
            self.status.set("已停止，本次视频未保存输出文件")
        elif self.last_output_path is not None:
            suffix = "未识别到车牌，" if not summary else ""
            if kind == "video":
                self.status.set(
                    f"{suffix}识别完成：{payload.get('frame_count', 0)} 帧，"
                    f"{elapsed:.1f}s，已保存 {self.last_output_path.name}"
                )
            else:
                self.status.set(
                    f"{suffix}识别完成（{elapsed:.1f}s），已保存 {self.last_output_path.name}"
                )
            self.progress.set(100)
        else:
            self.status.set("识别完成，但未生成输出文件")
        self._refresh_buttons()

    def _on_error(self, message: str) -> None:
        self.running = False
        self.progress.set(0)
        self.result_count.set("识别失败")
        self.status.set("识别失败，详情已写入 logs/plate_recognition.log")
        self._refresh_buttons()
        messagebox.showerror("识别失败", message)

    # ------------------------------------------------------------------ results
    def _populate_results(self, summary: list[dict]) -> None:
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        for row in summary:
            color = color_label(row) or "—"
            self.results_tree.insert(
                "",
                tk.END,
                values=(
                    row.get("plate_no", ""),
                    color,
                    f"{float(row.get('rec_conf', 0.0)) * 100:.1f}%",
                    row.get("count", 1),
                ),
            )
        if summary:
            self.result_count.set(f"{len(summary)} 个号牌")
        else:
            self.result_count.set("尚未识别")

    def copy_results(self) -> None:
        selection = self.results_tree.selection()
        if selection:
            plates = [self.results_tree.item(item, "values")[0] for item in selection]
        else:
            plates = [row.get("plate_no", "") for row in self.current_summary]
        plates = [plate for plate in plates if plate]
        if not plates:
            messagebox.showwarning("提示", "当前没有可复制的车牌号")
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append("\n".join(plates))
            self.root.update_idletasks()
            self.status.set(f"已复制 {len(plates)} 个车牌号")
        except tk.TclError as exc:
            messagebox.showerror("复制失败", str(exc))

    def export_results(self) -> None:
        if not self.current_summary:
            messagebox.showwarning("提示", "当前没有可导出的识别结果")
            return
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = self.media_path.stem if self.media_path else "plate"
            path = self.output_dir / f"{stem}_plates_{stamp}.csv"
            index = 2
            while path.exists():
                path = self.output_dir / f"{stem}_plates_{stamp}_{index}.csv"
                index += 1
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "源文件",
                        "输出文件",
                        "车牌号",
                        "车牌颜色",
                        "车牌类型",
                        "识别置信度",
                        "检测置信度",
                        "帧数",
                    ]
                )
                for row in self.current_summary:
                    writer.writerow(
                        [
                            str(self.media_path or ""),
                            str(self.last_output_path or ""),
                            row.get("plate_no", ""),
                            row.get("plate_color", ""),
                            "双层" if row.get("plate_type") else "单层",
                            f"{float(row.get('rec_conf', 0.0)):.4f}",
                            f"{float(row.get('detect_conf', 0.0)):.4f}",
                            row.get("count", 1),
                        ]
                    )
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self.status.set(f"CSV 已导出：{path.name}")
        messagebox.showinfo("导出完成", f"识别结果已导出到：\n{path}")

    # ----------------------------------------------------------------- preview
    def _show_preview(self, image) -> None:
        if image is None:
            return
        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.preview_image = Image.fromarray(rgb)
        except (cv2.error, ValueError):
            LOGGER.warning("无法把图像转换为预览", exc_info=True)
            return
        self.preview_label.configure(text="")
        self._resize_preview()

    def _resize_preview(self, _event=None) -> None:
        if self.preview_image is None:
            return
        width = max(self.preview_label.winfo_width() - 8, 1)
        height = max(self.preview_label.winfo_height() - 8, 1)
        if width < 20 or height < 20:
            return
        image = self.preview_image.copy()
        scale = min(width / image.width, height / image.height, 1.0)
        if scale < 1.0:
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        self.preview_photo = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self.preview_photo, text="")

    # ------------------------------------------------------------- open actions
    def open_output(self) -> None:
        if self.last_output_path is None or not self.last_output_path.is_file():
            messagebox.showwarning("提示", "当前没有可打开的输出文件")
            return
        self._open_path(self.last_output_path)

    def open_output_folder(self) -> None:
        if not self.output_dir.is_dir():
            messagebox.showwarning("提示", "结果文件夹尚未创建")
            return
        self._open_path(self.output_dir)

    @staticmethod
    def _open_path(path: Path) -> None:
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("打开失败", str(exc))

    # ------------------------------------------------------------------ buttons
    def _refresh_buttons(self) -> None:
        has_file = self.media_path is not None and self.media_path.is_file()
        running = self.running
        self.select_button.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.start_button.configure(
            state=tk.NORMAL if (has_file and not running) else tk.DISABLED
        )
        self.cancel_button.configure(
            state=tk.NORMAL
            if (running and self.current_kind == "video")
            else tk.DISABLED
        )
        self.open_button.configure(
            state=tk.NORMAL
            if (
                not running
                and self.last_output_path is not None
                and self.last_output_path.is_file()
            )
            else tk.DISABLED
        )
        self.open_folder_button.configure(
            state=tk.NORMAL if (not running and self.output_dir.is_dir()) else tk.DISABLED
        )
        has_results = bool(self.current_summary)
        self.copy_button.configure(
            state=tk.NORMAL if (not running and has_results) else tk.DISABLED
        )
        self.export_button.configure(
            state=tk.NORMAL if (not running and has_results) else tk.DISABLED
        )
        check_state = tk.DISABLED if running else tk.NORMAL
        for check in (self.color_check, self.fast_check, self.smooth_check):
            check.configure(state=check_state)

    # -------------------------------------------------------------------- close
    def _on_close(self) -> None:
        if self.running:
            if not messagebox.askyesno(
                "确认退出", "识别任务仍在运行，确定要停止并退出吗？"
            ):
                return
            self.cancel_event.set()
            self._close_deadline = time.monotonic() + 6.0
            self.root.after(100, self._destroy_when_idle)
            return
        self.root.destroy()

    def _destroy_when_idle(self) -> None:
        if (
            self.running
            and self.worker_thread is not None
            and self.worker_thread.is_alive()
            and time.monotonic() < self._close_deadline
        ):
            self.root.after(100, self._destroy_when_idle)
            return
        self.root.destroy()


def _report_callback_exception(exc_type, exc_value, exc_tb) -> None:
    LOGGER.error("界面回调异常", exc_info=(exc_type, exc_value, exc_tb))
    try:
        messagebox.showerror("程序错误", f"{exc_type.__name__}: {exc_value}")
    except Exception:
        pass


def main() -> None:
    _set_windows_app_identity()
    _setup_logging()
    root = tk.Tk()
    root.report_callback_exception = _report_callback_exception
    PlateRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
