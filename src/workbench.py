"""Tkinter Workbench for the Phase 1 experiment flow."""

import queue
import random
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from experiment_controller import ExperimentController
from models import AgentResponse, ExecutionEvent, ObserverData, Stimulus


BG = "#071a33"
BG_LIGHT = "#0d2c50"
PANEL = "#eaf4ff"
PANEL_ALT = "#f6fbff"
PANEL_BLUE = "#d9edff"
INK = "#102d4c"
MUTED = "#496884"
EDGE = "#42c9ff"
CYAN = "#15bce8"
BLUE = "#1679e8"
GREEN = "#15966d"
ERROR = "#bd3e5b"

STEPS = ("刺激受付", "Purpose選択", "Agent生成", "Agent応答", "完了")
STATE_LABELS = {
    "受付": "受付",
    "処理中": "実行中",
    "完了": "完了",
    "失敗": "失敗",
}
STAGE_LABELS = {
    "受付": "刺激受付",
    "Stimulus": "刺激受付",
    "Purpose": "Purpose選択",
    "Agent": "Agent生成",
    "Agent応答": "Agent応答",
    "完了": "完了",
    "Purpose Catalog": "Purpose準備",
}


class Workbench:
    def __init__(self, controller: ExperimentController, startup_error: str | None = None):
        self.controller = controller
        self.startup_error = startup_error
        self.root = tk.Tk()
        self.root.title("Toto2 Workbench")
        self.root.geometry("1320x900")
        self.root.minsize(1080, 720)
        self.root.configure(background=BG)
        asset_dir = Path(__file__).resolve().parent.parent / "assets"
        self._agent_images = {
            "green": tk.PhotoImage(file=str(asset_dir / "agent_green.png"), master=self.root).subsample(6, 6),
            "blue": tk.PhotoImage(file=str(asset_dir / "agent_blue.png"), master=self.root).subsample(6, 6),
            "purple": tk.PhotoImage(file=str(asset_dir / "agent_purple.png"), master=self.root).subsample(6, 6),
        }
        self._observer_background = tk.PhotoImage(
            file=str(asset_dir / "observer_background.png"), master=self.root
        ).subsample(2, 2)
        self._worker: threading.Thread | None = None
        self._closing = False
        self._agent_assets: dict[str, str] = {}
        self._current_submission = ""
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._request_close)
        self.root.after(100, self._poll_display_queue)

        if startup_error:
            self.execute_button.configure(state=tk.DISABLED)
            self.status_var.set("準備失敗")
            self.stage_var.set(STAGE_LABELS["Purpose Catalog"])
            self.message_var.set("Purpose定義の読み込み・登録に失敗しました")
            self.error_var.set(startup_error)
            self._draw_progress(None)

    def _make_panel(self, parent: tk.Misc, title: str, subtitle: str | None = None):
        outer = tk.Frame(parent, background=EDGE, padx=1, pady=1)
        surface = tk.Frame(outer, background=PANEL)
        surface.pack(fill=tk.BOTH, expand=True)
        heading = tk.Frame(surface, background=PANEL_BLUE, padx=14, pady=9)
        heading.pack(fill=tk.X)
        icon = tk.Canvas(heading, width=26, height=22, background=PANEL_BLUE,
                         highlightthickness=0, borderwidth=0)
        icon.pack(side=tk.LEFT, padx=(0, 8))
        self._draw_panel_icon(icon, title)
        tk.Label(heading, text=title, background=PANEL_BLUE, foreground=INK,
                 font=("Yu Gothic UI", 11, "bold")).pack(side=tk.LEFT)
        if subtitle:
            tk.Label(heading, text=subtitle, background=PANEL_BLUE, foreground=MUTED,
                     font=("Yu Gothic UI", 9)).pack(side=tk.RIGHT)
        body = tk.Frame(surface, background=PANEL, padx=12, pady=11)
        body.pack(fill=tk.BOTH, expand=True)
        return outer, body

    @staticmethod
    def _draw_panel_icon(canvas: tk.Canvas, title: str) -> None:
        if title == "Conversation":
            canvas.create_oval(2, 1, 23, 17, fill=BLUE, outline=BLUE)
            canvas.create_polygon(5, 14, 4, 21, 11, 16, fill=BLUE, outline=BLUE)
            for x in (8, 13, 18):
                canvas.create_oval(x - 1.2, 8, x + 1.2, 10.5, fill="white", outline="")
        elif title == "Execution Status":
            canvas.create_line(1, 12, 6, 12, 9, 4, 13, 18, 17, 7, 20, 12, 25, 12,
                               fill=BLUE, width=3, capstyle=tk.ROUND, joinstyle=tk.ROUND)
        elif title == "Agent Observer":
            canvas.create_polygon(1, 11, 6, 4, 13, 2, 20, 4, 25, 11, 20, 18,
                                  13, 20, 6, 18, smooth=True,
                                  fill=CYAN, outline=BLUE, width=1)
            canvas.create_oval(9, 6, 17, 14, fill="#f3fbff", outline="")
            canvas.create_oval(11, 8, 15, 12, fill=BLUE, outline="")
        elif title == "Result View":
            canvas.create_line(2, 20, 24, 20, fill=BLUE, width=1)
            for x, top in ((5, 12), (11, 7), (17, 2)):
                canvas.create_rectangle(x, top, x + 4, 19, fill=CYAN, outline=BLUE, width=1)

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(
            "Toto.Treeview", background=PANEL_ALT, fieldbackground=PANEL_ALT,
            foreground=INK, rowheight=23, borderwidth=0,
            font=("Yu Gothic UI", 9),
        )
        style.configure(
            "Toto.Treeview.Heading", background="#c6e3ff", foreground=INK,
            relief="flat", padding=(7, 7), font=("Yu Gothic UI", 9, "bold"),
        )
        style.map("Toto.Treeview", background=[("selected", "#b9e6ff")],
                  foreground=[("selected", INK)])
        style.map("Toto.Treeview.Heading", background=[("active", "#b4dcff")])

        page = tk.Frame(self.root, background=BG, padx=16, pady=12)
        page.pack(fill=tk.BOTH, expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=3, minsize=405)
        page.rowconfigure(2, weight=2, minsize=220)

        masthead = tk.Frame(page, background=BG_LIGHT, height=52, padx=14)
        masthead.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        masthead.grid_propagate(False)
        brand = tk.Frame(masthead, background=BG_LIGHT)
        brand.pack(side=tk.LEFT, pady=7)
        mark = tk.Canvas(brand, width=34, height=32, background=BG_LIGHT,
                         highlightthickness=0, borderwidth=0)
        mark.pack(side=tk.LEFT, padx=(0, 7))
        mark.create_line(17, 28, 17, 15, fill="#d4f5a2", width=3, capstyle=tk.ROUND)
        mark.create_polygon(16, 16, 4, 12, 3, 3, 13, 6, 18, 13,
                            smooth=True, fill="#9be35c", outline="#c9f79b", width=1)
        mark.create_polygon(18, 15, 19, 7, 28, 2, 30, 11, 22, 16,
                            smooth=True, fill="#68cf54", outline="#b6f089", width=1)
        tk.Label(brand, text="Toto2 Workbench", background=BG_LIGHT, foreground="#f2fbff",
                 font=("Yu Gothic UI", 17, "bold")).pack(side=tk.LEFT)
        tk.Label(masthead, text="PHASE 1  ·  AGENT OBSERVATION LAB", background=BG_LIGHT,
                 foreground="#88d7ff", font=("Yu Gothic UI", 9, "bold")).pack(side=tk.RIGHT, pady=13)

        upper = tk.Frame(page, background=BG, highlightthickness=0)
        upper.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        upper.columnconfigure(0, weight=4, uniform="upper")
        upper.columnconfigure(1, weight=6, uniform="upper")
        upper.rowconfigure(0, weight=1)

        conversation_panel, conversation = self._make_panel(
            upper, "Conversation", "刺激入力と今回の結果"
        )
        conversation_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        conversation.columnconfigure(0, weight=1)
        conversation.rowconfigure(1, weight=1)
        tk.Label(conversation, text="刺激を入力してください", background=PANEL,
                 foreground=MUTED, font=("Yu Gothic UI", 9)).grid(row=0, column=0, sticky="w", pady=(0, 5))
        entry_shell = tk.Frame(conversation, background=EDGE, padx=1, pady=1)
        entry_shell.grid(row=1, column=0, sticky="nsew")
        self.input_text = tk.Text(
            entry_shell, height=7, wrap=tk.WORD, undo=True,
            background=PANEL_ALT, foreground=INK, insertbackground=BLUE,
            selectbackground="#9ad9ff", relief=tk.FLAT, borderwidth=0,
            padx=11, pady=10, font=("Yu Gothic UI", 11),
        )
        self.input_text.pack(fill=tk.BOTH, expand=True)
        action_row = tk.Frame(conversation, background=PANEL)
        action_row.grid(row=2, column=0, sticky="ew", pady=(10, 10))
        self.execute_button = tk.Button(
            action_row, text="▶  実行", command=self._submit,
            background=BLUE, activebackground="#39aaff", foreground="white",
            activeforeground="white", disabledforeground="#9bb0c4",
            relief=tk.FLAT, borderwidth=0, highlightthickness=2,
            highlightbackground="#62d8ff", highlightcolor="#9beaff",
            padx=23, pady=9,
            font=("Yu Gothic UI", 10, "bold"), cursor="hand2",
        )
        self.execute_button.pack(side=tk.LEFT)
        tk.Label(action_row, text="入力は原文のまま処理します", background=PANEL,
                 foreground=MUTED, font=("Yu Gothic UI", 8)).pack(side=tk.LEFT, padx=10)

        summary_shell = tk.Frame(conversation, background="#b7dfff", padx=1, pady=1)
        summary_shell.grid(row=3, column=0, sticky="ew")
        summary = tk.Frame(summary_shell, background=PANEL_ALT, padx=11, pady=8)
        summary.pack(fill=tk.X)
        tk.Label(summary, text="今回の実行結果", background=PANEL_ALT, foreground=INK,
                 font=("Yu Gothic UI", 10, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.summary_status_var = tk.StringVar(value="実行結果はまだありません")
        self.summary_stimulus_var = tk.StringVar(value="Stimulus ID: —")
        self.summary_purposes_var = tk.StringVar(value="選択Purpose: —")
        self.summary_agents_var = tk.StringVar(value="生成Agent数: —")
        self.summary_content_var = tk.StringVar(value="")
        for row, variable in enumerate((self.summary_status_var, self.summary_stimulus_var,
                                        self.summary_purposes_var, self.summary_agents_var,
                                        self.summary_content_var), start=1):
            tk.Label(summary, textvariable=variable, background=PANEL_ALT, foreground=INK,
                     anchor="w", justify=tk.LEFT, wraplength=470,
                     font=("Yu Gothic UI", 9)).grid(row=row, column=0, sticky="ew", pady=1)
        summary.columnconfigure(0, weight=1)

        right = tk.Frame(upper, background=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        status_panel, status = self._make_panel(right, "Execution Status", "実行状況")
        status_panel.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        status.columnconfigure(0, weight=1)
        self.progress_canvas = tk.Canvas(status, height=80, background=PANEL,
                                         highlightthickness=0, borderwidth=0)
        self.progress_canvas.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        info = tk.Frame(status, background=PANEL)
        info.grid(row=1, column=0, sticky="ew")
        for col in (1, 3):
            info.columnconfigure(col, weight=1)
        self.run_var = tk.StringVar(value="—")
        self.status_var = tk.StringVar(value="待機")
        self.stage_var = tk.StringVar(value="—")
        self.message_var = tk.StringVar(value="Purpose定義の準備を待機")
        self.error_var = tk.StringVar(value="")
        self.status_chip = tk.Label(info, textvariable=self.status_var, background="#d6f6eb",
                                    foreground=GREEN, padx=10, pady=4,
                                    font=("Yu Gothic UI", 9, "bold"))
        self.status_chip.grid(row=0, column=0, sticky="w", padx=(0, 9))
        tk.Label(info, text="実行ID", background=PANEL, foreground=MUTED,
                 font=("Yu Gothic UI", 8, "bold")).grid(row=0, column=1, sticky="w")
        tk.Label(info, textvariable=self.run_var, background=PANEL, foreground=INK,
                 font=("Yu Gothic UI", 9, "bold")).grid(row=0, column=2, sticky="w", padx=(4, 16))
        tk.Label(info, text="処理段階", background=PANEL, foreground=MUTED,
                 font=("Yu Gothic UI", 8, "bold")).grid(row=0, column=3, sticky="w")
        tk.Label(info, textvariable=self.stage_var, background=PANEL, foreground=INK,
                 font=("Yu Gothic UI", 9)).grid(row=0, column=4, sticky="w", padx=(4, 0))
        tk.Label(info, text="状態メッセージ", background=PANEL, foreground=MUTED,
                 font=("Yu Gothic UI", 8, "bold")).grid(row=1, column=0, sticky="nw", pady=(6, 0))
        tk.Label(info, textvariable=self.message_var, background=PANEL, foreground=INK,
                 anchor="w", justify=tk.LEFT, wraplength=650,
                 font=("Yu Gothic UI", 9)).grid(row=1, column=1, columnspan=4, sticky="ew", pady=(6, 0))
        tk.Label(info, text="エラー情報", background=PANEL, foreground=MUTED,
                 font=("Yu Gothic UI", 8, "bold")).grid(row=2, column=0, sticky="nw", pady=(4, 0))
        tk.Label(info, textvariable=self.error_var, background=PANEL, foreground=ERROR,
                 anchor="w", justify=tk.LEFT, wraplength=650,
                 font=("Yu Gothic UI", 9)).grid(row=2, column=1, columnspan=4, sticky="ew", pady=(4, 0))

        observer_panel, observer = self._make_panel(
            right, "Agent Observer", "静的表示 · 個体色は識別用"
        )
        observer_panel.grid(row=1, column=0, sticky="nsew")
        observer.columnconfigure(0, weight=1)
        observer.rowconfigure(0, weight=1)
        self.agent_canvas = tk.Canvas(observer, background="#082b4d", highlightthickness=0,
                                      borderwidth=0, height=260)
        self.agent_canvas.grid(row=0, column=0, sticky="nsew")
        self.agent_summary = tk.StringVar(value="Agentはまだ生成されていません")
        tk.Label(observer, textvariable=self.agent_summary, background=PANEL,
                 foreground=MUTED, anchor="w", font=("Yu Gothic UI", 8)).grid(
                     row=1, column=0, sticky="ew", pady=(5, 0))
        self.agent_canvas.bind("<Configure>", lambda _event: self._redraw_agents())
        self._last_data: ObserverData | None = None
        self._last_event: ExecutionEvent | None = None
        self.progress_canvas.bind("<Configure>", lambda _event: self._draw_progress(self._last_event))
        self._draw_progress(None)
        self._draw_ecosystem_background()

        result_panel, results = self._make_panel(page, "Result View", "直近の実行結果")
        result_panel.grid(row=2, column=0, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(1, weight=1)
        metrics = tk.Frame(results, background=PANEL)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for column in range(3):
            metrics.columnconfigure(column, weight=1, uniform="metric")
        self.stimulus_var = tk.StringVar(value="Stimulus ID  ·  —")
        self.purposes_var = tk.StringVar(value="選択Purpose ID  ·  —")
        self.count_var = tk.StringVar(value="生成Agent数  ·  —")
        for column, variable in enumerate((self.stimulus_var, self.purposes_var, self.count_var)):
            card = tk.Frame(metrics, background=PANEL_BLUE, padx=10, pady=8,
                            highlightbackground="#c3e2ff", highlightthickness=1)
            card.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 5, 5))
            tk.Label(card, textvariable=variable, background=PANEL_BLUE, foreground=INK,
                     anchor="w", font=("Yu Gothic UI", 9, "bold")).pack(fill=tk.X)
        columns = ("agent_id", "purpose_id", "state", "created_at")
        self.agent_table = ttk.Treeview(results, columns=columns, show="headings",
                                        height=4, style="Toto.Treeview")
        for key, title, width in (("agent_id", "Agent ID", 110), ("purpose_id", "Purpose ID", 130),
                                  ("state", "状態", 120), ("created_at", "生成日時", 230)):
            self.agent_table.heading(key, text=title)
            self.agent_table.column(key, width=width, minwidth=76,
                                    anchor=tk.W if key == "created_at" else tk.CENTER,
                                    stretch=(key == "created_at"))
        self.agent_table.grid(row=1, column=0, sticky="nsew")

    def _draw_progress(self, event: ExecutionEvent | None) -> None:
        canvas = self.progress_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 520)
        height = max(canvas.winfo_height(), 80)
        left, right = 28, width - 28
        centers = [left + (right - left) * index / (len(STEPS) - 1)
                   for index in range(len(STEPS))]
        current = -1
        failed_at = -1
        complete = False
        if event:
            if event.status == "完了":
                complete = True
                current = len(STEPS) - 1
            elif event.status == "失敗":
                failed_at = {
                    "受付": 0, "Stimulus": 0, "Purpose": 1, "Agent": 2, "Agent応答": 3
                }.get(event.stage, 0)
                current = failed_at
            elif event.status == "受付":
                current = 0
            elif event.status == "処理中":
                current = {"Stimulus": 0, "Purpose": 1, "Agent": 2, "Agent応答": 3}.get(event.stage, 0)

        node_y = 25
        for index in range(len(STEPS) - 1):
            passed = complete or index < current
            color = CYAN if passed else "#b7d1e8"
            canvas.create_line(centers[index], node_y, centers[index + 1], node_y,
                               fill=color, width=4, capstyle=tk.ROUND)
        for index, label in enumerate(STEPS):
            passed = complete or index < current
            is_current = index == current and not complete
            is_failed = index == failed_at
            if is_failed:
                fill, outline, text_color = "#fff0f2", ERROR, ERROR
                symbol = "!"
            elif passed:
                fill, outline, text_color = "#d3f6ee", GREEN, GREEN
                symbol = "✓"
            elif is_current:
                active_color = ERROR if event and event.status == "失敗" else BLUE
                fill, outline, text_color = "#e1f3ff", active_color, active_color
                symbol = "●"
            else:
                fill, outline, text_color = PANEL_ALT, "#a8c4dd", MUTED
                symbol = str(index + 1)
            canvas.create_oval(centers[index] - 13, node_y - 13,
                               centers[index] + 13, node_y + 13,
                               fill=fill, outline=outline, width=2)
            canvas.create_text(centers[index], node_y, text=symbol, fill=text_color,
                               font=("Yu Gothic UI", 9, "bold"))
            canvas.create_text(centers[index], 59, text=label, fill=INK if passed or is_current else MUTED,
                               font=("Yu Gothic UI", 8, "bold" if passed or is_current else "normal"))

    def _draw_ecosystem_background(self) -> None:
        canvas = self.agent_canvas
        canvas.delete("ecosystem")
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 240)
        # The supplied still background is deliberately shown without animation.
        canvas.create_image(width / 2, height, image=self._observer_background,
                            anchor=tk.S, tags="ecosystem")

    def _ensure_agent_assets(self, agents) -> None:
        asset_names = list(self._agent_images)
        random.shuffle(asset_names)
        used = set(self._agent_assets.values())
        for agent in agents:
            if agent.display_id in self._agent_assets:
                continue
            available = [name for name in asset_names if name not in used]
            asset_name = available[0] if available else random.choice(asset_names)
            self._agent_assets[agent.display_id] = asset_name
            used.add(asset_name)

    @staticmethod
    def _format_conversation(stimulus: Stimulus, agent_response: AgentResponse | None) -> str:
        if agent_response is None:
            return f"今回の刺激: {stimulus.content}"
        return (
            f"ユーザー：\n「{stimulus.content}」\n\n"
            f"Agent：\n「{agent_response.text}」"
        )

    def _redraw_agents(self) -> None:
        data = getattr(self, "_last_data", None)
        if data is None or not data.agents:
            self._draw_ecosystem_background()
            return
        self._draw_agents(data)

    def _draw_agents(self, data: ObserverData) -> None:
        canvas = self.agent_canvas
        self._draw_ecosystem_background()
        canvas.delete("agent")
        if not data.agents:
            self.agent_summary.set("Agentはまだ生成されていません")
            return
        self._ensure_agent_assets(data.agents)
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 120)
        center_y = height * .39
        spacing = width / (len(data.agents) + 1)
        for index, agent in enumerate(data.agents):
            x = spacing * (index + 1)
            asset_name = self._agent_assets[agent.display_id]
            canvas.create_image(x, center_y, image=self._agent_images[asset_name],
                                anchor=tk.CENTER, tags="agent")
            label_y = min(height - 18, center_y + 78)
            label_text = f"{agent.display_id}   ·   {agent.purpose_id}"
            canvas.create_rectangle(x - 82, label_y - 13, x + 82, label_y + 13,
                                   fill="#0d3455", outline="#72dfff", width=1, tags="agent")
            canvas.create_text(x, label_y, text=label_text, fill="#effaff",
                               font=("Yu Gothic UI", 9, "bold"), tags="agent")
        self.agent_summary.set(f"{len(data.agents)}体を静的に表示（色は個体識別用）")

    def _submit(self) -> None:
        content = self.input_text.get("1.0", "end-1c")
        if not content.strip():
            self.summary_status_var.set("空文字・空白のみの刺激は実行できません")
            self.summary_stimulus_var.set("Stimulus ID: —")
            self.summary_purposes_var.set("選択Purpose: —")
            self.summary_agents_var.set("生成Agent数: —")
            self.summary_content_var.set("")
            return
        if self._worker and self._worker.is_alive():
            return
        self._current_submission = content
        self.execute_button.configure(state=tk.DISABLED)
        self.error_var.set("")
        self.summary_status_var.set("処理中")
        self.summary_stimulus_var.set("Stimulus ID: 処理中")
        self.summary_purposes_var.set("選択Purpose: 処理中")
        self.summary_agents_var.set("生成Agent数: 処理中")
        self.summary_content_var.set(f"今回の刺激: {content}")
        self._worker = threading.Thread(
            target=self.controller.run_experiment, args=(content,),
            name="Toto2ExperimentWorker", daemon=False,
        )
        self._worker.start()

    def _poll_display_queue(self) -> None:
        try:
            while True:
                data = self.controller.display_queue.get_nowait()
                self._apply_display_data(data)
        except queue.Empty:
            pass
        if self._closing:
            if self._worker and self._worker.is_alive():
                self.root.after(100, self._poll_display_queue)
                return
            self.root.destroy()
            return
        self.root.after(100, self._poll_display_queue)

    def _apply_display_data(self, data: ObserverData) -> None:
        self._last_data = data
        event = data.event
        self._last_event = event
        self.run_var.set(event.run_id)
        display_status = STATE_LABELS.get(event.status, event.status)
        self.status_var.set(display_status)
        self.stage_var.set(STAGE_LABELS.get(event.stage, event.stage))
        self.message_var.set(event.message)
        self.error_var.set(event.error_info or "")
        chip_colors = {
            "受付": ("#dff2ff", BLUE),
            "処理中": ("#dff2ff", BLUE),
            "完了": ("#d6f6eb", GREEN),
            "失敗": ("#ffe5e9", ERROR),
        }
        chip_bg, chip_fg = chip_colors.get(event.status, ("#e5edf5", MUTED))
        self.status_chip.configure(background=chip_bg, foreground=chip_fg)
        self._draw_progress(event)

        if event.status == "受付":
            self.summary_status_var.set("刺激を受け付けました")
            self.summary_stimulus_var.set("Stimulus ID: —")
            self.summary_purposes_var.set("選択Purpose: —")
            self.summary_agents_var.set("生成Agent数: —")
            self.summary_content_var.set(f"今回の刺激: {self._current_submission}")
            for item in self.agent_table.get_children():
                self.agent_table.delete(item)
            self._draw_agents(ObserverData(event))
        elif event.status == "処理中":
            self.summary_status_var.set(event.message)
            if event.stimulus_id:
                self.summary_stimulus_var.set(f"Stimulus ID: {event.stimulus_id}")
            self.summary_content_var.set(f"今回の刺激: {self._current_submission}")
        elif event.status in ("完了", "失敗"):
            self.summary_status_var.set(event.message)
            stimulus = data.stimulus
            self.summary_stimulus_var.set(
                f"Stimulus ID: {stimulus.display_id if stimulus else (event.stimulus_id or '—')}"
            )
            purpose_ids = data.purpose_ids
            self.summary_purposes_var.set(
                "選択Purpose: " + (" / ".join(purpose_ids) if purpose_ids else "—")
            )
            self.summary_agents_var.set(f"生成Agent数: {len(data.agents)}")
            if stimulus:
                self.summary_content_var.set(self._format_conversation(stimulus, data.agent_response))
            else:
                self.summary_content_var.set(f"今回の刺激: {self._current_submission}")
            self.stimulus_var.set(f"Stimulus ID  ·  {stimulus.display_id if stimulus else (event.stimulus_id or '—')}")
            self.purposes_var.set("選択Purpose ID  ·  " + (" / ".join(purpose_ids) if purpose_ids else "—"))
            self.count_var.set(f"生成Agent数  ·  {len(data.agents)}")
            for item in self.agent_table.get_children():
                self.agent_table.delete(item)
            for agent in data.agents:
                state_label = "活動中" if agent.state == "active" else agent.state
                self.agent_table.insert(
                    "", tk.END,
                    values=(agent.display_id, agent.purpose_id, state_label, agent.created_at),
                )
            self._draw_agents(data)
            if not self._closing:
                self.execute_button.configure(state=tk.NORMAL)

    def _request_close(self) -> None:
        if self._worker and self._worker.is_alive():
            self._closing = True
            self.execute_button.configure(state=tk.DISABLED)
            self.message_var.set("処理の完了を待って終了します")
            return
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
