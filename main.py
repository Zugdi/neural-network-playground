import math
import random
import tkinter as tk
from tkinter import ttk, messagebox


# Neural Network Playground 2.0
# Pure Python + Tkinter. No external packages required.


DATASETS = {
    "XOR": [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)],
    "AND": [([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)],
    "OR":  [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 1)],
    "NAND": [([0, 0], 1), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)],
}


def sigmoid(x):
    x = max(-40.0, min(40.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class NeuralNetwork:
    """A 2-input, one-hidden-layer, 1-output neural network."""

    def __init__(self, hidden=4, learning_rate=0.5, seed=7):
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        # Xavier-like small random initialization.
        scale = math.sqrt(2.0 / (2 + self.hidden))
        self.w1 = [[self.rng.uniform(-scale, scale) for _ in range(2)]
                   for _ in range(self.hidden)]
        self.b1 = [0.0 for _ in range(self.hidden)]
        self.w2 = [self.rng.uniform(-scale, scale) for _ in range(self.hidden)]
        self.b2 = 0.0
        self.epochs = 0
        self.loss = None

    def forward(self, inputs):
        hidden_values = [
            math.tanh(self.w1[i][0] * inputs[0] +
                      self.w1[i][1] * inputs[1] + self.b1[i])
            for i in range(self.hidden)
        ]
        output = sigmoid(sum(self.w2[i] * hidden_values[i]
                             for i in range(self.hidden)) + self.b2)
        return hidden_values, output

    def predict(self, inputs):
        return self.forward(inputs)[1]

    def train_one(self, inputs, target):
        hidden_values, output = self.forward(inputs)
        output_delta = (output - target) * output * (1.0 - output)
        old_w2 = self.w2[:]

        for i in range(self.hidden):
            self.w2[i] -= self.learning_rate * output_delta * hidden_values[i]
        self.b2 -= self.learning_rate * output_delta

        for i in range(self.hidden):
            hidden_delta = ((1.0 - hidden_values[i] ** 2) *
                            old_w2[i] * output_delta)
            self.w1[i][0] -= self.learning_rate * hidden_delta * inputs[0]
            self.w1[i][1] -= self.learning_rate * hidden_delta * inputs[1]
            self.b1[i] -= self.learning_rate * hidden_delta

        return (output - target) ** 2

    def train_epoch(self, data):
        shuffled = data[:]
        self.rng.shuffle(shuffled)
        total = sum(self.train_one(x, y) for x, y in shuffled)
        self.epochs += 1
        self.loss = total / len(data)
        return self.loss


class Playground:
    BG = "#0c1220"
    PANEL = "#151f30"
    PANEL2 = "#101a29"
    TEXT = "#edf3fc"
    MUTED = "#91a2ba"
    BLUE = "#54b8ff"
    GREEN = "#35d39a"
    RED = "#ff6b78"
    PURPLE = "#a78bfa"
    GRID = "#29364a"

    def __init__(self, root):
        self.root = root
        root.title("Neural Network Playground 2.0 | Python-France")
        root.geometry("1240x900")
        root.minsize(1000, 760)
        root.configure(bg=self.BG)

        self.dataset_name = tk.StringVar(value="XOR")
        self.hidden_var = tk.IntVar(value=4)
        self.lr_var = tk.DoubleVar(value=0.5)
        self.speed_var = tk.IntVar(value=20)
        self.input1_var = tk.DoubleVar(value=0)
        self.input2_var = tk.DoubleVar(value=1)
        self.status_var = tk.StringVar(value="Ready. Choose settings and press Train.")
        self.epoch_var = tk.StringVar(value="0")
        self.loss_var = tk.StringVar(value="—")
        self.accuracy_var = tk.StringVar(value="—")
        self.prediction_var = tk.StringVar(value="—")
        self.running = False
        self.after_id = None
        self.loss_history = []
        self.network = NeuralNetwork(4, 0.5)
        self.data = DATASETS["XOR"]

        self._configure_style()
        self._build_ui()
        self._refresh_all()

    def _configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(10, 7))
        style.configure("TCombobox", padding=5)
        style.configure("Horizontal.TScale", background=self.PANEL)
        style.configure("TLabel", background=self.PANEL, foreground=self.TEXT)
        style.configure("TLabelframe", background=self.PANEL, foreground=self.TEXT)
        style.configure("TLabelframe.Label", background=self.PANEL,
                        foreground=self.TEXT, font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        header = tk.Frame(self.root, bg=self.BG)
        header.pack(fill="x", padx=22, pady=(16, 8))
        tk.Label(header, text="NEURAL NETWORK PLAYGROUND",
                 bg=self.BG, fg=self.BLUE,
                 font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(header, text="Build it • Train it • Understand it",
                 bg=self.BG, fg=self.MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        controls = tk.Frame(self.root, bg=self.PANEL, padx=14, pady=12)
        controls.pack(fill="x", padx=22, pady=8)

        top = tk.Frame(controls, bg=self.PANEL)
        top.pack(fill="x")
        self._label(top, "DATASET").pack(side="left")
        dataset = ttk.Combobox(top, textvariable=self.dataset_name,
                               values=list(DATASETS.keys()), width=9,
                               state="readonly")
        dataset.pack(side="left", padx=(8, 18))
        dataset.bind("<<ComboboxSelected>>", self._dataset_changed)

        self._label(top, "HIDDEN NEURONS").pack(side="left")
        self.hidden_value = tk.Label(top, text="4", bg=self.PANEL,
                                     fg=self.BLUE, font=("Segoe UI", 10, "bold"))
        self.hidden_value.pack(side="left", padx=(6, 3))
        hidden = tk.Scale(top, from_=2, to=8, orient="horizontal",
                          variable=self.hidden_var, showvalue=False,
                          length=125, bg=self.PANEL, fg=self.TEXT,
                          troughcolor=self.GRID, highlightthickness=0,
                          command=self._hidden_changed)
        hidden.pack(side="left", padx=(0, 18))

        self._label(top, "LEARNING RATE").pack(side="left")
        self.lr_value = tk.Label(top, text="0.50", bg=self.PANEL,
                                 fg=self.BLUE, font=("Segoe UI", 10, "bold"))
        self.lr_value.pack(side="left", padx=(6, 3))
        lr = tk.Scale(top, from_=0.05, to=1.0, resolution=0.05,
                      orient="horizontal", variable=self.lr_var,
                      showvalue=False, length=135, bg=self.PANEL,
                      fg=self.TEXT, troughcolor=self.GRID,
                      highlightthickness=0, command=self._lr_changed)
        lr.pack(side="left", padx=(0, 18))

        self._label(top, "SPEED").pack(side="left")
        speed = ttk.Combobox(top, textvariable=self.speed_var,
                             values=[1, 5, 10, 20, 50, 100],
                             width=5, state="readonly")
        speed.pack(side="left", padx=(8, 0))

        buttons = tk.Frame(controls, bg=self.PANEL)
        buttons.pack(fill="x", pady=(12, 0))
        self.train_button = ttk.Button(buttons, text="▶  Train", command=self.start)
        self.train_button.pack(side="left", padx=(0, 7))
        self.pause_button = ttk.Button(buttons, text="Ⅱ  Pause",
                                       command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=(0, 7))
        ttk.Button(buttons, text="＋  Train 1 Epoch",
                   command=self.train_one_epoch).pack(side="left", padx=(0, 7))
        ttk.Button(buttons, text="↻  Reset",
                   command=self.reset).pack(side="left", padx=(0, 14))
        tk.Label(buttons, textvariable=self.status_var, bg=self.PANEL,
                 fg=self.MUTED, font=("Segoe UI", 9)).pack(side="left")

        metrics = tk.Frame(self.root, bg=self.BG)
        metrics.pack(fill="x", padx=22, pady=5)
        self._metric(metrics, "EPOCH", self.epoch_var)
        self._metric(metrics, "LOSS", self.loss_var)
        self._metric(metrics, "ACCURACY", self.accuracy_var)
        self._metric(metrics, "SELECTED PREDICTION", self.prediction_var, wide=True)

        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=22, pady=8)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=self.PANEL, padx=12, pady=10)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        right = tk.Frame(body, bg=self.PANEL, padx=12, pady=10)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))

        self._section_title(left, "NETWORK ARCHITECTURE")
        self.network_canvas = tk.Canvas(left, bg=self.PANEL2,
                                        height=300, highlightthickness=0)
        self.network_canvas.pack(fill="both", expand=True, pady=(8, 0))
        self._section_title(right, "DECISION MAP")
        self.map_canvas = tk.Canvas(right, bg=self.PANEL2,
                                    height=300, highlightthickness=0)
        self.map_canvas.pack(fill="both", expand=True, pady=(8, 0))

        lower = tk.Frame(self.root, bg=self.BG)
        lower.pack(fill="both", padx=22, pady=(0, 16))
        lower.columnconfigure(0, weight=1)
        lower.columnconfigure(1, weight=1)

        chart_panel = tk.Frame(lower, bg=self.PANEL, padx=12, pady=10)
        chart_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        table_panel = tk.Frame(lower, bg=self.PANEL, padx=12, pady=10)
        table_panel.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        self._section_title(chart_panel, "TRAINING LOSS")
        self.loss_canvas = tk.Canvas(chart_panel, bg=self.PANEL2,
                                     height=180, highlightthickness=0)
        self.loss_canvas.pack(fill="both", expand=True, pady=(8, 0))
        self._section_title(table_panel, "PREDICTIONS")
        self.table = tk.Frame(table_panel, bg=self.PANEL)
        self.table.pack(fill="both", expand=True, pady=(8, 0))

        footer = tk.Frame(self.root, bg=self.BG)
        footer.pack(fill="x", padx=22, pady=(0, 12))
        tk.Label(footer,
                 text="Tip: change the dataset, network size or learning rate, then train again.",
                 bg=self.BG, fg=self.MUTED, font=("Segoe UI", 8)).pack(anchor="w")

    def _label(self, parent, text):
        return tk.Label(parent, text=text, bg=self.PANEL, fg=self.MUTED,
                        font=("Segoe UI", 8, "bold"))

    def _section_title(self, parent, text):
        tk.Label(parent, text=text, bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w")

    def _metric(self, parent, title, variable, wide=False):
        card = tk.Frame(parent, bg=self.PANEL, padx=13, pady=8)
        card.pack(side="left", fill="both", expand=True, padx=(0, 8))
        tk.Label(card, text=title, bg=self.PANEL, fg=self.MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(card, textvariable=variable, bg=self.PANEL, fg=self.TEXT,
                 font=("Segoe UI", 15 if wide else 17, "bold")).pack(anchor="w")

    def _hidden_changed(self, value):
        self.hidden_value.config(text=str(int(float(value))))

    def _lr_changed(self, value):
        self.lr_value.config(text=f"{float(value):.2f}")

    def _dataset_changed(self, _event=None):
        self.pause()
        self.data = DATASETS[self.dataset_name.get()]
        self.reset()

    def _rebuild_network(self):
        self.network = NeuralNetwork(self.hidden_var.get(), self.lr_var.get(),
                                     seed=7 + len(self.dataset_name.get()))
        self.loss_history = []
        self._refresh_all()

    def reset(self):
        self.pause()
        self.network = NeuralNetwork(self.hidden_var.get(), self.lr_var.get(),
                                     seed=7 + len(self.dataset_name.get()))
        self.loss_history = []
        self.status_var.set("Network reset. Ready to train.")
        self._refresh_all()

    def start(self):
        if self.running:
            return
        self.network.learning_rate = self.lr_var.get()
        self.running = True
        self.train_button.config(state="disabled")
        self.pause_button.config(state="normal")
        self.status_var.set("Training in progress...")
        self._training_loop()

    def pause(self):
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if hasattr(self, "train_button"):
            self.train_button.config(state="normal")
            self.pause_button.config(state="disabled")
            if self.network.epochs:
                self.status_var.set("Paused. Press Train to continue.")

    def _training_loop(self):
        if not self.running:
            return
        self.network.learning_rate = self.lr_var.get()
        batch = int(self.speed_var.get())
        for _ in range(batch):
            self.network.train_epoch(self.data)
            self.loss_history.append(self.network.loss)
            if len(self.loss_history) > 500:
                self.loss_history.pop(0)
        self._refresh_all()
        self.after_id = self.root.after(30, self._training_loop)

    def train_one_epoch(self):
        self.pause()
        self.network.learning_rate = self.lr_var.get()
        self.network.train_epoch(self.data)
        self.loss_history.append(self.network.loss)
        if len(self.loss_history) > 500:
            self.loss_history.pop(0)
        self.status_var.set("Trained 1 epoch.")
        self._refresh_all()

    def _refresh_all(self):
        self.epoch_var.set(str(self.network.epochs))
        if self.network.loss is None:
            self.loss_var.set("—")
        else:
            self.loss_var.set(f"{self.network.loss:.5f}")
        correct = sum((self.network.predict(x) >= 0.5) == bool(y)
                      for x, y in self.data)
        self.accuracy_var.set(f"{correct}/{len(self.data)}")
        self._update_prediction()
        self._draw_network()
        self._draw_map()
        self._draw_loss()
        self._draw_table()

    def _update_prediction(self):
        x = [self.input1_var.get(), self.input2_var.get()]
        self.prediction_var.set(f"{self.network.predict(x):.3f}")

    def _draw_network(self):
        c = self.network_canvas
        c.delete("all")
        c.update_idletasks()
        w = max(c.winfo_width(), 360)
        h = max(c.winfo_height(), 280)
        xs = [w * 0.13, w * 0.52, w * 0.88]
        input_ys = [h * 0.38, h * 0.68]
        hidden_n = self.network.hidden
        hidden_ys = [h * (0.12 + 0.76 * (i + 1) / (hidden_n + 1))
                     for i in range(hidden_n)]
        output_y = h * 0.50

        max_weight = max([abs(v) for row in self.network.w1 for v in row] +
                         [abs(v) for v in self.network.w2] + [0.01])
        for i, iy in enumerate(input_ys):
            for j, hy in enumerate(hidden_ys):
                weight = self.network.w1[j][i]
                color = self.GREEN if weight >= 0 else self.RED
                width = 1 + 3 * abs(weight) / max_weight
                c.create_line(xs[0], iy, xs[1], hy, fill=color,
                              width=width, stipple="gray50")
        for j, hy in enumerate(hidden_ys):
            weight = self.network.w2[j]
            color = self.GREEN if weight >= 0 else self.RED
            width = 1 + 3 * abs(weight) / max_weight
            c.create_line(xs[1], hy, xs[2], output_y, fill=color,
                          width=width, stipple="gray50")

        for i, y in enumerate(input_ys):
            self._node(c, xs[0], y, f"x{i+1}", self.BLUE)
        for i, y in enumerate(hidden_ys):
            self._node(c, xs[1], y, f"h{i+1}", self.PURPLE, radius=14)
        self._node(c, xs[2], output_y, "OUT", self.GREEN)
        for x, label in zip(xs, ["INPUT", "HIDDEN", "OUTPUT"]):
            c.create_text(x, h - 10, text=label, fill=self.MUTED,
                          font=("Segoe UI", 8, "bold"))
        c.create_text(8, 8, anchor="nw", text="Green = positive weight   Red = negative weight",
                      fill=self.MUTED, font=("Segoe UI", 7))

    @staticmethod
    def _node(canvas, x, y, label, color, radius=19):
        canvas.create_oval(x-radius, y-radius, x+radius, y+radius,
                           fill=color, outline="")
        canvas.create_text(x, y, text=label, fill="#ffffff",
                           font=("Segoe UI", 8, "bold"))

    def _draw_map(self):
        c = self.map_canvas
        c.delete("all")
        c.update_idletasks()
        w = max(c.winfo_width(), 340)
        h = max(c.winfo_height(), 280)
        left, top = 30, 18
        size = min(w - 55, h - 48)
        cell = max(3, size / 28)
        size = cell * 28
        for ix in range(28):
            for iy in range(28):
                x = ix / 27
                y = 1 - iy / 27
                value = self.network.predict([x, y])
                color = self._heat_color(value)
                x1 = left + ix * cell
                y1 = top + iy * cell
                c.create_rectangle(x1, y1, x1+cell+1, y1+cell+1,
                                   fill=color, outline=color)
        for inputs, target in self.data:
            px = left + inputs[0] * size
            py = top + (1 - inputs[1]) * size
            color = self.GREEN if target else self.RED
            c.create_oval(px-7, py-7, px+7, py+7,
                          fill=color, outline="#ffffff", width=2)
            c.create_text(px+12, py-10, text=str(target),
                          fill="#ffffff", font=("Segoe UI", 8, "bold"))
        c.create_text(left, top+size+14, anchor="w",
                      text="Input 1 →", fill=self.MUTED, font=("Segoe UI", 8))
        c.create_text(left+size+3, top, anchor="nw",
                      text="Input 2 ↑", fill=self.MUTED, font=("Segoe UI", 8))

    @staticmethod
    def _heat_color(value):
        # Blend from deep red to neutral to teal.
        if value < 0.5:
            t = value * 2
            a, b = (75, 35, 55), (25, 55, 85)
        else:
            t = (value - 0.5) * 2
            a, b = (25, 55, 85), (25, 135, 105)
        rgb = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
        return "#%02x%02x%02x" % rgb

    def _draw_loss(self):
        c = self.loss_canvas
        c.delete("all")
        c.update_idletasks()
        w = max(c.winfo_width(), 300)
        h = max(c.winfo_height(), 160)
        left, right, top, bottom = 38, w-12, 12, h-25
        for i in range(5):
            y = top + (bottom-top) * i / 4
            c.create_line(left, y, right, y, fill=self.GRID)
        c.create_text(5, top, anchor="nw", text="LOSS",
                      fill=self.MUTED, font=("Segoe UI", 7))
        if len(self.loss_history) < 2:
            c.create_text(w/2, h/2, text="Start training to see the loss curve",
                          fill=self.MUTED, font=("Segoe UI", 9))
            return
        max_loss = max(max(self.loss_history), 0.001)
        points = []
        for i, value in enumerate(self.loss_history):
            x = left + (right-left) * i / max(1, len(self.loss_history)-1)
            y = bottom - (bottom-top) * min(value/max_loss, 1)
            points.extend((x, y))
        if len(points) >= 4:
            c.create_line(*points, fill=self.BLUE, width=2, smooth=True)

    def _draw_table(self):
        for widget in self.table.winfo_children():
            widget.destroy()
        headings = ["INPUT", "TARGET", "OUTPUT", "PREDICTED"]
        for col, heading in enumerate(headings):
            tk.Label(self.table, text=heading, bg=self.PANEL,
                     fg=self.MUTED, font=("Segoe UI", 8, "bold"),
                     width=11, anchor="w").grid(row=0, column=col, sticky="w", pady=(0, 5))
        for row, (inputs, target) in enumerate(self.data, start=1):
            value = self.network.predict(inputs)
            predicted = int(value >= 0.5)
            good = predicted == target
            values = [str(inputs), str(target), f"{value:.3f}", str(predicted)]
            for col, value_text in enumerate(values):
                color = self.GREEN if col == 3 and good else (
                    self.RED if col == 3 else self.TEXT)
                tk.Label(self.table, text=value_text, bg=self.PANEL,
                         fg=color, font=("Consolas", 9), width=11,
                         anchor="w").grid(row=row, column=col, sticky="w", pady=3)

    def on_close(self):
        self.pause()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = Playground(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
