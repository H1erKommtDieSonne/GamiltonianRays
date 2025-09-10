
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
from PIL import Image, ImageDraw, ImageTk, ImageFont
import numpy as np

# ---------- Модель: c(x,y) и это градиент ----------
def c_speed(x, y, a=2.0, b=2.0):
    return 1.0 + b * (1.0 / (1.0 + math.exp(-(x - a))))
#функция скорости
#градиент скорости вычисляется только производная по х
def grad_c(x, y, a=2.0, b=2.0):
    s = 1.0 / (1.0 + math.exp(-(x - a)))
    dc_dx = b * s * (1.0 - s)
    return dc_dx, 0.0

# ---------- гамильтониан ----------
def hamiltonian_rhs(state, a, b):
    x, y, px, py = state
    pnorm = math.hypot(px, py) + 1e-12
    c = c_speed(x, y, a, b)
    dc_dx, dc_dy = grad_c(x, y, a, b)
    dx = c * px / pnorm
    dy = c * py / pnorm
    dpx = -pnorm * dc_dx
    dpy = -pnorm * dc_dy
    return (dx, dy, dpx, dpy)

# ---------- интегрирование уравнений гамильтона ----------
def rk4_step(state, h, a, b):
    k1 = hamiltonian_rhs(state, a, b)
    s2 = tuple(state[i] + 0.5*h*k1[i] for i in range(4))
    k2 = hamiltonian_rhs(s2, a, b)
    s3 = tuple(state[i] + 0.5*h*k2[i] for i in range(4))
    k3 = hamiltonian_rhs(s3, a, b)
    s4 = tuple(state[i] + h*k3[i] for i in range(4))
    k4 = hamiltonian_rhs(s4, a, b)
    return tuple(state[i] + (h/6.0)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) for i in range(4))

def integrate_ray(phi, y0, T, steps, a, b):
    x, y = 0.0, y0
    px, py = math.cos(phi), math.sin(phi)
    h = T / steps
    xs, ys = [x], [y]
    state = (x, y, px, py)
    for _ in range(steps):
        state = rk4_step(state, h, a, b)
        xs.append(state[0]); ys.append(state[1])
    return np.array(xs), np.array(ys)

# -
def lerp(a, b, t):
    return a + (b - a) * t

def color_map(t):
    # gradient: blue -> cyan -> yellow -> red for t in [0,1]
    t = max(0.0, min(1.0, float(t)))
    if t < 1/3:
        u = t * 3.0
        r = int(lerp(20, 0, u))
        g = int(lerp(30, 200, u))
        b = int(lerp(140, 255, u))
        return (r, g, b)
    elif t < 2/3:
        u = (t - 1/3) * 3.0
        r = int(lerp(0, 255, u))
        g = int(lerp(200, 255, u))
        b = int(lerp(255, 0, u))
        return (r, g, b)
    else:
        u = (t - 2/3) * 3.0
        r = int(lerp(255, 220, u))
        g = int(lerp(255, 0, u))
        b = 0
        return (r, g, b)

def nice_step(span):
    raw = span / 8.0  # ~8 ticks
    pow10 = 10 ** math.floor(math.log10(raw) if raw > 0 else 0)
    frac = raw / pow10
    if frac < 1.5:
        step = 1.0 * pow10
    elif frac < 3.5:
        step = 2.0 * pow10
    elif frac < 7.5:
        step = 5.0 * pow10
    else:
        step = 10.0 * pow10
    return step

# ---------- интерфейс ----------
class RayApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hamiltonian Rays Visualizer")
        self.geometry("1160x680")
        self.configure(bg="#0e0e10")

        self.canvas_w = 880
        self.canvas_h = 560
        self.domain = [-1.0, 7.0, -3.0, 3.0]  # xmin xmax ymin ymax

        self._build_ui()

        # backing image for saving
        self.back_img = Image.new("RGB", (self.canvas_w, self.canvas_h), "white")
        self.back_draw = ImageDraw.Draw(self.back_img)
        try:
            self.font = ImageFont.load_default()
        except Exception:
            self.font = None

        self.redraw()

    # --- UI ---
    def _build_ui(self):
        left = tk.Frame(self, bg="#0e0e10")
        left.pack(side="left", fill="y", padx=12, pady=12)

        right = tk.Frame(self, bg="#0e0e10")
        right.pack(side="right", fill="both", expand=True, padx=12, pady=12)

        def add_row(lbl, var, from_, to_, inc, width=10):
            row = tk.Frame(left, bg="#0e0e10"); row.pack(anchor="w", pady=3)
            tk.Label(row, text=lbl, fg="#eaeaea", bg="#0e0e10").pack(side="left", padx=(0,6))
            s = ttk.Spinbox(row, textvariable=var, from_=from_, to=to_, increment=inc, width=width)
            s.pack(side="left")
            return s

        self.y0 = tk.DoubleVar(value=0.0)
        self.T = tk.DoubleVar(value=2.0)
        self.Nsteps = tk.IntVar(value=900)
        self.a = tk.DoubleVar(value=2.0)
        self.b = tk.DoubleVar(value=2.0)
        self.phi_lo = tk.DoubleVar(value=-60.0)
        self.phi_hi = tk.DoubleVar(value=60.0)
        self.phi_n = tk.IntVar(value=11)
        self.grid_nx = tk.IntVar(value=220)
        self.grid_ny = tk.IntVar(value=140)

        add_row("y0", self.y0, -5, 5, 0.1)
        add_row("T", self.T, 0.1, 10, 0.1)
        add_row("Steps (N)", self.Nsteps, 100, 6000, 50)
        add_row("a", self.a, -10, 10, 0.1)
        add_row("b", self.b, 0.1, 5, 0.1)
        add_row("φ min (deg)", self.phi_lo, -90, 90, 1)
        add_row("φ max (deg)", self.phi_hi, -90, 90, 1)
        add_row("φ count", self.phi_n, 1, 121, 1)
        add_row("Grid nx", self.grid_nx, 40, 600, 10)
        add_row("Grid ny", self.grid_ny, 30, 400, 10)

        btns = tk.Frame(left, bg="#0e0e10"); btns.pack(pady=10, anchor="w")
        ttk.Button(btns, text="Redraw", command=self.redraw).pack(side="left", padx=4)
        ttk.Button(btns, text="Save Image…", command=self.save_image).pack(side="left", padx=4)

        self.canvas = tk.Canvas(right, bg="white", width=self.canvas_w, height=self.canvas_h, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

    # --- Coordinate transforms ---
    def world_to_canvas(self, x, y):
        xmin, xmax, ymin, ymax = self.domain
        u = (x - xmin) / (xmax - xmin)
        v = (y - ymin) / (ymax - ymin)
        cx = int(u * (self.canvas_w - 1))
        cy = int((1 - v) * (self.canvas_h - 1))
        return cx, cy

    # --- Background heatmap (colored) ---
    def draw_background(self):
        nx, ny = self.grid_nx.get(), self.grid_ny.get()
        xmin, xmax, ymin, ymax = self.domain
        xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
        ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
        C = np.zeros((ny, nx), dtype=np.float64)
        a, b = self.a.get(), self.b.get()
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                C[j, i] = c_speed(float(x), float(y), a, b)

        cmin, cmax = float(C.min()), float(C.max())
        denom = (cmax - cmin) if cmax > cmin else 1.0
        rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
        for j in range(ny):
            for i in range(nx):
                t = (C[j, i] - cmin) / denom
                rgb[j, i] = color_map(t)

        img = Image.fromarray(rgb, mode="RGB").resize((self.canvas_w, self.canvas_h), resample=Image.BILINEAR)
        self.back_img.paste(img, (0, 0))
        self.bg_tk = ImageTk.PhotoImage(self.back_img.copy())
        self.canvas.create_image(0, 0, image=self.bg_tk, anchor="nw")

    # --- Grid + Axes with ticks/labels ---
    def draw_grid_and_axes(self):
        xmin, xmax, ymin, ymax = self.domain
        step_x = nice_step(xmax - xmin)
        step_y = nice_step(ymax - ymin)

        # vertical grid
        x = math.floor(xmin / step_x) * step_x
        while x <= xmax + 1e-12:
            cx0, cy0 = self.world_to_canvas(x, ymin)
            cx1, cy1 = self.world_to_canvas(x, ymax)
            self.canvas.create_line(cx0, cy0, cx1, cy1, fill="#ffffff", stipple="gray25")
            self.canvas.create_text(cx0+2, self.canvas_h-12, text=f"{x:.2g}", anchor="w", fill="#222", font=("Arial", 9))
            # mirror to PIL
            self.back_draw.line((cx0, cy0, cx1, cy1), fill=(220,220,220))
            if self.font:
                self.back_draw.text((cx0+2, self.canvas_h-14), f"{x:.2g}", fill=(20,20,20), font=self.font)
            x += step_x

        # horizontal grid
        y = math.floor(ymin / step_y) * step_y
        while y <= ymax + 1e-12:
            cx0, cy0 = self.world_to_canvas(xmin, y)
            cx1, cy1 = self.world_to_canvas(xmax, y)
            self.canvas.create_line(cx0, cy0, cx1, cy1, fill="#ffffff", stipple="gray25")
            self.canvas.create_text(8, cy0-2, text=f"{y:.2g}", anchor="w", fill="#222", font=("Arial", 9))
            self.back_draw.line((cx0, cy0, cx1, cy1), fill=(220,220,220))
            if self.font:
                self.back_draw.text((10, cy0-10), f"{y:.2g}", fill=(20,20,20), font=self.font)
            y += step_y

        # axes at x=0 and y=0
        if xmin <= 0.0 <= xmax:
            cx0, cy0 = self.world_to_canvas(0.0, ymin)
            cx1, cy1 = self.world_to_canvas(0.0, ymax)
            self.canvas.create_line(cx0, cy0, cx1, cy1, fill="#222", width=2)
            self.back_draw.line((cx0, cy0, cx1, cy1), fill=(30,30,30), width=2)
        if ymin <= 0.0 <= ymax:
            cx0, cy0 = self.world_to_canvas(xmin, 0.0)
            cx1, cy1 = self.world_to_canvas(xmax, 0.0)
            self.canvas.create_line(cx0, cy0, cx1, cy1, fill="#222", width=2)
            self.back_draw.line((cx0, cy0, cx1, cy1), fill=(30,30,30), width=2)

        self.canvas.create_rectangle(1, 1, self.canvas_w-1, self.canvas_h-1, outline="#111")
        self.back_draw.rectangle((1, 1, self.canvas_w-1, self.canvas_h-1), outline=(17,17,17))

    # --- Rays ---
    def draw_rays(self):
        phi_lo = math.radians(self.phi_lo.get())
        phi_hi = math.radians(self.phi_hi.get())
        n = max(1, int(self.phi_n.get()))
        phis = np.linspace(phi_lo, phi_hi, n)

        a, b = self.a.get(), self.b.get()
        y0, T, steps = self.y0.get(), self.T.get(), int(self.Nsteps.get())

        for phi in phis:
            xs, ys = integrate_ray(phi, y0, T, steps, a, b)
            coords = []
            for x, y in zip(xs, ys):
                cx, cy = self.world_to_canvas(x, y)
                coords.extend([cx, cy])
            self.canvas.create_line(coords, fill="#082", width=2, smooth=True)
            self.back_draw.line(coords, fill=(0, 120, 90), width=2)

    def redraw(self):
        self.canvas.delete("all")
        self.back_img = Image.new("RGB", (self.canvas_w, self.canvas_h), "white")
        self.back_draw = ImageDraw.Draw(self.back_img)
        self.draw_background()
        self.draw_grid_and_axes()
        self.draw_rays()

    def save_image(self):
        fpath = filedialog.asksaveasfilename(
            title="Save image", defaultextension=".png",
            filetypes=[("PNG image", "*.png")])
        if not fpath:
            return
        try:
            self.back_img.save(fpath, format="PNG")
            messagebox.showinfo("Saved", f"Image saved to:\n{fpath}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    app = RayApp()
    app.mainloop()
