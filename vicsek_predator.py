import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from matplotlib.widgets import Slider

from vicsek import Bird, init_birds

def _apply_mouse_repulsion(
    birds: list[Bird],
    predator_xy: tuple[float, float] | None,
    repulsion_radius: float,
    L: float,
) -> None:
    if predator_xy is None or repulsion_radius <= 0.0:
        return

    px, py = predator_xy
    for b in birds:
        dx = (b.x - px + L / 2.0) % L - L / 2.0
        dy = (b.y - py + L / 2.0) % L - L / 2.0
        dist = float(np.hypot(dx, dy))
        if 1e-12 < dist <= repulsion_radius:
            away_theta = float(np.arctan2(dy, dx))
            # Stronger turn as bird gets closer to predator.
            blend = 0.5 + 0.5 * (1.0 - dist / repulsion_radius)
            cx = (1.0 - blend) * np.cos(b.theta) + blend * np.cos(away_theta)
            cy = (1.0 - blend) * np.sin(b.theta) + blend * np.sin(away_theta)
            b.theta = float(np.arctan2(cy, cx))


def run_interactive_vicsek_predator() -> None:
    params = {
        "R": 1.0,
        "L": 10.0,
        "eta": 0.5,
        "dt": 0.1,
        "N": 100,
        "v0": 0.5,
        "R_mouse": 1.5,
    }

    birds = init_birds(int(params["N"]), float(params["L"]), float(params["v0"]))
    predator_pos: tuple[float, float] | None = None

    t = 0.0
    t_hist: list[float] = []
    order_hist: list[float] = []
    eta_hist: list[float] = []
    max_points = 1200

    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.0])
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.34, wspace=0.30)

    ax_flock = fig.add_subplot(gs[0, 0])
    ax_order_t = fig.add_subplot(gs[0, 1])
    ax_order_eta = fig.add_subplot(gs[0, 2])

    ax_flock.set_title("Vicsek Model with Mouse Predator")
    ax_flock.set_xlabel("x")
    ax_flock.set_ylabel("y")
    ax_flock.set_aspect("equal")
    ax_flock.set_xlim(0.0, params["L"])
    ax_flock.set_ylim(0.0, params["L"])
    ax_flock.grid(alpha=0.3)

    ax_order_t.set_title("Order Parameter vs Time")
    ax_order_t.set_xlabel("time")
    ax_order_t.set_ylabel("order parameter")
    ax_order_t.set_ylim(0.0, 1.05)
    ax_order_t.grid(alpha=0.3)

    ax_order_eta.set_title("Order Parameter vs Noise (eta)")
    ax_order_eta.set_xlabel("eta")
    ax_order_eta.set_ylabel("order parameter")
    ax_order_eta.set_xlim(0.0, 2.5)
    ax_order_eta.set_ylim(0.0, 1.05)
    ax_order_eta.grid(alpha=0.3)

    scatter = ax_flock.scatter([], [], s=20, c="tab:blue", alpha=0.85)
    tails = LineCollection([], colors="tab:blue", linewidths=1.0, alpha=0.7)
    ax_flock.add_collection(tails)

    predator_point = ax_flock.scatter([], [], s=80, c="crimson", marker="x", linewidths=2.0, zorder=4)
    predator_circle = Circle((0.0, 0.0), radius=float(params["R_mouse"]), fill=False, ec="crimson", lw=1.2, alpha=0.7)
    predator_circle.set_visible(False)
    ax_flock.add_patch(predator_circle)

    (line_order_t,) = ax_order_t.plot([], [], color="tab:orange", lw=2)
    (line_order_eta,) = ax_order_eta.plot([], [], color="tab:green", lw=1.7, alpha=0.9)
    current_eta_point = ax_order_eta.scatter([], [], s=38, c="crimson", zorder=3)

    slider_ax_R = fig.add_axes([0.10, 0.26, 0.80, 0.024])
    slider_ax_L = fig.add_axes([0.10, 0.22, 0.80, 0.024])
    slider_ax_eta = fig.add_axes([0.10, 0.18, 0.80, 0.024])
    slider_ax_dt = fig.add_axes([0.10, 0.14, 0.80, 0.024])
    slider_ax_N = fig.add_axes([0.10, 0.10, 0.80, 0.024])
    slider_ax_rmouse = fig.add_axes([0.10, 0.06, 0.80, 0.024])

    sR = Slider(slider_ax_R, "R", 0.1, 5.0, valinit=params["R"])
    sL = Slider(slider_ax_L, "L", 5.0, 40.0, valinit=params["L"])
    seta = Slider(slider_ax_eta, "eta", 0.0, 2.5, valinit=params["eta"])
    sdt = Slider(slider_ax_dt, "dt", 0.01, 0.5, valinit=params["dt"])
    sN = Slider(slider_ax_N, "N", 10.0, 500.0, valinit=params["N"], valstep=1.0)
    sRmouse = Slider(slider_ax_rmouse, "R_mouse", 0.1, 6.0, valinit=params["R_mouse"])

    def reset_birds(reset_time_series: bool = False) -> None:
        nonlocal birds, t, t_hist, order_hist, eta_hist
        birds = init_birds(int(params["N"]), float(params["L"]), float(params["v0"]))
        if reset_time_series:
            t = 0.0
            t_hist = []
            order_hist = []
            eta_hist = []
            line_order_t.set_data([], [])
            line_order_eta.set_data([], [])
            current_eta_point.set_offsets(np.empty((0, 2)))

    def on_R(val):
        params["R"] = float(val)

    def on_L(val):
        nonlocal predator_pos
        params["L"] = float(val)
        ax_flock.set_xlim(0.0, params["L"])
        ax_flock.set_ylim(0.0, params["L"])
        if predator_pos is not None:
            px, py = predator_pos
            predator_pos = (px % params["L"], py % params["L"])
        reset_birds(reset_time_series=True)

    def on_eta(val):
        params["eta"] = float(val)

    def on_dt(val):
        params["dt"] = float(val)

    def on_N(val):
        params["N"] = int(val)
        reset_birds(reset_time_series=True)

    def on_rmouse(val):
        params["R_mouse"] = float(val)
        predator_circle.set_radius(float(params["R_mouse"]))

    sR.on_changed(on_R)
    sL.on_changed(on_L)
    seta.on_changed(on_eta)
    sdt.on_changed(on_dt)
    sN.on_changed(on_N)
    sRmouse.on_changed(on_rmouse)

    def on_mouse_move(event):
        nonlocal predator_pos
        if event.inaxes is ax_flock and event.xdata is not None and event.ydata is not None:
            predator_pos = (float(event.xdata), float(event.ydata))
        else:
            predator_pos = None

    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)

    def update(_frame):
        nonlocal t, t_hist, order_hist, eta_hist

        # 1) Vicsek heading update from neighbors/noise
        new_thetas = [b.compute_next_theta(birds, params["R"], params["L"], params["eta"]) for b in birds]
        for b, th in zip(birds, new_thetas):
            b.theta = th

        # 2) Predator repulsion from current mouse location
        _apply_mouse_repulsion(
            birds=birds,
            predator_xy=predator_pos,
            repulsion_radius=float(params["R_mouse"]),
            L=float(params["L"]),
        )

        # 3) Move
        for b in birds:
            b.move(float(params["L"]), float(params["dt"]))

        t += float(params["dt"])
        order_now = Bird.order_parameter(birds)

        t_hist.append(t)
        order_hist.append(order_now)
        eta_hist.append(float(params["eta"]))
        if len(t_hist) > max_points:
            t_hist = t_hist[-max_points:]
            order_hist = order_hist[-max_points:]
            eta_hist = eta_hist[-max_points:]

        xs = [b.x for b in birds]
        ys = [b.y for b in birds]
        scatter.set_offsets(np.column_stack((xs, ys)))

        tail_len = 0.25
        segments = []
        for b in birds:
            xt = b.x - tail_len * np.cos(b.theta)
            yt = b.y - tail_len * np.sin(b.theta)
            segments.append([(xt, yt), (b.x, b.y)])
        tails.set_segments(segments)

        if predator_pos is None:
            predator_point.set_offsets(np.empty((0, 2)))
            predator_circle.set_visible(False)
        else:
            predator_point.set_offsets(np.array([[predator_pos[0], predator_pos[1]]]))
            predator_circle.center = (predator_pos[0], predator_pos[1])
            predator_circle.set_radius(float(params["R_mouse"]))
            predator_circle.set_visible(True)

        line_order_t.set_data(t_hist, order_hist)
        if t_hist:
            xmin = t_hist[0]
            xmax = max(t_hist[-1], xmin + 1.0)
            ax_order_t.set_xlim(xmin, xmax)

        line_order_eta.set_data(eta_hist, order_hist)
        current_eta_point.set_offsets(np.array([[params["eta"], order_now]]))

        return (
            scatter,
            tails,
            predator_point,
            predator_circle,
            line_order_t,
            line_order_eta,
            current_eta_point,
        )

    _ani = FuncAnimation(fig, update, interval=30, blit=False)
    plt.show()


if __name__ == "__main__":
    run_interactive_vicsek_predator()
