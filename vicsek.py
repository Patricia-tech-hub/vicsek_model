import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider


class Bird:

    def __init__(self,x: float,y: float , theta:float, v0: float):
        self.x = x
        self.y = y
        self.theta = theta
        self.v0 = v0
    @property
    def vx(self):
        return self.v0*np.cos(self.theta)
    @property
    def vy(self):
        return self.v0*np.sin(self.theta)
    
    def in_radius(self, b1: "Bird", b2: "Bird", R: float, L: float) -> bool:
        x_d = (b2.x - b1.x + L/2) % L - L/2
        y_d = (b2.y - b1.y + L/2) % L - L/2
        return x_d**2 + y_d**2 <= R**2
    
    def move(self, L: float, dt: float = 1.0) -> None:
        self.x = (self.x + self.v0 * np.cos(self.theta) * dt) % L
        self.y = (self.y + self.v0 * np.sin(self.theta) * dt) % L
    def compute_next_theta(self, birds: list["Bird"], R, L,eta):
        sx = 0
        sy = 0

        for other in birds:
            if self.in_radius(b1=self,b2=other,R = R,L=L):
                sx += np.cos(other.theta)
                sy += np.sin(other.theta)
        avg_theta = np.atan2(sy,sx)
        noise = np.random.uniform(-eta/2,eta/2)
        return avg_theta + noise
    @staticmethod
    def update(birds: list["Bird"], R: float, L: float, eta: float, dt: float = 1.0) -> None:
        # 1) compute new headings from old state
        new_thetas = [b.compute_next_theta(birds, R, L, eta) for b in birds]

        # 2) apply headings
        for b, th in zip(birds, new_thetas):
            b.theta = th

        # 3) move
        for b in birds:
            b.move(L, dt)

    @staticmethod
    def order_parameter(birds: list["Bird"]) -> float:
        if not birds:
            return 0.0
        sx = np.mean([np.cos(b.theta) for b in birds])
        sy = np.mean([np.sin(b.theta) for b in birds])
        return float(np.hypot(sx, sy))


def init_birds(N: int, L: float, v0: float = 1.0) -> list[Bird]:
    xs = np.random.uniform(0.0, L, N)
    ys = np.random.uniform(0.0, L, N)
    thetas = np.random.uniform(0.0, 2.0 * np.pi, N)
    return [Bird(float(x), float(y), float(th), v0) for x, y, th in zip(xs, ys, thetas)]


def run_interactive_vicsek() -> None:
    params = {
        "R": 1.0,
        "L": 10.0,
        "eta": 0.5,
        "dt": 0.1,
        "N": 100,
        "v0": 0.5,
    }

    birds = init_birds(int(params["N"]), float(params["L"]), float(params["v0"]))
    t = 0.0
    t_hist: list[float] = []
    order_hist: list[float] = []
    eta_hist: list[float] = []
    max_points = 1200

    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.0])
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.30, wspace=0.30)

    ax_flock = fig.add_subplot(gs[0, 0])
    ax_order_t = fig.add_subplot(gs[0, 1])
    ax_order_eta = fig.add_subplot(gs[0, 2])

    ax_flock.set_title("Vicsek Model")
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
    (line_order_t,) = ax_order_t.plot([], [], color="tab:orange", lw=2)
    (line_order_eta,) = ax_order_eta.plot([], [], color="tab:green", lw=1.7, alpha=0.9)
    current_eta_point = ax_order_eta.scatter([], [], s=38, c="crimson", zorder=3)

    slider_ax_R = fig.add_axes([0.10, 0.22, 0.80, 0.028])
    slider_ax_L = fig.add_axes([0.10, 0.18, 0.80, 0.028])
    slider_ax_eta = fig.add_axes([0.10, 0.14, 0.80, 0.028])
    slider_ax_dt = fig.add_axes([0.10, 0.10, 0.80, 0.028])
    slider_ax_N = fig.add_axes([0.10, 0.06, 0.80, 0.028])

    sR = Slider(slider_ax_R, "R", 0.1, 5.0, valinit=params["R"])
    sL = Slider(slider_ax_L, "L", 5.0, 40.0, valinit=params["L"])
    seta = Slider(slider_ax_eta, "eta", 0.0, 2.5, valinit=params["eta"])
    sdt = Slider(slider_ax_dt, "dt", 0.01, 0.5, valinit=params["dt"])
    sN = Slider(slider_ax_N, "N", 10.0, 500.0, valinit=params["N"], valstep=1.0)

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
        params["L"] = float(val)
        ax_flock.set_xlim(0.0, params["L"])
        ax_flock.set_ylim(0.0, params["L"])
        reset_birds(reset_time_series=True)

    def on_eta(val):
        params["eta"] = float(val)

    def on_dt(val):
        params["dt"] = float(val)

    def on_N(val):
        params["N"] = int(val)
        reset_birds(reset_time_series=True)

    sR.on_changed(on_R)
    sL.on_changed(on_L)
    seta.on_changed(on_eta)
    sdt.on_changed(on_dt)
    sN.on_changed(on_N)

    def update(_frame):
        nonlocal t, t_hist, order_hist, eta_hist
        Bird.update(
            birds=birds,
            R=float(params["R"]),
            L=float(params["L"]),
            eta=float(params["eta"]),
            dt=float(params["dt"]),
        )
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

        line_order_t.set_data(t_hist, order_hist)
        if t_hist:
            xmin = t_hist[0]
            xmax = max(t_hist[-1], xmin + 1.0)
            ax_order_t.set_xlim(xmin, xmax)

        line_order_eta.set_data(eta_hist, order_hist)
        current_eta_point.set_offsets(np.array([[params["eta"], order_now]]))

        return scatter, tails, line_order_t, line_order_eta, current_eta_point

    _ani = FuncAnimation(fig, update, interval=30, blit=False)
    plt.show()


if __name__ == "__main__":
    run_interactive_vicsek()
