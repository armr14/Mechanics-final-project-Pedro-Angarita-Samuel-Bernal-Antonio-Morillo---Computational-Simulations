import matplotlib.pyplot as plt
import matplotlib.animation as an
from scipy.integrate import solve_ivp
import numpy as np
from matplotlib.animation import FFMpegWriter

animate = False
eps = 0.001
eps_values = [0.5, 1, 2, 3]

freq_j = 2*np.pi/11.86
dist_j = 5.203

def earth(t, Y, eps):
    x, y, xdot, ydot = Y
    
    xj = dist_j*np.cos(freq_j*t)
    yj = dist_j*np.sin(freq_j*t)
    
    pos_t = np.array([x, y]) 
    dist_t = np.linalg.norm(pos_t)
    
    pos_tj = np.array([x - xj, y - yj])
    dist_tj = np.linalg.norm(pos_tj)
    
    dx = xdot
    dy = ydot
    
    dxdot = -4*np.pi**2*(x/dist_t**3 + eps*(x - xj)/dist_tj**3)
    dydot = -4*np.pi**2*(y/dist_t**3 + eps*(y - yj)/dist_tj**3)
    
    return [dx, dy, dxdot, dydot]

def y_crossing(t, Y):
    return Y[1]

y_crossing.terminal = False
y_crossing.direction = 1

y0 = [1, 0, 0, 2*np.pi]

sol = solve_ivp(lambda t, Y: earth(t, Y, eps), [0, 100], y0, events=y_crossing, rtol=1e-12, atol=1e-12)

x = sol.y[0]
y = sol.y[1]
xdot = sol.y[2]
ydot = sol.y[3]
xj = dist_j*np.cos(freq_j*sol.t)
yj = dist_j*np.sin(freq_j*sol.t)

if animate:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.scatter(0, 0, color="red", s=200, label="Sol", zorder=5)

    t_circ = np.linspace(0, 2*np.pi, 400)
    ax.plot(np.cos(t_circ), np.sin(t_circ),  color="black", linestyle="--", alpha=0.5)

    ax.plot(dist_j*np.cos(t_circ), dist_j*np.sin(t_circ), color="gray", linestyle="--", alpha=0.5)

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_title(f"Trayectoria Tierra-Júpiter-Sol, $\\epsilon={eps}$")

    traj_earth_full, = ax.plot(x, y, color="lightgray", linewidth=1, alpha=0.7, label="Órbita Tierra")
    traj_earth_tail, = ax.plot([], [],color="royalblue", linewidth=2, label="Tierra")
    traj_jupiter, = ax.plot([], [], color="orange", linewidth=2,  label="Júpiter")

    earth_pt = ax.scatter(x[0], y[0], color="royalblue", s=50, zorder=6)
    jupiter_pt = ax.scatter(xj[0], yj[0], color="orange", s=80, zorder=6)

    ax.legend()
    tail_length = 20

    def update(frame):
        start = max(0, frame - tail_length)
        traj_earth_tail.set_data(x[start:frame+1], y[start:frame+1])
        traj_jupiter.set_data(xj[:frame+1], yj[:frame+1])
        earth_pt.set_offsets([[x[frame], y[frame]]])
        jupiter_pt.set_offsets([[xj[frame], yj[frame]]])

        return (traj_earth_full, traj_earth_tail, traj_jupiter, earth_pt, jupiter_pt)

    fps = 30
    duracion = 30

    n_frames = fps * duracion
    frames = np.arange(n_frames)

    ani = an.FuncAnimation(
        fig, update,
        frames=frames,
        interval=16,
        blit=False
    )

    writer = FFMpegWriter(fps=fps, bitrate=1800)
    ani.save("3.a.mp4", writer=writer, dpi=150)

    plt.show()

else:
    eps_orbitas = [0.04, 0.004, 0.001, 0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, eps_i in zip(axes, eps_orbitas):

        sol_i = solve_ivp(lambda t, Y: earth(t, Y, eps_i),
                        [0, 30], y0,
                        events=y_crossing,
                        rtol=1e-12, atol=1e-12)

        x_i = sol_i.y[0]
        y_i = sol_i.y[1]

        xj_i = dist_j*np.cos(freq_j*sol_i.t)
        yj_i = dist_j*np.sin(freq_j*sol_i.t)

        t_circ = np.linspace(0, 2*np.pi, 500)

        ax.plot(x_i, y_i, color="royalblue", linewidth=1.3, label="Earth")
        ax.plot(xj_i, yj_i, color="orange", linewidth=1.1, alpha=0.8, label="Jupiter")

        ax.scatter(0, 0, color="red", s=160, label="Sun", zorder=5)
        ax.scatter(x_i[0], y_i[0], color="royalblue", s=45, zorder=5)

        ax.plot(np.cos(t_circ), np.sin(t_circ),
                color="black", linestyle="--", alpha=0.35)

        ax.plot(dist_j*np.cos(t_circ), dist_j*np.sin(t_circ),
                color="gray", linestyle="--", alpha=0.35)

        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)

        ax.grid(True, alpha=0.25)
        ax.set_title(fr"$\epsilon={eps_i}$")

    axes[0].legend(frameon=True)

    fig.suptitle("Earth-Jupiter-Sun orbits for different perturbations")

    for ax in axes[2:]:
        ax.set_xlabel("x (AU)")

    for ax in axes[::2]:
        ax.set_ylabel("y (AU)")

    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(8, 6))

    for eps_i in eps_values:
        sol_i = solve_ivp(lambda t, Y: earth(t, Y, eps_i),  [0, 100], y0, events=y_crossing, rtol=1e-12, atol=1e-12)

        Y_poincare = sol_i.y_events[0]
        x_poincare = Y_poincare[:, 0]
        xdot_poincare = Y_poincare[:, 2]

        ax.scatter(x_poincare, xdot_poincare, s=22, alpha=0.8, label=fr"$\epsilon={eps_i}$")

    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\dot{x}$")
    ax.set_title("Poincaré diagram ($y=0$)")
    ax.legend()

    plt.tight_layout()
    plt.show()