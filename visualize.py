"""
visualize.py
------------
Visualización del Juego de la Vida de Conway.

Genera:
  1. Capturas de patrones clásicos en su evolución inicial (PNG).
  2. Animaciones GIF de patrones seleccionados.

Uso
---
    python visualize.py

Los archivos se guardan en ./outputs/
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # backend sin display
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from game_of_life import GameOfLife, PATTERNS

# ---------------------------------------------------------------------------
# Configuración visual
# ---------------------------------------------------------------------------

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paleta: muerto = casi negro, vivo = verde-neón
CMAP = ListedColormap(["#0d0d0d", "#39ff14"])

STYLE = {
    "figure.facecolor": "#0d0d0d",
    "axes.facecolor":   "#0d0d0d",
    "axes.edgecolor":   "#333333",
    "xtick.color":      "#555555",
    "ytick.color":      "#555555",
    "text.color":       "#cccccc",
    "font.family":      "monospace",
}
plt.rcParams.update(STYLE)


def _make_fig(title: str, rows: int, cols: int):
    """Crea figura y ejes con proporciones adecuadas."""
    w = max(4, cols / 8)
    h = max(3, rows / 8)
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_title(title, fontsize=9, color="#aaaaaa", pad=4)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# 1. Capturas: evolución de patrones en grilla 32×32
# ---------------------------------------------------------------------------

def save_pattern_evolution(pattern_name: str, steps: int = 20,
                           snapshots: int = 5, grid_size: int = 32):
    """
    Guarda una imagen con *snapshots* instantes de la evolución del patrón.
    """
    interval = max(1, steps // (snapshots - 1))
    snap_gens = sorted(set([0] + [i * interval for i in range(1, snapshots)]))

    gol = GameOfLife(grid_size, grid_size,
                     initial_state=np.zeros((grid_size, grid_size), dtype=np.uint8))
    # Centrar patrón
    pat = PATTERNS[pattern_name]
    pr, pc = pat.shape
    r0 = (grid_size - pr) // 2
    c0 = (grid_size - pc) // 2
    gol.place_pattern(pattern_name, r0, c0)

    states = []
    gen_labels = []
    current_gen = 0
    states.append(gol.get_state()); gen_labels.append(0)

    for g in snap_gens[1:]:
        gol.run(g - current_gen)
        current_gen = g
        states.append(gol.get_state())
        gen_labels.append(g)

    n = len(states)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.8, 2.8))
    fig.patch.set_facecolor("#0d0d0d")
    if n == 1:
        axes = [axes]

    for ax, state, gen in zip(axes, states, gen_labels):
        ax.imshow(state, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"gen {gen}", fontsize=8, color="#888888", pad=3)
        ax.axis("off")

    fig.suptitle(f"Patrón: {pattern_name.upper()}  |  grilla {grid_size}×{grid_size}",
                 fontsize=10, color="#cccccc", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"pattern_{pattern_name}.png")
    plt.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [✓] {out}")


# ---------------------------------------------------------------------------
# 2. Animación GIF de un patrón
# ---------------------------------------------------------------------------

def save_animation(pattern_name: str, steps: int = 80,
                   grid_size: int = 48, fps: int = 8):
    """
    Genera una animación GIF con la evolución completa del patrón.
    """
    gol = GameOfLife(grid_size, grid_size,
                     initial_state=np.zeros((grid_size, grid_size), dtype=np.uint8))
    pat = PATTERNS[pattern_name]
    pr, pc = pat.shape
    r0 = (grid_size - pr) // 2
    c0 = (grid_size - pc) // 2
    gol.place_pattern(pattern_name, r0, c0)

    fig, ax = _make_fig(f"{pattern_name.upper()}", grid_size, grid_size)
    im = ax.imshow(gol.get_state(), cmap=CMAP, vmin=0, vmax=1,
                   interpolation="nearest", animated=True)
    gen_text = ax.text(0.02, 0.97, "gen: 0", transform=ax.transAxes,
                       fontsize=8, color="#55ff55", va="top", family="monospace")
    plt.tight_layout(pad=0.3)

    frames = []

    def _update(frame):
        if frame > 0:
            gol.step()
        state = gol.get_state()
        im.set_data(state)
        gen_text.set_text(f"gen: {gol.generation}")
        return [im, gen_text]

    anim = animation.FuncAnimation(fig, _update, frames=steps,
                                   interval=1000 // fps, blit=True)

    out = os.path.join(OUTPUT_DIR, f"anim_{pattern_name}.gif")
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer)
    plt.close()
    print(f"  [✓] {out}")


# ---------------------------------------------------------------------------
# 3. Grillas de distintos tamaños con estado aleatorio (capturas)
# ---------------------------------------------------------------------------

def save_random_grid_snapshots(sizes=(32, 128, 512), steps=50):
    """
    Genera capturas del estado inicial y final para distintos tamaños de grilla.
    """
    fig, axes = plt.subplots(2, len(sizes),
                             figsize=(len(sizes) * 3.2, 6.5))
    fig.patch.set_facecolor("#0d0d0d")
    fig.suptitle("Estado inicial vs. estado final — distintos tamaños",
                 fontsize=11, color="#cccccc")

    for j, sz in enumerate(sizes):
        gol = GameOfLife(sz, sz)
        state_init = gol.get_state()
        gol.run(steps)
        state_final = gol.get_state()

        for row_idx, (state, lbl) in enumerate(
                [(state_init, f"{sz}×{sz}\ngen 0"),
                 (state_final, f"gen {steps}")]):
            ax = axes[row_idx][j]
            ax.imshow(state, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(lbl, fontsize=8, color="#888888", pad=3)
            ax.axis("off")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "random_grids.png")
    plt.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [✓] {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n=== Visualización: patrones clásicos ===")
    for name in ["glider", "blinker", "toad", "block", "beacon", "lwss"]:
        save_pattern_evolution(name)

    print("\n=== Animaciones GIF ===")
    for name in ["glider", "blinker", "r_pentomino"]:
        save_animation(name)

    print("\n=== Capturas en distintos tamaños de grilla ===")
    save_random_grid_snapshots()

    print("\nVisualización completada. Archivos en ./outputs/")
