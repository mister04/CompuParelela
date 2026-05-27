"""
benchmark.py
------------
Medición de rendimiento empírico del Juego de la Vida de Conway.

Compara:
  - GameOfLife       (NumPy / SciPy — secuencial)
  - GameOfLifeNumba  (Numba JIT + paralelismo por filas)

Genera:
  - Gráfica lineal:  tiempo/paso vs. número de celdas
  - Gráfica log-log: ídem con curvas teóricas de referencia
  - Tabla resumen en consola

Uso
---
    python benchmark.py

Los archivos se guardan en ./outputs/
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from game_of_life import GameOfLife, GameOfLifeNumba, benchmark

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Configuración de la prueba
# ---------------------------------------------------------------------------

GRID_SIZES  = [32, 64, 128, 256, 512, 1024]
STEPS       = 10       # pasos por repetición
REPEATS     = 3        # repeticiones para promediar

STYLE = {
    "figure.facecolor": "#0d0d0d",
    "axes.facecolor":   "#111111",
    "axes.edgecolor":   "#333333",
    "axes.labelcolor":  "#cccccc",
    "xtick.color":      "#888888",
    "ytick.color":      "#888888",
    "text.color":       "#cccccc",
    "grid.color":       "#2a2a2a",
    "grid.linestyle":   "--",
    "font.family":      "monospace",
    "legend.facecolor": "#1a1a1a",
    "legend.edgecolor": "#444444",
}
plt.rcParams.update(STYLE)


# ---------------------------------------------------------------------------
# Ejecución del benchmark
# ---------------------------------------------------------------------------

def run_benchmarks():
    print("\n=== Benchmark: calentando Numba ===")
    # Forzar compilación JIT antes de medir
    warm = GameOfLifeNumba(32, 32)
    for _ in range(3):
        warm.step()
    print("  Numba JIT compilado.\n")

    results = {"numpy": [], "numba": []}
    n_cells = [s * s for s in GRID_SIZES]

    header = f"{'Tamaño':>10} | {'N celdas':>12} | {'NumPy (ms/paso)':>16} | {'Numba (ms/paso)':>16} | {'Speedup':>8}"
    print(header)
    print("-" * len(header))

    for sz in GRID_SIZES:
        t_np  = benchmark(GameOfLife,      sz, steps=STEPS, repeats=REPEATS)
        t_nb  = benchmark(GameOfLifeNumba, sz, steps=STEPS, repeats=REPEATS)
        speedup = t_np / t_nb if t_nb > 0 else float("nan")

        results["numpy"].append(t_np * 1000)   # → ms
        results["numba"].append(t_nb * 1000)

        print(f"{sz:>8}x{sz:<3} | {sz*sz:>12,} | {t_np*1000:>16.3f} | "
              f"{t_nb*1000:>16.3f} | {speedup:>7.1f}x")

    return n_cells, results


# ---------------------------------------------------------------------------
# Gráfica lineal
# ---------------------------------------------------------------------------

def plot_linear(n_cells, results):
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d0d0d")

    ax.plot(n_cells, results["numpy"], "o-",
            color="#1e90ff", linewidth=2, markersize=6, label="NumPy (secuencial)")
    ax.plot(n_cells, results["numba"], "s-",
            color="#39ff14", linewidth=2, markersize=6, label="Numba (paralelo)")

    ax.set_xlabel("Número de celdas  (N = filas × cols)", fontsize=10)
    ax.set_ylabel("Tiempo promedio por paso  (ms)", fontsize=10)
    ax.set_title("Rendimiento empírico — Juego de la Vida de Conway", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True)
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "benchmark_linear.png")
    plt.savefig(out, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [✓] {out}")


# ---------------------------------------------------------------------------
# Gráfica log-log con curvas teóricas
# ---------------------------------------------------------------------------

def plot_loglog(n_cells, results):
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0d0d0d")

    n = np.array(n_cells, dtype=float)

    ax.loglog(n, results["numpy"], "o-",
              color="#1e90ff", linewidth=2, markersize=6, label="NumPy (secuencial)")
    ax.loglog(n, results["numba"], "s-",
              color="#39ff14", linewidth=2, markersize=6, label="Numba (paralelo)")

    # Curvas teóricas normalizadas al primer punto de NumPy
    ref = results["numpy"][0]
    n0  = n[0]

    ax.loglog(n, ref * (n / n0),           "--", color="#ff6b35", alpha=0.6,
              linewidth=1.5, label="O(n)  lineal")
    ax.loglog(n, ref * (n / n0) * np.log2(n / n0 + 1), ":",
              color="#ff35a0", alpha=0.6, linewidth=1.5, label="O(n log n)")
    ax.loglog(n, ref * (n / n0) ** 2,     "-.",color="#ffdd00", alpha=0.45,
              linewidth=1.5, label="O(n²) cuadrático")

    ax.set_xlabel("Número de celdas  (log)", fontsize=10)
    ax.set_ylabel("Tiempo promedio por paso  (ms, log)", fontsize=10)
    ax.set_title("Complejidad empírica — escala log-log", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, which="both", linestyle="--")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "benchmark_loglog.png")
    plt.savefig(out, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [✓] {out}")


# ---------------------------------------------------------------------------
# Gráfica de speedup
# ---------------------------------------------------------------------------

def plot_speedup(n_cells, results):
    speedup = [np_ / nb if nb > 0 else 0
               for np_, nb in zip(results["numpy"], results["numba"])]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0d0d0d")

    bars = ax.bar([f"{s}×{s}" for s in GRID_SIZES], speedup,
                  color="#39ff14", edgecolor="#0d0d0d", alpha=0.85)
    ax.axhline(1.0, color="#ff4444", linestyle="--", linewidth=1.2, label="sin ganancia (1×)")

    for bar, val in zip(bars, speedup):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.1f}×", ha="center", va="bottom",
                fontsize=8, color="#cccccc")

    ax.set_xlabel("Tamaño de grilla", fontsize=10)
    ax.set_ylabel("Speedup  (NumPy / Numba)", fontsize=10)
    ax.set_title("Factor de aceleración: Numba vs. NumPy secuencial", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "benchmark_speedup.png")
    plt.savefig(out, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [✓] {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import matplotlib.ticker

    n_cells, results = run_benchmarks()

    print("\n=== Generando gráficas ===")
    plot_linear(n_cells, results)
    plot_loglog(n_cells, results)
    plot_speedup(n_cells, results)

    print("\nBenchmark completado. Archivos en ./outputs/")
