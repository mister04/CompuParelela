"""
game_of_life.py
---------------
Implementación orientada a objetos del Juego de la Vida de Conway.

Incluye:
  - GameOfLife   : versión secuencial con NumPy (scipy.signal para convolución).
  - GameOfLifeNumba : versión acelerada con Numba JIT.

Autor : Tarea 1 - Programación Paralela, LEAD University 2026
"""

import numpy as np
from scipy.signal import convolve2d
from numba import njit, prange
import time


# ---------------------------------------------------------------------------
# Patrones clásicos predefinidos
# ---------------------------------------------------------------------------

PATTERNS = {
    "glider": np.array([
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 1],
    ], dtype=np.uint8),

    "blinker": np.array([
        [1, 1, 1],
    ], dtype=np.uint8),

    "toad": np.array([
        [0, 1, 1, 1],
        [1, 1, 1, 0],
    ], dtype=np.uint8),

    "block": np.array([
        [1, 1],
        [1, 1],
    ], dtype=np.uint8),

    "beacon": np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
    ], dtype=np.uint8),

    "r_pentomino": np.array([
        [0, 1, 1],
        [1, 1, 0],
        [0, 1, 0],
    ], dtype=np.uint8),

    "lwss": np.array([           # Light-weight spaceship
        [0, 1, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 0],
    ], dtype=np.uint8),
}

# Núcleo de vecindad de Moore (8 vecinos, sin la celda central)
_KERNEL = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1],
], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Versión secuencial
# ---------------------------------------------------------------------------

class GameOfLife:
    """
    Juego de la Vida de Conway — versión secuencial con NumPy/SciPy.

    Parámetros
    ----------
    rows : int
        Número de filas de la grilla.
    cols : int
        Número de columnas de la grilla.
    initial_state : np.ndarray | None
        Matriz binaria (uint8) de dimensión (rows, cols).
        Si es None, se genera un estado aleatorio con densidad ~0.3.
    """

    def __init__(self, rows: int, cols: int, initial_state=None):
        self.rows = rows
        self.cols = cols

        if initial_state is not None:
            assert initial_state.shape == (rows, cols), (
                f"initial_state debe tener forma ({rows}, {cols})"
            )
            self.grid = initial_state.astype(np.uint8)
        else:
            rng = np.random.default_rng()
            self.grid = rng.choice([0, 1], size=(rows, cols),
                                   p=[0.7, 0.3]).astype(np.uint8)

        self.generation = 0

    # ------------------------------------------------------------------
    def step(self) -> None:
        """Avanza una generación según las reglas de Conway."""
        neighbors = convolve2d(self.grid, _KERNEL, mode="same", boundary="wrap")
        # Supervivencia: viva con 2 o 3 vecinos  |  Reproducción: muerta con 3
        survive = (self.grid == 1) & ((neighbors == 2) | (neighbors == 3))
        born    = (self.grid == 0) & (neighbors == 3)
        self.grid = (survive | born).astype(np.uint8)
        self.generation += 1

    # ------------------------------------------------------------------
    def run(self, steps: int) -> None:
        """Ejecuta *steps* generaciones consecutivas."""
        for _ in range(steps):
            self.step()

    # ------------------------------------------------------------------
    def get_state(self) -> np.ndarray:
        """Devuelve una copia del estado actual del tablero."""
        return self.grid.copy()

    # ------------------------------------------------------------------
    def place_pattern(self, pattern_name: str, row: int = 1, col: int = 1) -> None:
        """
        Inserta un patrón clásico en la posición indicada.

        Parámetros
        ----------
        pattern_name : str
            Nombre del patrón (ver PATTERNS).
        row, col : int
            Esquina superior izquierda donde se coloca el patrón.
        """
        if pattern_name not in PATTERNS:
            raise ValueError(f"Patrón desconocido: {pattern_name}. "
                             f"Disponibles: {list(PATTERNS)}")
        pat = PATTERNS[pattern_name]
        pr, pc = pat.shape
        self.grid[row:row+pr, col:col+pc] = pat

    # ------------------------------------------------------------------
    def reset(self, initial_state=None) -> None:
        """Reinicia el tablero (aleatorio o con estado provisto)."""
        self.__init__(self.rows, self.cols, initial_state)


# ---------------------------------------------------------------------------
# Núcleo Numba (compilado JIT en primer uso)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _step_numba(grid: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """
    Calcula una generación del Juego de la Vida usando Numba con
    paralelización por filas (prange).  La grilla es toroidal (wrap).
    """
    new_grid = np.empty_like(grid)
    for r in prange(rows):
        for c in range(cols):
            # Índices de vecinos con frontera toroidal
            r0 = (r - 1) % rows
            r1 = (r + 1) % rows
            c0 = (c - 1) % cols
            c1 = (c + 1) % cols

            n = (grid[r0, c0] + grid[r0, c] + grid[r0, c1] +
                 grid[r,  c0]               + grid[r,  c1] +
                 grid[r1, c0] + grid[r1, c] + grid[r1, c1])

            alive = grid[r, c]
            if alive:
                new_grid[r, c] = np.uint8(1) if (n == 2 or n == 3) else np.uint8(0)
            else:
                new_grid[r, c] = np.uint8(1) if n == 3 else np.uint8(0)
    return new_grid


class GameOfLifeNumba(GameOfLife):
    """
    Juego de la Vida de Conway — versión acelerada con Numba (JIT + parallel).

    Hereda de GameOfLife; sólo sobreescribe step() para usar el kernel JIT.
    El primer llamado a step() incurre en latencia de compilación (~1-2 s);
    las ejecuciones posteriores son significativamente más rápidas.
    """

    def step(self) -> None:
        """Avanza una generación usando el kernel Numba paralelo."""
        self.grid = _step_numba(self.grid, self.rows, self.cols)
        self.generation += 1


# ---------------------------------------------------------------------------
# Utilidades de benchmarking
# ---------------------------------------------------------------------------

def benchmark(cls, grid_size: int, steps: int = 10,
              repeats: int = 3) -> float:
    """
    Mide el tiempo promedio por paso para una implementación dada.

    Parámetros
    ----------
    cls : GameOfLife | GameOfLifeNumba
    grid_size : int
        La grilla será grid_size × grid_size.
    steps : int
        Pasos por repetición.
    repeats : int
        Número de mediciones independientes.

    Retorna
    -------
    float
        Tiempo promedio en segundos por paso.
    """
    times = []
    for _ in range(repeats):
        gol = cls(grid_size, grid_size)
        # Calentar Numba si aplica (no se cuenta en el benchmark)
        if cls is GameOfLifeNumba:
            gol.step()
            gol.generation = 0

        t0 = time.perf_counter()
        gol.run(steps)
        elapsed = time.perf_counter() - t0
        times.append(elapsed / steps)

    return float(np.mean(times))
