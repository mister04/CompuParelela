# Juego de la Vida de Conway — Tarea 1
**Curso:** Programación Paralela  
**Universidad:** LEAD University  
**Profesor:** Johansell Villalobos Cubillo  
**Fecha:** 2026-05-20

---

## Descripción

Implementación orientada a objetos del autómata celular de John H. Conway (1970),
con visualización de patrones clásicos y análisis de rendimiento empírico.
Incluye versión secuencial (NumPy/SciPy) y versión acelerada con **Numba JIT + paralelismo por filas**.

---

## Estructura del proyecto

```
conway/
├── game_of_life.py   # Clases GameOfLife y GameOfLifeNumba, función benchmark()
├── visualize.py      # Generación de capturas PNG y animaciones GIF
├── benchmark.py      # Medición de rendimiento y gráficas de complejidad
├── README.md
└── outputs/          # Archivos generados (PNG, GIF)
```

---

## Requisitos

```bash
pip install numpy scipy matplotlib numba pillow
```

- Python ≥ 3.10  
- Numba ≥ 0.59 (requiere LLVM compatible)  
- Pillow ≥ 9.0 (para exportar GIF)

---

## Cómo ejecutar

### 1. Simulación básica en Python

```python
from game_of_life import GameOfLife, GameOfLifeNumba, PATTERNS
import numpy as np

# --- Estado aleatorio ---
gol = GameOfLife(64, 64)
gol.run(100)
estado = gol.get_state()     # ndarray uint8 (64, 64)

# --- Estado inicial manual ---
inicial = np.zeros((32, 32), dtype=np.uint8)
gol2 = GameOfLife(32, 32, initial_state=inicial)
gol2.place_pattern("glider", row=5, col=5)
gol2.step()                  # una generación
gol2.run(20)                 # 20 generaciones

# --- Versión Numba ---
gol_nb = GameOfLifeNumba(256, 256)
gol_nb.run(50)
```

### 2. Generar visualizaciones

```bash
python visualize.py
```

Produce en `outputs/`:
- `pattern_<nombre>.png` — secuencia de 5 instantes para cada patrón clásico.
- `anim_<nombre>.gif`    — animación de la evolución.
- `random_grids.png`     — estado inicial vs. final en grillas 32×32, 128×128, 512×512.

### 3. Reproducir experimentos de rendimiento

```bash
python benchmark.py
```

Produce en `outputs/`:
- `benchmark_linear.png` — tiempo/paso vs. número de celdas (escala lineal).
- `benchmark_loglog.png` — ídem en escala log-log con curvas teóricas O(n), O(n log n), O(n²).
- `benchmark_speedup.png`— factor de aceleración Numba vs. NumPy por tamaño de grilla.

---

## Patrones clásicos disponibles

| Nombre       | Tipo             | Descripción                              |
|:-------------|:-----------------|:-----------------------------------------|
| `glider`     | Nave espacial    | Se desplaza en diagonal cada 4 gen.      |
| `blinker`    | Oscilador T=2    | Alterna horizontal/vertical.             |
| `toad`       | Oscilador T=2    | Oscilador de periodo 2.                  |
| `block`      | Estática         | Cuadrado 2×2 que no cambia.              |
| `beacon`     | Oscilador T=2    | Parpadeo en esquinas.                    |
| `r_pentomino`| Caótico          | Evolución larga antes de estabilizarse.  |
| `lwss`       | Nave espacial    | Light-weight spaceship.                  |

---

## Diseño de clases

```
GameOfLife
├── __init__(rows, cols, initial_state=None)
├── step()            → actualiza grilla (convolución SciPy)
├── run(steps)        → n iteraciones consecutivas
├── get_state()       → copia del estado actual (ndarray)
├── place_pattern(name, row, col)
└── reset(initial_state=None)

GameOfLifeNumba(GameOfLife)
└── step()            → sobreescribe con kernel @njit(parallel=True)
```

---

## Complejidad empírica

La complejidad teórica del algoritmo es **O(n)** donde `n = filas × columnas`,
ya que cada celda se actualiza exactamente una vez por generación con un
número constante de operaciones (8 vecinos).

Los experimentos empíricos confirman este comportamiento: la gráfica log-log
muestra una pendiente cercana a 1 para ambas implementaciones, consistente
con O(n) lineal.

**Observaciones de escala:**
- NumPy/SciPy usa `convolve2d` vectorizado; eficiente hasta grillas de ~512×512.
- A partir de 1024×1024 (~1M celdas), Numba muestra ventaja apreciable gracias
  a la paralelización por filas con `prange`.
- El cuello de botella principal a tamaños grandes es el acceso a memoria (cache misses),
  no el cómputo en sí.

---

## Notas de implementación

- **Frontera toroidal** (wrap): las celdas del borde consideran el lado opuesto
  como vecino, evitando efectos de borde artificiales.
- El primer llamado a `GameOfLifeNumba.step()` incurre en latencia de compilación
  JIT (~1-2 s); las ejecuciones posteriores son significativamente más rápidas.
- Todos los cálculos usan `dtype=np.uint8` para minimizar uso de memoria.
