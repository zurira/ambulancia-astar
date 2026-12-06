# ambulancia-astar

Implementación de ruteo de ambulancias con A\* y landmarks (ALT) en Python 3.11+.

## Estructura

```
core/           # Modelos de datos, generador, búsqueda, heurísticas, landmarks, métricas
gui/            # Interfaz gráfica (Pygame)
experiments/    # Suite de experimentos y resultados (CSV, gráficas)
tests/          # Pruebas con pytest
```

## Instalación

```bash
pip install -r requirements.txt
```

## Pruebas

```bash
pytest
```

## Uso rápido

```python
from core.generator import generate_scenario, generate_queries
from core.search import search

scenario = generate_scenario("facil", seed=1000)
queries  = generate_queries(scenario, n=30, seed=2000)
sol      = search("astar_lr", scenario, queries[0])
print(sol.cost, sol.expanded)
```

## Interfaz gráfica

```bash
python -m gui.app
```

## Experimentos

```bash
python experiments/run_experiments.py
```
