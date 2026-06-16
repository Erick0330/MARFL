# MARFL — Multi-Aggregation Robust Federated Learning

> Operador de agregación robusto, dinámico y multietapa para aprendizaje federado, resistente a ataques adversarios.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![Framework: FLEXible](https://img.shields.io/badge/Framework-FLEXible-orange.svg)](https://github.com/FLEXible-FL/FLEXible)

**MARFL** (*Multi-Aggregation Robust Federated Learning*) es un nuevo operador de agregación para aprendizaje federado que **combina varias reglas de agregación robustas** en lugar de depender de una sola. En vez de aplicar un único filtro durante todo el entrenamiento, MARFL adapta su estrategia a lo largo de las rondas y encadena varios mecanismos de defensa, buscando un mejor compromiso entre robustez frente a ataques y calidad del modelo global.

Este repositorio contiene la implementación de MARFL y todo el código necesario para reproducir los experimentos del trabajo de diploma asociado. Está construido sobre el framework de aprendizaje federado [**FLEXible**](https://github.com/FLEXible-FL/FLEXible).

---

## 🧠 ¿Cómo funciona MARFL?

MARFL organiza la defensa en **dos ejes**:

### Eje temporal (entre rondas): dos fases
El entrenamiento se divide en dos fases según una **fracción de transición** configurable (por defecto, el 50 % de las rondas):

| Fase | Rondas | Estrategia |
|------|--------|------------|
| **Fase 1 — Agregación robusta** | 0 % → transición | **Multi-Krum estricto**: filtrado geométrico fuerte que descarta las actualizaciones más alejadas para arrancar el modelo de forma segura. |
| **Fase 2 — Agregación combinada** | transición → 100 % | **Pipeline de 3 etapas** que combina varios operadores (ver abajo). |

### Eje espacial (dentro de cada ronda de la Fase 2): pipeline de 3 etapas
En cada ronda de la Fase 2, las actualizaciones de los clientes atraviesan en cascada tres filtros complementarios:

1. **Krum macro** — pre-filtrado geométrico que excluye los vectores más anómalos.
2. **Trimmed Mean micro** — poda dimensional que recorta los extremos coordenada a coordenada.
3. **Momentum por coseno** — ponderación inercial que atenúa las actualizaciones cuya dirección (similitud de coseno) se desvía de la tendencia histórica.

La idea central es que **ningún operador robusto es universalmente óptimo**: encadenarlos permite cubrir distintos tipos de manipulación (escalado de pesos, envenenamiento de etiquetas, ataques geométricos, etc.).

---

## 📂 Estructura del repositorio

```
marfl-repo/
├── marfl/                       # ⭐ Operador MARFL (aporte de este trabajo)
│   ├── config.py                #    MARFLConfig: todos los parámetros
│   ├── aggregator.py            #    Orquestación y selección de fase por ronda
│   ├── phases.py                #    Configuraciones predefinidas (default/aggressive/relaxed)
│   └── pipeline.py              #    Las 3 etapas: Krum macro, Trimmed Mean micro, momentum
│
├── flex/                        # Framework FLEXible (vendorizado, AGPL-3.0 — DaSCI/UGR)
├── flexclash/                   # Extensión FLEX-Clash: defensas y ataques (AGPL-3.0)
│
├── benchmark_marfl.py           # Compara MARFL vs baselines en múltiples ataques → CSV
├── main_marfl.py                # Entrenamiento federado simple con MARFL (MNIST)
│
├── process_data.py              # Carga y partición federada (horizontal) de los datos
├── networks_models.py           # Definición de los modelos (CNN, etc.)
├── networks_execution.py        # Configuración de entrenamiento/optimizador
├── globals_for_inference.py     # Variables auxiliares
│
├── my_poison_attacks/
│   └── dirty_label.py           # Ataque de envenenamiento por inversión de etiquetas
├── my_models_attacks/
│   └── param_manipulated_attacks.py   # Ataques de manipulación de parámetros (scaling, etc.)
│
├── marfl_doe.ipynb              # Diseño de experimentos (DOE) para ajustar parámetros
├── marfl_sensitivity_scaling.ipynb    # Análisis de sensibilidad ante el ataque de escalado
├── marfl_colab.ipynb            # Versión lista para Google Colab
│
├── requirements.txt
├── LICENSE                      # AGPL-3.0
└── NOTICE.md                    # Atribución de terceros (FLEX)
```

---

## ⚙️ Instalación

Requiere **Python 3.9+**. Se recomienda un entorno virtual:

```bash
git clone <URL-de-este-repo>
cd marfl-repo

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install -r requirements.txt
```

> `flex/` y `flexclash/` ya vienen incluidos como módulos locales, **no** se instalan con pip.
> El conjunto de datos **MNIST** se descarga automáticamente la primera vez que se ejecuta.

---

## 🚀 Uso

### 1. Entrenamiento simple con MARFL
Entrena un modelo federado en MNIST (20 clientes, 25 rondas) usando la agregación MARFL:

```bash
python main_marfl.py
```

### 2. Benchmark completo (MARFL vs estado del arte)
Evalúa **7 escenarios de ataque × 7 operadores de agregación** y guarda los resultados en `benchmark_results.csv`:

```bash
python benchmark_marfl.py
```

- **Operadores comparados:** `fed_avg`, `median`, `trimmed_mean`, `multikrum`, `bulyan`, `central_dp`, **`MARFL`**.
- **Ataques evaluados:** `no_attack`, `scaling`, `trim`, `krum`, `min_max`, `min_sum`, `label_flipping`.
- **Configuración por defecto:** 20 clientes (10 por ronda), 25 rondas, 4 clientes maliciosos.

### 3. Notebooks
- `marfl_doe.ipynb` — diseño de experimentos factorial para hallar la configuración óptima de los parámetros.
- `marfl_sensitivity_scaling.ipynb` — estudio de sensibilidad frente al ataque de escalado.
- `marfl_colab.ipynb` — variante preparada para ejecutarse en Google Colab.

---

## 🔧 Parámetros (`MARFLConfig`)

Todo el comportamiento de MARFL se controla desde `marfl/config.py`:

| Parámetro | Por defecto | Descripción |
|-----------|:-----------:|-------------|
| `n_rounds` | 50 | Rondas totales de entrenamiento federado. |
| `n_nodes` | 20 | Número de clientes en la federación. |
| `transition_fraction` | 0.5 | Fracción de rondas tras la cual se pasa de la Fase 1 a la Fase 2. |
| `phase1_f` | 1 | Clientes bizantinos asumidos por Multi-Krum (Fase 1). |
| `phase1_m` | 5 | Clientes seleccionados por Multi-Krum (Fase 1). |
| `macro_f` | 1 | Clientes bizantinos asumidos en el filtro Krum macro (Etapa 1). |
| `macro_exclude` | 2 | Clientes más alejados a excluir en la Etapa 1. |
| `micro_trim_proportion` | 0.1 | Fracción recortada en cada extremo (Trimmed Mean, Etapa 2). |
| `momentum_beta` | 0.6 | Factor de suavizado de la media móvil del momentum (Etapa 3). |
| `momentum_min_alignment` | 0.1 | Umbral mínimo de similitud de coseno para aceptar una actualización. |
| `min_clients_for_krum` | 4 | Mínimo de clientes para usar selección basada en Krum. |

Ejemplo de uso programático:

```python
from marfl import MARFLConfig, set_marfl_config

config = MARFLConfig(n_rounds=25, n_nodes=20, transition_fraction=0.5, macro_f=4)
set_marfl_config(config)
```

---

## 📜 Atribución

> **Licencia del repositorio:** pendiente de definir.

Este repositorio incluye el framework **FLEXible** y su extensión **FLEX-Clash** (carpetas `flex/` y `flexclash/`), desarrollados por el **Instituto Andaluz Interuniversitario en Ciencia de Datos e Inteligencia Computacional (DaSCI)** de la Universidad de Granada y licenciados bajo **AGPL-3.0**. Se conservan sus avisos de copyright (ver [`NOTICE.md`](NOTICE.md)). Téngase en cuenta dicha licencia al reutilizar o redistribuir este código.

- FLEXible: https://github.com/FLEXible-FL/FLEXible
- FLEX-Clash: https://github.com/FLEXible-FL/flex-clash

---

## 🎓 Contexto académico

Este código forma parte de un trabajo de diploma sobre **seguridad en el aprendizaje federado** y el diseño de operadores de agregación robustos frente a ataques adversarios. El aporte original es el operador **MARFL** (carpeta `marfl/`); el resto del código da soporte a los experimentos de validación.
