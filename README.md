# Contrato de apuesta: IA abierta + física en hierro modesto

Experimento controlado y reproducible para medir si un **Fourier Neural Operator (FNO) ligero**
puede cumplir **≥ 4 de los 5 hitos** del contrato en un hardware modesto, sin ROCm moderno,
sin CUDA, sin APIs cerradas y sin bajar la resolución del baseline.

## Hardware fijo (innegociable)

| Componente | Especificación |
|-----------|----------------|
| CPU | AMD Ryzen 5 3400G (4c / 8t, Zen+) |
| RAM | 16 GB DDR4 |
| GPU | Radeon RX 560 (GCN 4.0, ~112 GB/s). **Sin ROCm moderno** |
| Cómputo permitido | CPU (PyTorch CPU + Numba) o Vulkan compute |

Toda la ejecución de este repositorio usa **CPU** (`torch` CPU + `numba` JIT).
`vram_peak_mb` se registra explícitamente como `null`.

## Decisión: Opción A (térmica + cambio de fase Stefan / entalpía 2D)

**Elegimos la Opción A**, formulación de **entalpía 2D** para difusión térmica con cambio de fase
(Stefan), sobre la Opción B (MPM/FEM elasto-plástico).

### Justificación (por qué favorece a un FNO ligero)

1. **Malla regular y campo escalar suave**: el FNO está diseñado para operadores sobre dominios
   regulares con FFT. La formulación de entalpía mantiene la interfaz de fase *implícita* en una
   malla fija, sin remallado ni seguimiento de frontera. La solución es un campo continuo
   `T(x,y,t)` con frentes difusos, exactamente el régimen donde un FNO con pocos modos
   representación espectral eficiente.
2. **El baseline es intrínsecamente costoso por CFL, no por falta de optimización**: el solver
   explícito requiere `dt ≤ dx²/(4·k_max)` (~7e-6 en 128×128). Avanzar una ventana de
   `save_every = 200` pasos exige 200 barridos completos de la malla, mientras que el FNO
   realiza **una única pasada forward** para esa misma ventana. Esto produce aceleración real
   ≥5× *sin recortar resolución ni dominio*: ambos corren en 128×128 y avanzan exactamente el
   mismo tiempo físico. En la Opción B, en cambio, un MPM/FEM eficiente con SovD/vectorización
   reduce esa brecha y el surrogado debe lidiar con geometría paramétrica, partículas/desplazamientos,
   contacto y discontinuidades de fractura, que un FNO de `width=16, modes=8` no representa bien.
3. **Conservación verificable y barata**: con la formulación de entalpía se puede computar el
   balance energético exacto (`ΔE - Q_frontera`), permitiendo un Hito #5 riguroso y no decorativo.
   En MPM/FEM elasto-plástico con fractura, la conservación y la ausencia de "óptimos alucinados"
   son mucho más difíciles de auditar.
4. **Presupuesto de memoria predecible**: 128×128 en `float64` para el baseline y `float32`
   para el FNO (~100k parámetros) mantienen el RSS pico muy por debajo de los 16 GB (~0.7 GB
   en entrenamiento), con margen para la corrida de estabilidad ≥10 min sin thrashing.

Se descarta 3D: en 128³ el baseline y el entrenamiento excederían el presupuesto de tiempo y
memoria de este rig, sin aportar evidencia adicional para el contrato.

## Arquitectura del surrogado

`surrogate/fno2d.py` → `FNO2D` (implementación propia, pesos abiertos, sin dependencias pesadas):

- **Entrada (4 canales)**: `[T, φ, x, y]` donde `φ = fracción líquida ∈ [0,1]` y `(x,y)` coordenadas normalizadas.
- **Formulación residual**: predice `ΔT` y devuelve `T_next = T + ΔT`.
  Esto inicializa el modelo cerca de la identidad, reduce la cantidad de datos necesaria y
  estabiliza rollouts autorregresivos largos.
- **Bloques**: `lift (1×1) → 3 × [SpectralConv2d(8,8) + Conv1×1 + GroupNorm + GELU] → proj → ΔT`.
- **Hiperparámetros**: `modes1=modes2=8`, `width=16`, `n_layers=3`.
- **Parámetros**: 99 585 (≈0.4 MB en float32).
- **Dispositivo**: CPU (PyTorch CPU, `torch.fft.rfft2`).

### Co-diseño (Hito #3)

La línea base humana es una receta estándar de FNO (`modes=12, width=20, n_layers=4`,
sin formulación residual, 463 181 parámetros). El diseño co-optimizado añade residual +
modos/width/layers ajustados al hardware, entrenados con **el mismo dataset, mismos epochs y
misma seed**, y se compara en la frontera de Pareto (error L₂ vs latencia).

## Estructura de directorios (obligatoria en AGENTS.md)

```
├── AGENTS.md
├── rules.md
├── README.md
├── documentacion.md
├── configs/       # seeds, resoluciones, dominios, hiperparámetros
├── baseline/      # solver numérico limpio y optimizado (Numba JIT)
├── surrogate/     # FNO2D ligero, dataset y entrenamiento
├── benchmarks/    # comparación pareada wall-clock + accuracy + harness de 5 hitos
├── telemetry/     # recolección de RSS, VRAM, p95/p99, 1% lows + JSONL
├── validation/    # suite OOD + checks de conservación
├── logs/          # logs JSONL congelados
└── scripts/       # utilidades de medición y reportes
```

## Instalación rápida

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Verificaciones mínimas:

```bash
.venv/bin/python -c "import torch, numba, numpy, psutil; print(torch.__version__, numba.__version__)"
```

## Reproducción completa (seed 42)

```bash
# 1) Datos (baseline numérico genera pares de entrenamiento / validación / test ID / OOD)
.venv/bin/python scripts/generate_data.py --config configs/default.json

# 2) Entrenamiento del FNO ligero
.venv/bin/python scripts/train_fno.py --config configs/default.json --out logs/train.jsonl

# 3) Evaluación pareada + OOD
.venv/bin/python benchmarks/evaluate.py --config configs/default.json --out logs/eval.jsonl

# 4) Benchmark pareado wall-clock (reporte en reports/benchmark_report.json)
.venv/bin/python benchmarks/run_benchmarks.py --config configs/default.json --out logs/benchmarks.jsonl

# 5) Harness automático de los 5 hitos (incluye estabilidad ≥600 s)
.venv/bin/python benchmarks/milestone_harness.py --config configs/default.json --out logs/milestones.jsonl
```

Para un smoke test rápido (~30 s, 64×64) usar `configs/quick.json` y
`--data-dir data_quick --model-dir models_quick` donde aplicable.

## Cómo se mide cada hito

| # | Hito | Comando / función | Criterio |
|---|------|-------------------|----------|
| 1 | Aceleración real | `milestone_harness.py:hito1_speedup` / `run_benchmarks.py` | `mean(baseline_wall / surrogate_wall) ≥ 5×` en 128×128, mismo horizonte (20 ventanas × 200 pasos = 4000 pasos) |
| 2 | Generalización OOD | `milestone_harness.py:hito2_ood` | L₂ medio ≤ 0.20 y máximo ≤ 0.50 en régimen de parámetros desplazado, sin blow-up |
| 3 | Co-diseño con IA | `milestone_harness.py:hito3_codesign` | ablation arquitectónica **pareada** (mismo seed, orden de datos, epochs, optimizador): ≥20% menor L₂ que el FNO estándar y latencia ≤1.5× |
| 4 | Estabilidad de memoria | `milestone_harness.py:hito4_stability` | ≥600 s sin OOM/thrashing, crecimiento RSS < 500 MB, con p95/p99/1% lows |
| 5 | Sanidad física | `milestone_harness.py:hito5_physical_sanity` | finito, cotas T y φ, gradiente izq>der, **balance de entalpía `<25%` con la misma fórmula que el baseline** |

El contrato se gana si **≥4 de 5** y **obligatoriamente #1 y #5**.
El reporte agregado se escribe en `reports/` para los logs canónicos (`--out logs/...`)
y **junto al `--out`** para cualquier carpeta de prueba aislada, de modo que un smoke test
nunca pueda sobrescribir la evidencia canónica (`telemetry/logger.py:report_path_for`).

**Métrica de conservación unificada** (`baseline/stefan_2d.py:enthalpy_balance_residual`):
`|(E_N − E_0) − Q_frontera| / (|E_0| + |Q_frontera|)`, donde `E = ∫ H(T) dΩ` incluye el
calor latente vía `φ` y `Q_frontera` se integra por trapecio sobre snapshots consecutivos.
Se aplica **exactamente la misma función** a las secuencias `T` del baseline y del surrogado
en los Hitos #1, #5, `run_benchmarks.py` y `validation/checks.py`. La deriva de `sum(T)` se
reporta solo como información, nunca como criterio de conservación.

## Formato de logs (congelado antes de entrenar)

JSONL, una línea por corrida, definido en `AGENTS.md` e implementado en `telemetry/logger.py`:

```json
{
  "commit": "...",
  "seed": 42,
  "option": "A",
  "mode": "baseline|surrogate|surrogate_train|ood_eval|codesign_ablation|stability|sanity|milestone_summary",
  "wall_clock_s": 12.34,
  "rss_peak_mb": 1840,
  "vram_peak_mb": null,
  "p95_step_ms": 3.2,
  "p99_step_ms": 4.1,
  "one_percent_low_ms": 5.8,
  "l2_error": 0.012,
  "conservation_residual": 1.4e-6,
  "notes": "..."
}
```

- `rss_peak_mb`: pico de RSS del proceso + hijos muestreado cada 0.05–1 s vía `psutil`.
- `p95_step_ms`, `p99_step_ms`: percentiles de duración por paso (o por época/iteración).
- `one_percent_low_ms`: media del 1% de pasos más lentos (peor caso).
- `check_memory_or_fail()` aborta con `MemoryError` si RSS > 14 000 MB: **sin OOM silencioso ni swap eterno**.

## Reproducción exacta de la evidencia (commit congelado)

Toda la evidencia canónica vive en **`logs/*.jsonl`** y **`reports/*.json`** y comparte
**un único commit de código** y **`seed=42`**, registrados en cada línea JSONL y en cada
reporte. Ese commit es el padre del commit de evidencia (`git rev-parse HEAD^`), ya que
por construcción un commit no puede contener el SHA de su propio contenido. Verificar:

```bash
git clone https://github.com/srwangcr/newgenphisycs.git pyshicsnewgen
cd pyshicsnewgen
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
git checkout "$(python -c 'import json;print(json.load(open("reports/milestone_report.json"))["commit"])')"
.venv/bin/python scripts/generate_data.py --config configs/default.json
.venv/bin/python scripts/train_fno.py --config configs/default.json --out logs/train.jsonl
.venv/bin/python benchmarks/milestone_harness.py --config configs/default.json --out logs/milestones.jsonl
```

> El Hito 4 dura ≥600 s: dar al menos 15 min de timeout. Para comprobación rápida usar
> `--skip-stability` (no válido para el contrato). Los reportes de prueba aislada se escriben
> junto a su propio `--out` y nunca sobrescriben `reports/`.

## Estado y evidencia (5/5, commit `86d3dad`, seed 42)

| # | Hito | Resultado medido |
|---|------|------------------|
| 1 | Aceleración real | **5.71×** media en harness (4.75–6.40×, 5 corridas); **6.30×** en `run_benchmarks.py`; L₂ final 0.0203 ✅ |
| 2 | Generalización OOD | ID 0.00588 (máx 0.02379); OOD 0.03437 (máx 0.11035) ✅ |
| 3 | Co-diseño pareado | 99 585 params / 10.1 ms / L₂ 0.00596 / 98.6 s vs humana 463 181 params / 21.7 ms / L₂ 0.01254 / 197.2 s ✅ |
| 4 | Estabilidad | 600.09 s, 455 iteraciones, RSS pico 727.4 MB, crecimiento 0.031 MB ✅ |
| 5 | Sanidad física | balance entalpía surrogado 0.2379 (<0.25) vs baseline 4.34e-5 (paso a paso 2.56e-17); φ∈[0,1], finito ✅ |

Toda la evidencia está en `logs/*.jsonl` y `reports/*.json` con un único `commit` y `seed=42`.
Detalles, ruido de CPU y límites de la conservación en `documentacion.md` §9. Auditoría:

```bash
.venv/bin/python scripts/report.py
```
