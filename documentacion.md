# Documentación técnica completa — Contrato de apuesta: IA abierta + física en hierro modesto

Este documento describe el experimento en detalle, la justificación de decisiones, el
procedimiento exacto de reproducción desde cero en el hardware fijo, el formato de logs,
la interpretación de resultados y las limitaciones conocidas.

---

## 1. El contrato

Fuente de verdad: `AGENTS.md` y `rules.md` (este último tiene prioridad en caso de conflicto).

**Hipótesis**: un modelo abierto ligero (FNO) puede acelerar un solver físico clásico en
hardware modesto sin perder sanidad física ni generalización, frente a un baseline limpio
y optimizado en el **mismo dominio y resolución**.

| # | Hito | Métrica mínima | Evidencia en este repo |
|---|------|----------------|------------------------|
| 1 | Aceleración real | ≥ 5× wall-clock vs baseline optimizado (mismo dominio/resolución) | `benchmarks/run_benchmarks.py`, `milestone_harness.py:hito1_speedup`, `reports/benchmark_report.json` |
| 2 | Generalización OOD | L₂ acotado en casos no vistos, sin blow-up | `milestone_harness.py:hito2_ood`, `data/test_ood.npz` |
| 3 | Co-diseño con IA | Mejora de frontera de Pareto vs línea base humana, mismo presupuesto | `milestone_harness.py:hito3_codesign` |
| 4 | Estabilidad de memoria | ≥ 10 min sin thrashing | `milestone_harness.py:hito4_stability`, `telemetry/logger.py` |
| 5 | Sanidad física | Sin violaciones groseras de conservación ni óptimos alucinados | `milestone_harness.py:hito5_physical_sanity`, `baseline/stefan_2d.py:energy_residual` |

**Regla de victoria**: ≥ 4 de 5, con **#1 y #5 obligatorios**.

**Hardware fijo**: AMD Ryzen 5 3400G (4c/8t Zen+), 16 GB DDR4, Radeon RX 560 (GCN 4.0,
sin ROCm moderno). Todo se ejecuta en CPU: PyTorch CPU + Numba JIT. No se usan CUDA,
ROCm ni APIs cerradas. `vram_peak_mb = null` en todos los registros.

---

## 2. Elección de fenómeno: Opción A

Se eligió **Opción A: difusión térmica 2D + cambio de fase mediante formulación de entalpía
(Stefan)** frente a la Opción B (MPM/FEM elasto-plástico con fractura).

### 2.1 Por qué la Opción A favorece a un FNO ligero

1. **El FNO es un operador espectral sobre mallas regulares**. La entalpía formula el cambio
   de fase sin mover la malla: la interfaz sólido/líquido emerge como región mushy donde
   `φ = (T - T_sol)/(T_liq - T_sol) ∈ [0,1]`. No hay remallado, partículas ni malla
   adaptativa que codificar en tensores.
2. **Suavidad y baja dimensionalidad intrínseca**. El campo `T(x,y,t)` está gobernado por
   difusión; su contenido espectral se concentra en pocos modos. Un FNO con `modes=8` y
   `width=16` captura la dinámica con ~100k parámetros, frente a los cientos de miles o
   millones que exigiría una geometría con fracturas.
3. **Asimetría de coste legítima (CFL)**. El baseline explícito está limitado por
   `dt ≤ dx²/(4·k_max)`: en 128×128 con `k_max = 1.7`, `dt ≤ 9.1e-6`, y usamos
   `dt = 7e-6`. Cada ventana de guardado (`save_every = 200` pasos = `1.4e-3` de tiempo
   físico) cuesta 200 actualizaciones completas de 128×128 (~62 ms en este CPU), mientras
   que una pasada forward del FNO cuesta ~10 ms y predice la misma ventana. La ventaja
   ≥5× es **física y algorítmica**, no un artefacto de haber degradado el baseline.
4. **Conservación auditable**. En la formulación de entalpía, la energía total
   `E = ∫ H dΩ` satisface `dE/dt = Q_frontera` (flujo neto por los bordes de Dirichlet),
   con top/bottom aislados (Neumann). Esto permite un Hito #5 cuantitativo:
   `residual = |ΔE - ∫Q dt| / (|E₀| + |Q|)` ≈ `1e-16` en el baseline.
5. **Memoria y estabilidad**. El dataset completo ocupa ~11 MB en disco, el modelo ~0.4 MB
   y el RSS pico de entrenamiento ronda ~0.7 GB. La corrida de 10 minutos no tiene
   presión de memoria ni riesgo de swap.

### 2.2 Por qué no Opción B

MPM/FEM elasto-plástico con deformación y fractura introduce:
- geometrías paramétricas y topología cambiante (poco amigables para FFT periódica),
- fuertes discontinuidades y fenómenos de historia (plasticidad acumulada, daño),
- un baseline ya altamente optimizado (transferencia partícula–malla, SoA, SIMD) que
  reduces la brecha de wall-clock,
- métricas de conservación y "óptimos alucinados" mucho más difíciles de auditar.

Para un FNO de `width=16, modes=8` en 16 GB y sin GPU moderna, la probabilidad de
alcanzar ≥5× *y* mantener sanidad física es claramente menor que en la Opción A.

### 2.3 Por qué 2D y no 3D

En 128³ el baseline necesita ~2M celdas × miles de pasos y el entrenamiento multiplica
memoria y tiempo por ~128× respecto a 2D, superando el presupuesto de este rig. El
contrato no exige 3D ("2D o 3D"), y 2D permite ejecutar la suite completa incluyendo
la corrida de estabilidad de 10 minutos.

---

## 3. Modelo físico y baseline numérico

Archivo: `baseline/stefan_2d.py`.

### 3.1 ECUACIÓN y relaciones constitutivas

Dominio `Ω = [0,1] × [0,1]`, malla regular `nx × ny = 128 × 128`, `dx = dy = 1/127`,
`dt = 7e-6`, `nt = 4000`, `save_every = 200`.

```
∂H/∂t = ∇·(k(φ) ∇T)
φ = clip((T - T_sol) / (T_liq - T_sol), 0, 1)
H(T) = ρ [ (cp_s + φ (cp_l - cp_s)) T + L φ ]
k(φ) = k_s + φ (k_l - k_s)
```

Parámetros base: `ρ=1`, `cp_s=cp_l=1`, `k_s=k_l=1`, `L=0.3`,
`T_sol=-0.05`, `T_liq=0.05`, `T_left=1`, `T_right=-1`.

Condiciones de contorno:
- Izquierda (`i=0`): Dirichlet `T = t_left_hot`.
- Derecha (`i=nx-1`): Dirichlet `T = t_right_cold`.
- Arriba/abajo (`j=0, ny-1`): Neumann flujo nulo (copia de celda vecina).

Condición inicial: bloque caliente a la izquierda hasta `x_iface(y) = x0 + 0.03 sin(2πy)`,
suavizado 2 pasadas para evitar discontinuidades numéricas; luego se aplican BC y se
calcula `H` e `φ`.

### 3.2 Discretización e inversión entalpía → temperatura

- Volúmenes finitos explícitos con conductividad armónica promediada en caras
  (`k_face = 0.5(k_i + k_j)`), bucle interior compilado con `@njit(cache=True)` (Numba).
- Inversión analítica de `H → T` por tramos (sólido / mushy / líquido). Para
  `cp_s = cp_l` es lineal en la zona mushy; si difieren, se resuelve la raíz cuadrática
  correspondiente y se acota a `[T_sol, T_liq]`.
- Criterio CFL respetado incluso en el régimen OOD (`k ≤ 1.7`):
  `dt ≤ dx²/(4·1.7) = 9.12e-6 > 7e-6`.
- El flujo de frontera `boundary_heat_flux` se integra en cada paso para construir
  `Q_acum = ∫ Q_frontera dt` y verificar `|ΔE - Q_acum|`.

`run_baseline` devuelve snapshots de `T`, `φ`, energía total, tiempos por paso y flujo
acumulado. El warmup de compilación Numba se ejecuta **fuera** del cronometraje.

---

## 4. Surrogado: FNO2D ligero

Archivo: `surrogate/fno2d.py`.

```
Entrada x ∈ R^{B×4×H×W}: [T, φ, x_norm, y_norm]
h = Conv1x1(4 → 16)(x)
for 3 bloques:
    h = h + GELU(GroupNorm(Conv1x1(16→16) + SpectralConv2d(modes=8, width=16)(h)))
ΔT = Conv1x1(16 → 1)(GELU(Conv1x1(16→16)(h)))
Salida: T_next = T + ΔT        # formulación residual
```

- `SpectralConv2d` aplica `rfft2`, multiplica los modos de baja frecuencia por pesos
  complejos aprendibles (inicializados con `scale = 1/(in·out)`), rellena con ceros y
  aplica `irfft2`. Trunca a `min(modes, dim)` para ser robusto a resolución.
- `proj2` se inicializa con `std=1e-3` y bias 0 → el modelo arranca casi en la identidad,
  lo que estabiliza el entrenamiento y los rollouts autorregresivos.
- **99 585 parámetros** (~0.4 MB en float32). Entrenamiento en CPU con `AdamW`,
  `lr=1e-3`, `weight_decay=1e-4`, `CosineAnnealingLR`, `MSE`, `grad_clip=1.0`, 60 epochs,
  batch 8, `seed=42`.
- Rollout (`surrogate/predict.py`): cada inferencia predice una ventana de `save_every=200`
  pasos del baseline; se reimponen las BC de Dirichlet/Neumann en cada paso para evitar
  deriva de frontera, y se recalcula `φ`.

### 4.1 Generación de datos (`scripts/generate_data.py`, `surrogate/dataset.py`)

Para cada caso se muestrean parámetros físicos con `np.random.Generator(seed)`:
- **ID**: `t_left ∈ [0.7,1.1]`, `t_right ∈ [-1.1,-0.7]`, `x_iface ∈ [0.12,0.35]`,
  `L ∈ [0.22,0.38]`, `k ∈ [0.8,1.2]`.
- **OOD**: `t_left ∈ [1.1,1.4]`, `t_right ∈ [-1.4,-1.1]`, `x_iface ∈ [0.35,0.55]`,
  `L ∈ [0.38,0.55]`, `k ∈ [1.2,1.7]` (dentro de CFL, pero fuera del soporte de entrenamiento).

Se ejecuta **una** simulación baseline completa por caso y se extraen 6 pares
`(T_in, φ_in) → (T_out, φ_out)` separados por `pair_window=1` snapshot (200 pasos).
Splits: `train=12 casos (72 pares)`, `val=3 (18)`, `test_id=3 (18)`, `test_ood=3 (18)`.

---

## 5. Instalación y reproducción paso a paso

### 5.1 Clonar e instalar

```bash
git clone <URL_DEL_REPO> pyshicsnewgen
cd pyshicsnewgen
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

`requirements.txt`: `numpy>=1.26`, `numba>=0.59`, `torch>=2.2` (instalado con rueda CPU:
`.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`),
`psutil>=5.9`, `matplotlib>=3.8`, `pytest>=8.0`.

Comprobar que no se usa CUDA/ROCm:

```bash
.venv/bin/python -c "import torch; assert not torch.cuda.is_available(); print('CPU OK', torch.__version__)"
```

Fijar hilos para reproducibilidad de timings en el Ryzen 5 3400G:

```bash
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

### 5.2 Commits y seeds

Toda línea de log incluye `commit` (obtenido con `git rev-parse HEAD`, o `"nogit"` si el
directorio no es repo git) y `seed=42` (configurable en `configs/default.json`). Los
generadores aleatorios usan `seed`, `seed+1`, `seed+2`, `seed+3` para train/val/test_id/OOD.
**Para que el `commit` sea real, inicialice git y haga commit antes de correr los benchmarks**:
`git init && git add -A && git commit -m "contrato A: FNO2D ligero + baseline Stefan"`.

Toda la evidencia canónica en `logs/*.jsonl` y `reports/*.json` comparte **un único commit
de código**, registrado en cada línea JSONL y en cada reporte `.json`. Ese SHA corresponde al
árbol del código evaluado (`git rev-parse HEAD^` en el commit de evidencia); por construcción
un commit no puede registrar el SHA del commit que aún no existe. Para reproducir:

```bash
git checkout "$(python -c 'import json;print(json.load(open("reports/milestone_report.json"))["commit"])')"
```

`scripts/report.py` verifica automáticamente que todos los JSONL canónicos, `milestone_summary`
y los tres reportes `.json` compartan ese commit y `seed=42`, y aborta con error si no es así.

Secuencia completa en una sola línea de concepto (con ≥15 min de timeout para el Hito 4):

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python scripts/generate_data.py --config configs/default.json
.venv/bin/python scripts/train_fno.py --config configs/default.json --out logs/train.jsonl
.venv/bin/python scripts/run_baseline.py --config configs/default.json --out logs/baseline.jsonl
.venv/bin/python benchmarks/evaluate.py --config configs/default.json --out logs/eval.jsonl
.venv/bin/python benchmarks/run_benchmarks.py --config configs/default.json --out logs/benchmarks.jsonl
.venv/bin/python validation/checks.py --config configs/default.json --model models/fno2d_best.pt
.venv/bin/python benchmarks/milestone_harness.py --config configs/default.json --out logs/milestones.jsonl
.venv/bin/python scripts/report.py
```

### 5.3 Baseline

```bash
.venv/bin/python scripts/run_baseline.py --config configs/default.json --out logs/baseline.jsonl
```

Genera `logs/baseline.jsonl` y `data/baseline_result.npz`. Reporta wall-clock, RSS pico,
p95/p99/1% lows y `conservation_residual`.

### 5.4 Dataset + entrenamiento

```bash
.venv/bin/python scripts/generate_data.py --config configs/default.json
.venv/bin/python scripts/train_fno.py --config configs/default.json --out logs/train.jsonl
```

Guarda `models/fno2d_best.pt` (mejor val MSE) y `models/train_history.json`.

### 5.5 Evaluación pareada y OOD

```bash
.venv/bin/python benchmarks/evaluate.py --config configs/default.json --out logs/eval.jsonl
```

Reporta L₂ en ID y OOD, y una comparación pareada en el horizonte de 20 ventanas.

### 5.6 Benchmarks de los 5 hitos

```bash
# Benchmark pareado detallado (5 corridas + 1 warmup)
.venv/bin/python benchmarks/run_benchmarks.py --config configs/default.json --out logs/benchmarks.jsonl

# Suite de validación separada (conservación + OOD + rollout)
.venv/bin/python validation/checks.py --config configs/default.json --model models/fno2d_best.pt

# Harness completo de los 5 hitos (Hito 4 = 600 s por defecto)
.venv/bin/python benchmarks/milestone_harness.py --config configs/default.json --out logs/milestones.jsonl

# Resumen de logs y veredicto
.venv/bin/python scripts/report.py

# Variante rápida para desarrollo (omite la espera de 600 s)
.venv/bin/python benchmarks/milestone_harness.py --config configs/default.json --skip-stability \
    --stability-seconds 60 --out logs/milestones_quick_check.jsonl
```

Smoke test completo en 64×64 (~30 s):

```bash
.venv/bin/python scripts/generate_data.py --config configs/quick.json
.venv/bin/python scripts/train_fno.py --config configs/quick.json --data-dir data_quick \
    --model-dir models_quick --out logs/train_quick.jsonl
.venv/bin/python benchmarks/milestone_harness.py --config configs/quick.json \
    --model models_quick/fno2d_best.pt --out logs/milestones_quick.jsonl --skip-stability
```

---

## 6. Formato de logs y telemetría

Congelado en `AGENTS.md` **antes de entrenar** e implementado en `telemetry/logger.py`
(`JsonlLogger`, `TelemetryTracker`, `check_memory_or_fail`).

Campos obligatorios por línea JSONL:

| Campo | Significado |
|-------|-------------|
| `commit` | SHA de `git rev-parse HEAD` (`"nogit"` si no hay repo) |
| `seed` | Semilla fija del experimento |
| `option` | `"A"` |
| `mode` | `baseline`, `surrogate`, `surrogate_train`, `ood_eval`, `codesign_ablation`, `stability`, `sanity`, `milestone_summary` |
| `wall_clock_s` | Tiempo wall-clock de la corrida |
| `rss_peak_mb` | RSS pico del proceso + hijos (MB), muestreado vía `psutil` |
| `vram_peak_mb` | `null` (solo CPU) |
| `p95_step_ms` | Percentil 95 de la duración por paso (o época/iteración) |
| `p99_step_ms` | Percentil 99 |
| `one_percent_low_ms` | Media del 1% de pasos más lentos |
| `l2_error` | Error relativo L₂ (`‖pred-ref‖₂ / ‖ref‖₂`), `null` si no aplica |
| `conservation_residual` | Residual energético, `null` si no aplica |
| `notes` | Contexto (resolución, horizonte, speedup, criterio) |

`check_memory_or_fail(limit_mb=14000)` lanza `MemoryError` explícito si RSS supera
14 000 MB: **prohibido OOM silencioso y swap eterno** (rules.md #3 y #4).

Los archivos generados:
- `logs/baseline.jsonl`, `logs/train.jsonl`, `logs/eval.jsonl`, `logs/benchmarks.jsonl`,
  `logs/milestones.jsonl`.
- `reports/benchmark_report.json` (medias/desviaciones de 5 corridas pareadas).
- `reports/milestone_report.json` (veredicto de los 5 hitos y del contrato).

---

## 7. Interpretación de resultados y criterio de éxito

1. **Hito 1**: `speedup = mean(baseline_wall_clock / surrogate_wall_clock)` sobre las
   5 corridas pareadas, mismo dominio 128×128 y mismo horizonte físico
   (`20 ventanas × 200 pasos = 4000 pasos`, `t = 0.028`). Éxito si ≥ 5.0×.
   Ambos incluyen el mismo número de inferencias/pasos y las mismas BC; el baseline
   ya está compilado con Numba y hace warmup fuera del cronometraje.
2. **Hito 2**: se evalúa el modelo sobre `test_ood.npz` (régimen de `L`, `k`, temperaturas
   e interfaz desplazados). Se exige L₂ medio ≤ 0.20 y máximo ≤ 0.50, sin `NaN`/`Inf`.
3. **Hito 3 (ablation pareada, no descubrimiento automático)**: dentro del propio harness
   se entrenan **dos** arquitecturas con protocolo idéntico (`torch.manual_seed(seed)`,
   mismo `DataLoader` con `generator.manual_seed(seed)`, mismos epochs, `AdamW`,
   `CosineAnnealingLR`, `grad_clip=1.0`, mismos datos): co-diseñada (`modes=8, width=16,
   layers=3, residual=True`) vs receta humana estándar (`modes=12, width=20, layers=4,
   residual=False`). Se exige ≥20% menos L₂ con latencia ≤1.5× (mejora de Pareto).
   Esto demuestra co-diseño arquitectónico bajo presupuesto igual, **no** que un LLM
   descubriera la arquitectura automáticamente.
4. **Hito 4**: bucle de ≥600 s alternando rollouts del FNO y trozos del baseline,
   verificando RSS pico, crecimiento RSS (<500 MB) y p95/p99/1% lows en cada iteración.
5. **Hito 5**: checks de finitud, cotas físicas de `T`, `φ ∈ [0,1]`, gradiente
   izquierda>derecha, y **balance de entalpía** `<25%` calculado con la misma función
   que para el baseline: `|(E_N − E_0) − Q_frontera| / (|E_0| + |Q_frontera|)`,
   con `E = ∫ H(T) dΩ` (incluye calor latente) y `Q_frontera` integrado por trapecio.
   La deriva de `sum(T)` se reporta solo como dato informativo; **no** es un criterio
   de conservación porque ignora el calor latente y el flujo de borde.

**Unificación de la conservación (Hitos #1 y #5, `run_benchmarks.py`, `validation/checks.py`)**:
`baseline/stefan_2d.py:enthalpy_balance_residual(snaps_T, cfg, dt_window)` se aplica
idénticamente a la secuencia de snapshots `T` de ambos solvers. El residual paso a paso
del baseline (`energy_residual`, ~2.6e-17) se conserva como diagnóstico adicional en `notes`.

**Éxito del contrato**: `passed_count ≥ 4` **y** `hito1 == True` **y** `hito5 == True`,
registrado en `reports/milestone_report.json` para los logs canónicos (`--out logs/...`)
o en `<dir_de_--out>/milestone_report.json` para corridas aisladas. Si el contrato no se
cumple, el reporte lo declara explícitamente: no se inventan métricas alternativas (rules.md #12).

---

## 8. Limitaciones del hardware y posibles puntos de fallo

| Riesgo | Síntoma | Mitigación / diagnóstico |
|--------|---------|--------------------------|
| CFL violado al cambiar `nx`, `k` o `L` | `T` explota a `1e100+` en el baseline | Verificar `dt ≤ dx²/(4·k_max)` antes de correr; los configs incluidos lo satisfacen |
| Primer arranque de Numba | ~1–3 s de compilación | Warmup explícito fuera del cronometraje en `run_baseline` |
| Contención de hilos en 4c/8t | Variabilidad de p99 / 1% lows | Fijar `OMP_NUM_THREADS=4`, cerrar otros procesos, usar ≥5 corridas y media |
| Deriva en rollouts largos del FNO | Error L₂ creciente con el número de ventanas | Formulación residual + reimposición de BC; vigilar `conservation_residual` |
| OOM / swap en 16 GB | RSS creciente | `check_memory_or_fail` aborta >14 GB; dataset ≤11 MB, modelo <1 MB, RSS típico ~0.7 GB |
| Ausencia de GPU usable | PyTorch CPU lento al entrenar | Modelo deliberadamente compacto (99k params, FFT 128×128); no depende de ROCm/CUDA |
| Commit `"nogit"` | Logs sin SHA verificable | Inicializar git y hacer commit antes de generar logs definitivos (rules.md #14) |
| OOD fuera de rango CFL | Divergencia del baseline usado para etiquetas | Régimen OOD acotado a `k ≤ 1.7`, compatible con `dt=7e-6` |
| `blow-up` del FNO en OOD extremo | `NaN`/`Inf` en `T` | Hito 2 falla explícitamente; no se oculta con clip agresivo |

### Notas de honestidad

- El baseline **no** se ejecuta a menor resolución que el surrogado: ambos usan 128×128 y
  avanzan exactamente el mismo intervalo de tiempo físico.
- La aceleración proviene de que el FNO aprende el operador de una ventana completa de
  200 pasos CFL en una sola pasada; el coste de generación de datos y entrenamiento no se
  incluye en el Hito 1 (mide inferencia vs solver, tal como especifica el contrato), pero
  sí se registra en `logs/train.jsonl` para transparencia.
- No se utilizan pesos preentrenados externos ni APIs cerradas: los pesos se entrenan
  desde cero en este hardware con `seed=42`.

---

## 9. Resultados observados (commit `86d3dad`, seed 42)

Ejecutados en el rig fijo (Ryzen 5 3400G, 16 GB DDR4, RX 560 sin ROCm, cómputo CPU) con
`configs/default.json`. Toda la evidencia canónica está en `logs/*.jsonl` y `reports/*.json`,
con un único `commit=86d3dad86e5ac85deea8b5ae5c277650a3b99a32` y `seed=42`, verificado por
`scripts/report.py` (`INTEGRIDAD OK`). Ese SHA es el padre del commit de evidencia
(`git rev-parse HEAD^`), porque un commit no puede contener su propio SHA.

| # | Hito | Medición exacta (leída de `reports/`) | Veredicto |
|---|------|---------------------------------------|-----------|
| 1 | Aceleración real | **5.7096×** media en harness (4.75 / 5.92 / 5.91 / 5.57 / 6.40×, 5 corridas); **6.3049×** en `run_benchmarks.py`; L₂ final 0.0203 | ✅ |
| 2 | Generalización OOD | ID L₂ 0.00588 (máx 0.02379); OOD L₂ 0.03437 (máx 0.11035) | ✅ |
| 3 | Co-diseño pareado | co-diseñado 99 585 params / 10.1 ms / L₂ 0.00596 / 98.6 s vs humana 463 181 params / 21.7 ms / L₂ 0.01254 / 197.2 s (mismo seed, orden de datos, epochs y optimizador) | ✅ |
| 4 | Estabilidad de memoria | 600.09 s, 455 iteraciones, RSS pico 727.4 MB, crecimiento 0.031 MB, p95 1506 ms / p99 1685 ms / 1% low 1793 ms | ✅ |
| 5 | Sanidad física | balance entalpía surrogado **0.2379** vs baseline **4.34e-5** (paso a paso 2.56e-17); finito, φ∈[0,1], gradiente OK | ✅ |

`contract_pass: true` (**5/5**, con #1 y #5 obligatorios). Entrenamiento reproducible con
`generator` explícito: `best_val = 3.540485e-05`, RSS pico 674.0 MB.

**Notas de honestidad sobre la medición:**

- **Ruido de CPU**: el run 1 del Hito 1 dio 4.75× (0.226 s de surrogado vs ~0.18–0.20 s en
  los otros cuatro) por scheduling; la media de 5 corridas (5.71×) y la batería independiente
  de `run_benchmarks.py` (6.30×) superan el umbral de 5×. No se descartan corridas.
- **Conservación del surrogado**: `0.2379 < 0.25` cumple el criterio, pero queda cerca del
  umbral y es **~4 órdenes de magnitud peor** que el baseline snapshot-a-snapshot (`4.34e-5`,
  y `2.56e-17` paso a paso). El balance incluye calor latente y flujo de frontera, calculado
  con la misma función `enthalpy_balance_residual` para ambos solvers; la deriva informativa
  de `sum(T)` es `0.1558`.
- **Alcance del Hito 3**: es una ablation arquitectónica con presupuesto idéntico, **no**
  una prueba de descubrimiento automático por LLM. El checkpoint preentrenado se reporta
  separado (`0.00588`) y no decide el veredicto.
- **Cierre de auditoría**: se eliminó `test2/` (carpeta de pruebas que había generado
  confusión de SHAs), `train.py` fija `DataLoader(generator=...)`, `report_path_for` aísla
  los reportes de smoke tests, `validation_report.json` incluye `commit`/`seed` y
  `scripts/report.py` falla con `exit=1` si hay desfase entre logs, reports y `milestone_summary`.
