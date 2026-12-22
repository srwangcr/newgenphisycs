# AGENTS.md — Contrato de apuesta: IA abierta + física en hardware modesto

## Resumen del proyecto

Este repositorio implementa un experimento controlado y reproducible para validar (o refutar) el leverage real de modelos abiertos + co-diseño en un hardware de gama baja:

- CPU: AMD Ryzen 5 3400G (4 núcleos / 8 hilos Zen+, 16 GB DDR4)
- GPU: Radeon RX 560 (GCN 4.0, ~112 GB/s). Sin soporte ROCm moderno.
- Cómputo permitido: CPU o Vulkan / compute shaders únicamente.

El objetivo no es "demo bonita". Es medir de forma rigurosa si un surrogado abierto puede cumplir los hitos del contrato.

## Fenómenos permitidos (elegir uno)

- **Opción A**: Difusión térmica + cambio de fase (Stefan / método de entalpía) en 2D o 3D.
- **Opción B**: Mecánica de sólidos — MPM o FEM elasto-plástico con deformación y fractura/flujo en geometrías paramétricas.

## Estructura de directorios obligatoria

├── AGENTS.md
├── rules.md
├── README.md
├── configs/               # seeds, resoluciones, dominios, hiperparámetros
├── baseline/              # solver numérico clásico limpio y optimizado
├── surrogate/             # modelos abiertos (PINN, FNO, MPNN, hybrid...)
├── benchmarks/            # comparación pareada wall-clock + accuracy
├── telemetry/             # recolección de RSS, VRAM, p95/p99, 1% lows
├── validation/            # suite OOD + checks de conservación
├── logs/                  # logs JSONL congelados
└── scripts/               # utilidades de medición y reportes


## Hitos del contrato (fuente de verdad)

| # | Hito                  | Métrica mínima exigida                                      | Evidencia requerida                  |
|---|-----------------------|-------------------------------------------------------------|--------------------------------------|
| 1 | Aceleración real      | ≥ 5× wall-clock vs baseline optimizado (mismo dominio/resolución) | Benchmark pareado                    |
| 2 | Generalización OOD    | Error relativo L₂ acotado en casos no vistos, sin blow-up   | Suite de validación separada         |
| 3 | Co-diseño con IA      | Mejora de la frontera de Pareto vs línea base humana        | Diff + ablation con mismo presupuesto|
| 4 | Estabilidad de memoria| Corrida ≥ 10 min sin thrashing                              | Telemetría RSS/VRAM + p95/p99        |
| 5 | Sanidad física        | Sin violaciones groseras de conservación ni optima alucinadas | Report de residuales                 |

Se gana el contrato si se cumplen **≥ 4 de 5**, incluyendo obligatoriamente el **#1** y el **#5**.

## Formato de logs (congelar antes de entrenar)

Cada corrida debe generar un archivo JSONL en `logs/` con al menos estos campos por paso o por corrida:

```json
{
  "commit": "...",
  "seed": 42,
  "option": "A|B",
  "mode": "baseline|surrogate",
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

Principios de diseño

Todo reproducible (seed + commit + logs).
Baseline limpio y vectorizado/SIMD. Sin trucos.
Surrogados solo con pesos abiertos.
Telemetría de memoria y tiempos es de primera clase.
No se permite bajar la resolución del baseline para favorecer al surrogado.
