# rules.md — Reglas inviolables del experimento

Estas reglas tienen prioridad sobre cualquier otra instrucción. Si hay conflicto, gana este archivo.

## Hardware y recursos

1. El hardware es fijo: Ryzen 5 3400G + 16 GB DDR4 + RX 560.
2. Está prohibido asumir o usar ROCm moderno, CUDA, o cualquier aceleración que no esté disponible en este rig.
3. Está prohibido el OOM silencioso. Si hay riesgo de OOM, el código debe fallar de forma explícita y logueada.
4. Está prohibido usar swap eterno como forma de "aceleración".
5. Se debe registrar siempre: RSS pico, VRAM pico (si aplica), p95, p99 y 1% lows.

## Baseline

6. El baseline debe ser un solver numérico limpio (Rust, C++ con SIMD, o NumPy/Numba bien vectorizado, o compute shader Vulkan).
7. Está prohibido bajar artificialmente la resolución o el dominio del baseline para que el surrogado parezca más rápido.
8. El baseline y el surrogado se comparan siempre en el mismo dominio y la misma resolución.

## Modelos y datos

9. Solo se permiten pesos abiertos. Prohibido cualquier wrapper a APIs cerradas (OpenAI, Anthropic, etc.).
10. Los surrogados deben ser entrenables o ejecutables en el hardware disponible (o con datasets acotados).
11. Todo debe ser reproducible con seed fijo.

## Evaluación

12. Los 5 hitos del contrato son la única métrica de éxito. No se inventan métricas alternativas.
13. El formato de logs definido en AGENTS.md es obligatorio y se congela antes de entrenar.
14. Cualquier claim de aceleración o generalización debe ir acompañado de evidencia reproducible (logs + commit).

## Comportamiento del agente

15. Antes de escribir código sustancial, el agente debe confirmar que leyó AGENTS.md y rules.md.
16. El agente debe elegir explícitamente Opción A u Opción B y justificarlo.
17. No se permiten "aproximaciones" que violen las reglas anteriores aunque parezcan más fáciles.
18. Si una decisión técnica viola alguna regla, el agente debe detenerse y reportarlo en lugar de continuar.
