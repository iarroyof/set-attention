Decisión del autor sobre el checkpoint de las fases 0–3.

No apruebo `.paper-edit/04-approved-edit-manifest.md` tal como está. Acepto sus protecciones por claim (§B–§D, invariantes i–vi) y todos sus puntos que no hayan sido reemplazados. Su estructura (§A), sus floats y variantes (§E/§F), su política de brecha (§G) y sus decisiones (§H) quedan reemplazados por `.paper-edit/04b-author-directives.md`, que es autoritativo. Antes de hacer cualquier cosa, lee completos:
- `.paper-edit/04b-author-directives.md`
- `.paper-edit/04c-register-inventory-auto.md`

Resumen de lo que cambia (el detalle está en 04b):

1. Límite duro. El envío a NeurIPS debe tener ≤9 páginas de texto principal; meta de seguridad 8,7. No se acepta ninguna brecha, porque exceder el límite es rechazo de escritorio.
2. Decisiones numéricas resueltas contra los artefactos (04b §1):
   - N-F1: usar 24916 MiB.
   - N-F2: usar 0,936±0,007 e indicar que 0,880 es de una sola semilla.
   - D-9: anclar el control rarity/position con `cells.tsv`.
   - N-F4: la tabla de route-removal usa 1,96 y la figura usa t; hay que unificar.
   - M-2 no está bloqueado: su procedencia está en `audit/MRP_2_natural_ar_hits.md`.
   Antes de escalar una "decisión de autor" numérica, busca en `audit/` y en las tablas de datos.
3. Estructura (AD-1): artículo de conferencia, no la de nuestro control de edición. Sin secciones de "claim boundary" ni de Future Work; con "Discussion and Limitations"; sin subsecciones cortas.
4. Registro para lectores (AD-2): clasifica y trata cada hit de 04c según R1–R7:
   - narración de desarrollo;
   - negaciones de orientación;
   - nonclaims, que se reescriben en positivo y se consolidan en Limitations (enmienda aprobada: el auditor verifica significado, no redacción negativa);
   - comentario defensivo;
   - identificadores de código;
   - abstract (≤200 palabras) e introducción legibles sin contexto del proyecto;
   - términos y claves definidos antes de su primer uso.
5. Notación (AD-3): cada símbolo se define antes de usarse y tiene un solo significado. Hay que resolver las colisiones w, p, h, G, C, T/L y r y los objetos ad hoc listados.
6. Floats (AD-4):
   - Entran al texto principal:
     - F1, figura nueva y compacta sobre el modelado token frente a sets y el candidate fiber local frente al global;
     - F2, la figura de matriz WikiText-2 rediseñada;
     - la tabla `tab:lca-frontier`.
   - Van al apéndice:
     - `tab:sd-grid-final-matrix` y `fig:sd-blur-path-frontier`;
     - `fig:lca-l4096-trajectories`, `fig:lca-blur-frontier` y `fig:lca-topk-bandwidth`;
     - ambas tablas de AR, con sus números en prosa.
   - El texto principal no narra ejes de figuras del apéndice.
7. Especificación de F2 (04b §5):
   - Filas: L ∈ {512, 1024, 2048, 3584, 4096}.
   - Es el rediseño de `fig:sd-operating-regime-map`. Cada celda es relativa al token de la misma isla, así que no hay grupo token.
   - Columnas agrupadas por blur: b0, b25, b50, b75, b100. Cada grupo es un par de celdas (B3 a la izquierda, B4 a la derecha); el batch nunca es un renglón.
   - Dos paneles alineados: ΔPPL = PPL(set) − PPL(token) y ΔGiB = GiB(set) − GiB(token). Ambos usan la convención set − token, de modo que negativo (verde) es favorable en los dos. Cada celda imprime la diferencia media.
   - Dentro de cada panel, B3 y B4 comparten una sola escala divergente centrada en 0: bins simétricos cerca de cero, saturados en los extremos y declarados en la leyenda.
   - L4096/B4 no tiene token control, así que Δ no está definido: b50, b75 y b100 van en valores absolutos en gris con nota; b0 y b25 se marcan como fuera de memoria. Nada se imputa.
   - B16: al apéndice, con una frase en el texto principal sobre sus diferencias principales.
   - Unidades en títulos o colorbars y repetidas en el caption. Sin espacio asimétrico. Fuente reducida si hace falta, pero ≥6 pt.
   - Se genera por script desde `cells.tsv`, sin valores tecleados a mano, y solo después de aprobado el plan.
   - Sol debe verificar que se sigue cumpliendo el guardrail 30.
8. Alcance (04b §6):
   - S-1: probes de recall en ≈0,5 página.
   - S-2: controles del origen de la oscilación LCA al apéndice.
   - S-3: Future Work reducido a 2–4 frases dentro de Discussion.
   - S-4: reverse bridge como registro numérico compacto.
   - S-5: registro de calibración LCA en una frase.

Mis decisiones (04b §7):
- FD-1: mover trayectorias al apéndice.
- FD-2: F2 como se describe arriba.
- FD-3: crear F1 a partir de `docs/*.tikz.tex`, con revisión de fidelidad de Sol.
- FD-4: enmienda aprobada.
- FD-5: no mencionar la tendencia por L en route-removal.
- FD-6: regenerar `tab:route-removal-nats` con intervalos t.
- FD-7: protocolo de transferencia fuera del texto principal, como un párrafo en el apéndice.
- V-1: "anchor–span readout", definido una sola vez en §3 y añadido al glosario.
- FIG: conservar la reparación de `fig:sd-mechanism-allocation`, añadiendo al caption: "Within each coarse-head level, islands are offset horizontally in order of increasing L."

Siguiente paso. Sin reescribir prosa ni generar figuras todavía:
1. PHASE 2b, `semantic-architect`, model=`k3-max`. Escribe `.paper-edit/02b-revised-map.md` con los siete entregables de 04b §9: esqueleto con presupuesto ≤8,7 páginas; mapa por párrafo; clasificación R1–R7 de cada hit de 04c; tabla de notación y renombres; plan de floats con especificación panel por panel de F1 y F2; cobertura de cada C/NC; ahorro frente al presupuesto. El presupuesto de 04b suma 8,95: propone recortes de ≈0,3 páginas.
2. PHASE 3b, `scientific-reviewer`, model=`sol-max`. Escribe `.paper-edit/03b-sol-review-revised-map.md` con los criterios de la fase 3 más estos: las reescrituras de registro no cambian la fuerza de los claims; las reformulaciones positivas equivalen a los nonclaims; los renombres son matemáticamente idénticos; F1 y F2 son fieles a las ecuaciones, al código y a `cells.tsv`.
3. Integra `.paper-edit/04e-approved-manifest-v2.md` y DETENTE para mi aprobación.

Mantén el formato de transparencia antes de cada llamada (fase, subagente, modelo, archivos de lectura y escritura, propósito) y la verificación de `thinkingEffort=max`. Si falta algún modelo, detente y avísame; no lo sustituyas.
