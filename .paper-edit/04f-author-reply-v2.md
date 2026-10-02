Decisión del autor sobre `.paper-edit/04e-approved-manifest-v2.md` (2026-09-15).

APRUEBO 04e, incluidos los diez puntos bloqueantes de §B, con las cinco enmiendas obligatorias A1–A5 de abajo, que tienen prioridad sobre 04e. Para B.1 elijo la primera opción: G(n)=E(n−1)−E(n) queda sin cambios.

A1. Inventario de notación, solo como herramienta de edición.
- La tabla de notación de 02b es un checklist de trabajo y NUNCA entra al manuscrito, ni en el texto principal ni en el apéndice.
- Complétala según B.2: cada símbolo que se conserve tiene un sitio de definición anterior a su primer uso. Guárdala como `.paper-edit/notation-inventory.md` y úsala en la auditoría.
- En el paper, cada término o símbolo se define la primera vez que aparece, siguiendo la práctica usual de artículos de conferencia y sin dejar huecos.

A2. Menos matemática de implementación en el texto principal (enmienda 04 §D.5).
- El §3 conserva la cadena didáctica del modelo: bancos y atoms, pooling como promedio ponderado, atención densa exacta por banco, probabilidades de ruteo por grupo, span y anchor–span readout. Conserva también cada definición que usen los cuatro teoremas: L, B, K, H, H_g, 𝒢, 𝒰_g, M_g(L), w_g, s_g, 𝒞_t^g, las matrices de ruteo del Teorema 2, r_t, W_o, W_lm y ℓ_t.
- Pasan al Apéndice A ("Implementation-Level Definitions"), con displays idénticos y un puntero desde el §3: pesos Boltzmann con recorte suave y τ_pool; sesgos de geometría, contenido y máscara de la puntuación set–set; d_a y d_{φ,g}; descriptor hashed-count y la distinción clave pre-stack / valor post-stack; τ_min y τ_{r,eff}; fibers vacíos; identidad de W_o cuando D_set=D; D_set y D_g.
- Los ítems de la lista de Sol 4.5 que se muevan no se pierden, se reubican. Sol verifica que ningún teorema ni claim del texto principal dependa de una definición movida.
- Excepción conceptual obligatoria: el §3 debe decir en palabras que la clave del router se proyecta del estado pooled pre-stack y el valor ruteado sale del estado post-stack. Esto responde a la protección "router keys no son atoms contextualizados".

A3. Los teoremas siguen siendo formales en el texto principal.
- Los cuatro teoremas quedan en entornos `theorem` con enunciados verbatim (04 §D.6 sigue vigente, más la corrección de B.1). No se reemplazan por versiones informales.
- Cada uno lleva una interpretación breve en palabras y, cuando exista, su conexión empírica: el coeficiente cuadrático medido sigue al predicho con margen de 0.015; la premisa del Teorema 4 se cumple en 8 de 10 islas, falla en L1024/B4 y casi falla dentro de un CI en L2048/B3, con b25 aún como minimizador.
- Pruebas, lemas y proposiciones de apoyo quedan en el Apéndice B.
- El §4 presenta la teoría como contribución a la par de la empírica, sin exagerar su dificultad: exacta respecto al modelo ejecutado y contrastada con los datos.

A4. Pasada de registro del apéndice (fase nueva, después del objetivo de páginas).
- Cuando el texto principal compile con ≤9,0 páginas y la auditoría semántica de Kimi no tenga hallazgos CRITICAL ni HIGH, aplica R1–R7 y "definir antes de usar" también al apéndice.
- Casos a resolver:
  - "Legacy Label Disposition" y "Legacy Evidence Exclusion";
  - "Historical Experiment Record (Pre-Multiresolution)";
  - "Research History: How the Experiment Line Led Here";
  - "Why the First Set Rows Stayed at Chance";
  - el título "(Conference-Length Appendix)";
  - la voz de desarrollo y los IDs internos (T7.x, F8.x, MRP-x) en captions y tablas.
- Las secciones legacy e históricas se eliminan o se reducen a una nota breve de reproducibilidad. El guardrail 29 se cumple con una frase de procedencia, no con la narrativa.
- Las pruebas y los resultados del apéndice cumplen la misma política de definición y notación.
- Requiere su propio mapa (k3-max), revisión de Sol y mi aprobación, además de un escaneo completo de `\ref` que incluya `neurips_checklist.tex`.

A5. Convención estadística única para intervalos sobre semillas.
- Todo intervalo del 95% calculado sobre semillas usa Student-t (t_{0.975,n−1}·sd/√n). Los ± de las tablas son SD muestral. El bootstrap por bloques de secuencia se reserva para los análisis AR. Se elimina el 1,96 sobre semillas en todo el manuscrito, incluido el apéndice.
- Regenera `tab:paired-b25-token` con intervalos t, además de FD-6. El autor ya verificó el resultado desde `out/paper_integrated_evidence/checks/tab_paired_b25_token.tsv`:
  - a favor de b25: 3 de 10 islas (L512/B3, L512/B4 y L4096/B3, esta última por solo ≈0,7 PPL de margen);
  - a favor de token: 1 de 10 (L512/B16);
  - L3584/B3 deja de excluir cero (−51,8 ± 55,0).
- N-F3 pasa a "3 de 10 / 1 de 10 / el resto se solapa con cero" en todas sus apariciones: introducción, §5.2, caption de F2 y Limitations. De las cuatro configuraciones grandes destacadas, solo L4096/B3 excluye cero individualmente. El claim sigue siendo una frontera de medias.
- Antes de editar prosa, audita TODO intervalo sobre semillas del manuscrito y de los scripts generadores (incluidos los usos de `ci95` / `mean_ci95`, `cells.tsv` y `pairwise.tsv`) e informa cada conclusión que cambie. Decide y justifica si cambias el helper compartido o agregas funciones locales, sin cambios silenciosos.
- Esta enmienda debilita un número y la apruebo explícitamente.

Orden de ejecución autorizado:
1. PHASE 2c (k3-max): mapa delta mínimo de A1–A5 → `.paper-edit/02c-delta-map.md`. Solo lo que cambia respecto a 04e: símbolos y displays que se mueven al Apéndice A, sitios de definición, apariciones de N-F3 y el inventario de intervalos.
2. PHASE 3c (sol-max): revisión adversarial del delta → `.paper-edit/03c-sol-review-delta.md`. Verifica: equivalencia de lo movido, teoremas intactos, dependencias de definiciones y la corrección de la auditoría estadística.
3. Integra `.paper-edit/04g-approved-manifest-v3.md`.
   - Si Sol no emite REJECT y la auditoría de intervalos no cambia ninguna conclusión aparte de la ya verificada (3/10, L3584/B3), continúa sin detenerte.
   - En cualquier otro caso, DETENTE y repórtame.
4. Regenera las tablas afectadas por FD-6 y A5 desde los datos crudos. Registra en `.paper-edit/05a-regenerated-tables.md` los valores anteriores y nuevos.
5. Genera F2 y luego F1 según las especificaciones aprobadas. Sol hace la auditoría visual y de fidelidad → `.paper-edit/05b-figure-audit-sol.md`. Si hay rechazo, repara y vuelve a auditar.
6. PHASE 4 en adelante según el flujo estándar (edición con sol-max, compilación, auditoría Kimi, reparaciones, loop de páginas). Si después de compilar sigues por encima de 9,0 páginas, aplica el protocolo de exceso de 04e §A.1 y DETENTE antes de cualquier recorte nuevo de contenido.
7. A4 solo después de cumplir el objetivo de páginas con auditoría limpia, y con su propio checkpoint de aprobación.

Mantén la transparencia de fase, modelo y archivos antes de cada llamada, la verificación de `thinkingEffort=max`, la preservación verbatim de informes y la protección del fuente congelado. Si falta cuota o un modelo, detente y avísame; no lo sustituyas.
