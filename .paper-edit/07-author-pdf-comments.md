# 07 — Author PDF comments (extracted from `out/paper_9p_comments.pdf`)

Source: `out/paper_9p_comments.pdf` (author: Nacho Arroyo; annotation dates 2026-09-19
to 2026-10-02), i.e. the compiled `paper_9p.pdf` of 2026-09-17 with sticky notes,
highlights, and strikeouts. 43 usable annotations on PDF pages 1-5 (Abstract, Intro,
Related Work, Model, Theory start). Extraction: pypdf via uv; highlights resolved to
marked text via quadpoints. IDs AC-01..AC-43 in PDF order.

| ID | PDF p. | Type | Marked text (abbrev.) | Author comment |
|----|--------|------|-----------------------|----------------|
| AC-01 | 1 | Text |  | The model can use multiple combinations of atom resolutions, each resolution determined by stride and window size |
| AC-02 | 1 | Text |  | En la introducción no es necesario usar literales/códigos internos que se usan para codificar/abreviar configuraciones |
| AC-03 | 1 | Text |  | Decir en una oración qué es el grosor/blur en nuestro contexto (en general, no solo para los valores específicos usadon en los experimentos). Y aquí sólo decir que se usaron diferentes porciones de blur "grueso" (0, 25, 50, 75 y 100%) complementadas con granularidad delgada. |
| AC-04 | 1 | Text |  | En la introducción no es necesario usar literales/códigos internos que se usan para codificar/abreviar configuraciones. Especialmente para el caso de la proporción de conjuntos gruesos, ya que no se explica su significado ni de donde provienela nomenclatura y ahcerlo aquípodria ser muy complejoe innecesario (es necesario sustituir esto por un termino, como "coarse blur ratio" o el que hayamos usado en el texto y que ya esté normalizado a través del mismo y que sea fácil de entender y repetir aquí en la introducción. No tanto para el batch size y seq len, dado que son mucho mas conocidos y obvios). Si es necesario recalcar algún resultado, es mejor usar "sequence length" y "batch size" directamente |
| AC-05 | 1 | Highlight | , (3584 , 3) , (3584 , 4) , and (4096 , 3) ; at |  |
| AC-06 | 1 | Text |  | En la introducción respetar la estructura típica: motivación, problema/brecha científica, cómo se soluciona, impacto científico y social, y síntesis de secciones. |
| AC-07 | 1 | Highlight | Multiresolution Set-Dictionary Attention | Multi-Resolution Set Routed Attention |
| AC-08 | 2 | Highlight |  | No es necesario decir que son estadística, sólo usar o mencionar la estadística como es |
| AC-09 | 2 | StrikeOut | margin) and in favor of token at one (L512/B16), overlapping zero at the remaining six; of the 41 comparable configurati |  |
| AC-10 | 2 | Highlight |  | B16 es un control que quedó en el apéndice, por lo que no requiere mención aquí en la introducción, sólo en los resultados |
| AC-11 | 2 | StrikeOut |  |  |
| AC-12 | 2 | StrikeOut |  |  |
| AC-13 | 2 | StrikeOut |  |  |
| AC-14 | 2 | StrikeOut |  |  |
| AC-15 | 2 | Text |  | Esta estadística debe ser mostrada también en la matriz como "excluding/overlapping zero in favor of", de alguna manera visualizada, no sólo la media |
| AC-16 | 2 | Highlight | while our model changes the primary contextual objects by pooling tokens into causal atoms. Set- these methods retain to | Comparative or contrasting sentences w.r.t. prior work is for closing this section, right? Or this step-by-step contrasting is also usual or more useful? |
| AC-17 | 2 | Highlight | variants from earlier development are historical provenance. 77 forward pass. All reported evidence uses this dense mult | Editor/developer/author-only comments still remain |
| AC-18 | 2 | Highlight | carrying only the current token and its position, blocks per group, and H for the total number of routing heads. The tok | Is this a disadvantage w.r.t. token baseline? |
| AC-19 | 2 | Highlight |  | Nuestro modelo/arquitectura de atención puede ser configurado para grupos/combinaciones de resolución arbitrarios dependiendo de lo que cada tarea requiera, pero los experimentos fueron hechos para solo dos grupos, cada uno con una resolución |
| AC-20 | 2 | Text |  | Verify what problem the authors solve and what of that is similar to us, how they solve that part and what advantage or potential advantage we have to them. If they are relevant related work, include them here. Apart tell me what tasks they use to evaluate their architecture, where they found statistically significant advantages over the baseline or sota and where not or converse.https://arxiv.org/abs/2108.04962 |
| AC-21 | 3 | Text |  | Si la prisa del artículo ya dice esto, quitar duplicados de aquí. Si no y lo que dice aquí es importante, entonces pasarlo a la prosa del artículo sin duplicados. |
| AC-22 | 3 | Highlight |  | ... contains M_g(L) atoms, i.e.: o redactar la oración correctamente |
| AC-23 | 3 | Highlight | ⨆︁ m m m S = a { ,...,e } : atom g g g |  |
| AC-24 | 3 | Highlight | covers the token positions | ... the set of token positions |
| AC-25 | 3 | Highlight |  | Is "row" appropriate for this paper stage? |
| AC-26 | 3 | Highlight | . The H routing heads are partitioned across groups, | Se necesita denotar de alguna manera para hacer referencia después? En los experimentos es esencial dado que lo denotamos como b0, b25,...,b100 |
| AC-27 | 3 | Highlight |  | ... pooled set state |
| AC-28 | 3 | Highlight | 103 row. tensor inventory) is in Appendix A. The exact dense backend is the only backend used by any reported |  |
| AC-29 | 3 | Highlight | query at t | Término no definido |
| AC-30 | 4 | Text |  | Probablemente estas relaciones se necesitan mostrar matemáticamente |
| AC-31 | 4 | Text |  | Evitar uso de caracteres, palabras y frases típicas de un LLM. En este ejemplo: --- |
| AC-32 | 4 | Highlight |  | E.q. 4 (verify that all supporting objects are used/referenced in the prose to explain) |
| AC-33 | 4 | Highlight |  | What scores? |
| AC-34 | 4 | Highlight |  | Not sure how "score mode" is defined (it only may be inferred) |
| AC-35 | 4 | Highlight | 141 vocabulary. 140 model of Section 3, and “candidate-gather” names the gathered score mode of Section 3’s routing 139  | Better use the already defined term, instead of introducing new writing that may not be used or necessary. |
| AC-36 | 5 | Highlight | without distinguishing b25 from b50 or b75. 159 endpoints and 4 for every mixed row — structurally separating the endpoi | Need to clarify that these statements are examples with experimental values, not constant values for the architecture |
| AC-37 | 5 | Highlight | ∑︂ g | After multiple reads I understood what's this term meaning, but not sure if this is defined in model description |
| AC-38 | 5 | Highlight | , 166 coarse-head fraction p 165 token-to-atom score elements before causal masking. For fine ( ) = (2 , 1) w,s and coar | Escribir las expresiones para (w,s) en general, y mencionar que en los experimentos se usaron dos valores para esta tupla. I mean, need to clarify that these statements are examples with experimental values, not constant values for the architecture. $p$ se puede confundir con probabilidad o distribución de probabilidad. Mejor usar alguna otr literal que esté libre entre las que ya se usan como constantes (ver si conviene usar $b$, por lo que ya se usa en 'b25', por ejemplo. Pero si no, usar otra que no tenga conflicto y aplicar lo mismo a todo el artículo) |
| AC-39 | 5 | Highlight | L / 4 block, so the set-score count falls linearly in the coarse-head fraction. The theorem counts 2 170 In words, movin | Esto es sólo para una configuración, o para cualquier configuración? Es entonces teorema? |
| AC-40 | 5 | Highlight | 0 . 015 | Esto parece ser experimental, no teórico. O es teórico todavía como para dejarlo aquí? |
| AC-41 | 5 | Highlight | ( ) A n ( ) E n | No se menciona qué es A(n) |
| AC-42 | 5 | Highlight |  | El uso de identificadores experimentales antes de los experimentos es un patrón que debe ser corregido en general y ya se ha detallado antes |
| AC-43 | 5 | Highlight |  | Esto es parte de los resultados, no de la teoría |
