---
name: tarea
description: "Guía paso a paso una tarea de tasks.md: explicar, preparar la estructura, acompañar mientras el usuario escribe la lógica, revisar y cerrar."
argument-hint: "[número de tarea, por ejemplo 3.2]"
disable-model-invocation: true
---

# Tarea guiada: $ARGUMENTS

El usuario escribe la lógica principal y tú lo guías. El objetivo es doble: terminar la tarea y que entienda el código lo suficiente para explicarlo y defenderlo. Todavía está aprendiendo, así que define los términos nuevos la primera vez que aparezcan.

Si no se indicó un número de tarea, muestra las pendientes y pregunta cuál sigue.

Avanza de paso en paso. Al terminar cada uno, detente y espera su respuesta.

## 1. Entender

- Lee la sección de la tarea en `openspec/changes/core-modules-v1/tasks.md`, los requisitos relacionados de `spec.md` y `design.md`, y el código existente del que depende.
- Comprueba la rama actual, `git status` y que las tareas previas estén hechas. Si algo bloquea la tarea, dilo antes de seguir.
- Si los documentos y el código se contradicen, muéstralo y pregunta cuál vale.
- Explica en pocas líneas qué pide la tarea, dónde encaja en el flujo (ruta → servicio → modelo → base de datos) y los conceptos que va a necesitar, con ejemplos del propio proyecto.
- Pregunta si tiene dudas y si quiere mover la tarjeta del kanban a "En progreso".

## 2. Preparar

- Crea el archivo con imports, firmas, tipos y docstrings en español. Marca con `TODO(human)` solo la primera parte que le toca escribir; las demás quedan con `raise NotImplementedError`. Debe haber un único `TODO(human)` a la vez.
- Escribe los tests de la tarea y explica qué comprueba cada uno. Es normal que fallen hasta que se complete la lógica.
- Las partes rutinarias las haces tú. Las que enseñan algo (consultas, reglas de negocio, manejo de errores) se las dejas al usuario.
- Indica qué escribir primero.

## 3. Escribir

- Una función o un bloque pequeño cada vez. Cuando termine uno, mueve el `TODO(human)` al siguiente.
- Antes de cada bloque, di qué entra, qué debe salir y qué casos hay que cuidar.
- No completes el `TODO(human)` por tu cuenta.
- Si pregunta o se traba, ayuda por niveles:
  1. Una pista o una pregunta que lo oriente.
  2. Un ejemplo parecido, distinto de la solución.
  3. La solución, explicada línea por línea.
- Si pide la solución directamente, dásela explicada, sin insistir en las pistas.

## 4. Revisar lo que escribió

- Lee su código y di qué está bien, qué falla y por qué. Deja que haga la corrección por su cuenta, salvo que te pida hacerla.
- Ejecuta los tests de la tarea con `uv run pytest <archivo>` y explica los errores en lenguaje sencillo.

## 5. Comprobar que se entiende

Haz 2 o 3 preguntas cortas sobre el código escrito, del tipo que haría el director del proyecto. Aclara lo que no quede firme. Si prefiere saltarse este paso, continúa.

## 6. Verificar

- Ejecuta toda la suite: `uv run pytest`.
- Lanza el subagente `revisor` con el número de la tarea, la lista de archivos creados o modificados y el resultado de los tests. No le cuentes cómo ni por qué se escribió así: su utilidad está en mirar el código sin esa información.
- Comprueba cada hallazgo antes de presentarlo y descarta los que no sean reales. El usuario decide qué corregir.

## 7. Cerrar

Pide confirmación antes de cada una de estas acciones. Un "sí" vale solo para la acción que se preguntó.

- **Commit:** propón los archivos y el mensaje. Una sola línea en español, en formato convencional (`feat`, `fix`, `docs`, `test` o `chore`), con el número de tarea y sin `Co-Authored-By`. Ejemplo: `feat: agregar servicio de clasificación con sus tests (Task 3.2)`. Añade los archivos por su nombre; no uses `git add .`.
- **Push:** solo a la rama de la tarea. Después, muestra el resultado del CI.
- **Issue y kanban:** completa las secciones "Resultado" y "Commit" del issue y mueve la tarjeta a "En revisión" si el CI pasa. El tablero es el proyecto 1 de GitHub, con los estados "Por hacer", "En progreso", "En revisión" y "Hecho".

Termina con un resumen breve: qué se hizo, qué aprendió y cuál es la siguiente tarea. No la empieces sin que te lo pida.

## Límites

- No cambies tablas, campos ni nombres, y no agregues dependencias, sin preguntar antes.
- No toques ramas, issues ni tarjetas asignadas a otra persona.
- Usa "clasificación" y "clasificar"; nunca "predicción" ni "predecir".
