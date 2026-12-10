# Modelo

El modelo del paquete va dentro del módulo de extensión: no hace falta ningún archivo de pesos, y `Parser()` lo carga en unos 6 ms. La calidad y la velocidad frente a otros analizadores están en la página de [comparación](performance.md).

## Arquitectura { #architecture }

- **Entrada de una palabra** - la forma en minúsculas (las 20 mil formas más frecuentes de los datos de entrenamiento, un vector de 64; las demás formas son desconocidas), el lema en minúsculas (los 10 mil lemas más frecuentes, un vector de 64), las terminaciones de 1 a 4 letras con una marca de comienzo de palabra (un vector de 16 cada una), y la categoría gramatical de UD y la suma de los vectores de sus pares de rasgos (50 cada uno); el lema y las etiquetas son los que da esMorph en contexto.
- **Codificador** - una LSTM bidireccional, dos capas de 128 por sentido: cada palabra ve la oración entera.
- **Núcleos** - una puntuación biafín de cada par «palabra - candidato a núcleo» sobre proyecciones de 128, y el árbol con la mayor suma de puntuaciones y una sola raíz (el algoritmo de Chu - Liu - Edmonds), así que también son posibles los árboles no proyectivos.
- **Relaciones** - una puntuación lineal del par «dependiente - núcleo» sobre proyecciones de 64 para 45 relaciones de UD con subtipos.
- **Treebank** - en el entrenamiento la entrada de una palabra lleva además la marca del treebank de su oración, así que las convenciones de AnCora y de GSD no se mezclan. El modelo del paquete analiza todo texto como AnCora: la marca de AnCora va incluida en el sesgo de la primera capa de la LSTM.
- **Pesos** - 3.1 millones de parámetros, matrices en int8 por filas con una escala por fila; el archivo ocupa 3.8 MB con los vocabularios de formas, lemas y terminaciones.

![El modelo: la entrada de una palabra, el codificador BiLSTM, las puntuaciones de núcleos y relaciones y el árbol, con los tamaños reales](img/model.svg)

## Elección del núcleo { #heads }

El modelo da a cada palabra una probabilidad para cada candidato a núcleo: el softmax de sus puntuaciones biafines sobre las palabras de la oración y la raíz. En `Vi a la niña con el telescopio.` el núcleo de `telescopio` no es del todo seguro: `Vi` - el telescopio es el instrumento de ver, `obl` - recibe 0.98, y `niña` - la niña tiene el telescopio - recibe 0.02; todas las demás palabras tienen su núcleo con una probabilidad de 1.00. El árbol toma los núcleos más probables salvo que formen un ciclo o varias raíces; entonces Chu - Liu - Edmonds encuentra el mejor árbol con una sola raíz. Las probabilidades se devuelven con `probs=True` (véase [`parse`](parser.md#parse)); los números de la figura los calcula `scripts/figures.py` con el modelo del paquete.

![Las probabilidades de los candidatos a núcleo de cada palabra de «Vi a la niña con el telescopio.»](img/heads.svg)

## Entrenamiento { #training }

El modelo está entrenado con las partes de entrenamiento de los treebanks [UD Spanish AnCora](https://github.com/UniversalDependencies/UD_Spanish-AnCora) y [UD Spanish GSD](https://github.com/UniversalDependencies/UD_Spanish-GSD) de la versión 2.19 de UD: 453 mil palabras de noticias en AnCora y 383 mil palabras de textos de la web en GSD. Las palabras son las de los treebanks, y sus lemas, categorías gramaticales y rasgos los da esMorph 0.8 en contexto: así el modelo aprende con la anotación del mismo analizador que tiene el usuario, no con la de referencia. El ruido hace al analizador robusto frente a los errores de etiquetado y a la entrada incompleta: el 5 % de las palabras ambiguas recibe otro análisis de esMorph con su lema y sus etiquetas, se quita el 10 % de los pares de rasgos, y el lema de una cuarta parte de las palabras se oculta. Además, el 15 % de las oraciones de entrenamiento con tildes se añade otra vez sin tildes, con las etiquetas que esMorph les da tal como están: un texto escrito sin tildes, como suele estarlo en los chats, pierde en AnCora dev unos 0.7 puntos de LAS en lugar de 2. Y el 2 % de las oraciones de entrenamiento se añade con un vocativo - un nombre o un tratamiento al principio o al final (`Juan, ...`, `..., mamá.`) -, ya que los treebanks casi no los tienen.

El punto del entrenamiento se elige por el LAS en AnCora dev, y GSD dev sirve de control. De tres entrenamientos, el modelo del paquete tiene el mejor LAS en GSD dev y queda 0.03 por debajo del mejor en AnCora dev: 89.74 en AnCora dev y 82.12 en GSD dev (`parser.sources["dev_las"]`).

`make model` reproduce el entrenamiento: `scripts/export_ud.py` descarga los treebanks y comprueba su SHA-256, y `scripts/train.py` con las versiones de los paquetes fijadas (`scripts/train.py.lock`) entrena el modelo y escribe los pesos en `data/es-syntax.bin`. El modelo del paquete es el entrenamiento con la semilla 3 (`parser.sources["seed"]`), y `make model` pasa `--seed 3` para repetirlo. En MPS y en GPU el entrenamiento no es determinista: repetirlo da pesos cercanos, pero no iguales; el modelo del paquete se entrenó en MPS (`parser.sources["device"]`). Junto con los pesos escribe `data/check.conllu` - el análisis de las 200 primeras oraciones de AnCora dev por el mismo modelo en PyTorch: una prueba del crate comprueba con él el paso hacia adelante en Rust.

## Calidad { #quality }

LAS en las partes de prueba de los treebanks de UD 2.19 (el script de evaluación de CoNLL 2018, con la puntuación), %:

| Entrada | AnCora | GSD | PUD | COSER |
| :------ | -----: | --: | --: | ----: |
| Texto a través de anySeg y esMorph | 89.46 | 81.57 | 82.35 | 65.70 |
| Palabras de referencia con etiquetas de esMorph | 89.65 | 82.29 | 82.64 | 67.24 |

La primera línea es lo que dan `parse_text` y el comando para un texto sin procesar; la segunda deja fuera los errores del segmentador. AnCora y GSD son los treebanks del entrenamiento; PUD (oraciones traducidas de noticias y de Wikipedia) lo anotó Google con la misma guía que GSD, y COSER (habla rural transcrita) es nuevo para el modelo.

## Convenciones { #conventions }

Las relaciones siguen la guía de [Universal Dependencies](https://universaldependencies.org/u/dep/) y, donde calla, las convenciones de AnCora, el mayor treebank del español. Un clítico dativo y un objeto indirecto con `a` son `obl:arg`, no `iobj`, como en los dos treebanks (`Le di el libro.`, `Di el libro a María.`), y un clítico que duplica un objeto indirecto es `expl` (`Le di el libro a María.`); `se` de una pasiva es `expl:pass` (`Se venden pisos.`), mientras que GSD marca casi todo `se` como `expl:pv`.

El modelo tiene cuatro puntos débiles conocidos. Un clítico que duplica un objeto indirecto recibe sobre todo `obl:arg`, como un clítico solo, en lugar de `expl` (`Le di el libro a María.`). Los clíticos de objeto directo `me`, `te`, `nos` y `os` reciben `obj` solo en parte de los casos, 9 de los 42 de los cuatro conjuntos de prueba: en `Me miró.` y `Te quiero mucho.` el clítico es `obj`, en `Llámame mañana.`, `expl:pv`. `se` de una oración impersonal recibe `expl:impers` en menos de la mitad de los casos, 11 de los 34 de AnCora test: en `Se habla de todo.` lo recibe, en `Se vive bien aquí.` recibe `expl:pass`. Los treebanks casi no tienen vocativos: el modelo los aprende de las copias de entrenamiento con un nombre añadido y los encuentra en oraciones cortas (`Juan, ven aquí.`, `Hola, Juan.`), pero también da `vocative` a otras palabras ante una coma (`Hola, ¿cómo estás?`), y de sus 17 vocativos en los cuatro conjuntos de prueba uno es correcto.

## Modelo propio { #custom }

`Parser(path)` carga un modelo de un archivo del formato de esSyntax - por ejemplo, uno entrenado con `scripts/train.py` con otros datos. El archivo se comprueba al cargarlo: la firma, la versión del formato, la suma de comprobación y los tamaños de todos los pesos. Cómo se entrenó el modelo está en `parser.sources`, y sus relaciones en `parser.relations`.

## Licencia { #license }

El modelo está entrenado con datos bajo las licencias CC BY 4.0 (AnCora) y CC BY-SA 4.0 (GSD) y se distribuye bajo la licencia [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ([LICENSE-MODEL.txt](https://github.com/SergeyShk/esSyntax/blob/master/LICENSE-MODEL.txt)); el código de esSyntax está bajo la licencia MIT.
