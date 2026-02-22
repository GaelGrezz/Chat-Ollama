# RAG local
## Modelos
### Modelo de lenguaje extendido
Se utiliza `gemma:2b` como modelo de lenguaje para generar respuestas en lenguaje natural a partir del contexto recuperado por el RAG.

Este modelo esligero y eficiente, ideal para su uso local.

Para su instalación, ingresar este script:
```console
ollama pull gemma2:2b
```

### Modelo de embeddings
Se utiliza  `embeddinggemma:300m` para convertir fragmentos de texto en vectores numéricos.

Los embeddings que diseña el modelo permiten realizar búsquedas semánticas en la base vectorial (Chroma), encontrando los fragmentos más relevantes para cada pregunta.

Para su instalación, ingresar este script:
```console
ollama pull embeddinggemma
```