# Kyle v2 Small Psico — Modelo de Lenguaje desde Cero en PyTorch

**Kyle** es un modelo de lenguaje autorregresivo en español de **~209 millones de parámetros**, construido completamente desde cero en PyTorch con una arquitectura estilo GPT-2 modernizada (**SwiGLU**, **Pre-LayerNorm** y **FlashAttention** mediante `scaled_dot_product_attention`).

Esta versión (`kyle_v2_small_psico`) parte del modelo base preentrenado en Wikipedia en español y ha sido especializada en **psicología humana** mediante *Continual Pretraining* sobre **200 millones de tokens** (150M de artículos filtrados de psicología en español + 50M de Wikipedia ES como *replay buffer* para evitar el olvido catastrófico).

> **Nota importante:** Kyle es un **modelo base de autocompletado**, no un chatbot instruccional. Funciona completando ideas y párrafos a partir del texto que le escribas.

---

## Sobre la serie en Instagram (`@samuel_nelo.py`)

Si llegaste aquí desde Instagram, ¡bienvenido! Esta es la versión correspondiente al **Día 9** de mi serie **"Día X creando mi propia IA desde cero"** en [@samuel_nelo.py](https://www.instagram.com/samuel_nelo.py/), donde documento paso a paso el proceso real —con errores, matemáticas, arquitectura y entrenamientos en GPU— de construir un modelo de lenguaje propio sin depender de APIs externas.

---

## Requisitos de hardware (Inferencia)

No necesitas una GPU de centro de datos para probar a Kyle en tu computadora:

* **Opción recomendada (GPU):** Cualquier GPU NVIDIA con **2–4 GB de VRAM** (o Apple Silicon con MPS).
* **Opción CPU:** Funciona sin tarjeta gráfica en cualquier PC con al menos **4 GB de RAM libres** (la generación será más lenta, pero completamente funcional).
* **Almacenamiento:** ~1 GB libre para los pesos (`gpt2_best.pt`) y el tokenizador.
* **Software:** Python 3.10 o superior.

---

## Cómo ejecutarlo en tu PC

Solo necesitas clonar el repositorio, instalar las dependencias y correr `main.py`. El script descarga automáticamente los pesos la primera vez, ejecuta las pruebas de psicología y abre una consola interactiva.

```bash
# 1. Clona el repositorio
git clone [https://github.com/Samuel1390/kyle_gpt2like_transformer.git](https://github.com/Samuel1390/kyle_gpt2like_transformer.git)
cd kyle_gpt2like_transformer

# 2. Crea y activa un entorno virtual (recomendado)
python -m venv .venv
# En Linux / macOS / WSL:
source .venv/bin/activate
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Instala las dependencias
pip install -r requirements.txt

# 4. Ejecuta a Kyle
python main.py