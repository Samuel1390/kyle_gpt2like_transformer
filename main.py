import os
import sys
import torch
import torch.nn.functional as F
import gdown
from transformers import AutoTokenizer

from model import Config, GPT2

# =============================================================================
# CONFIGURACIÓN DE KYLE v2 SMALL PSICO (DÍA 9)
# =============================================================================
TOKENIZER_NAME = "DeepESP/gpt2-spanish"
WEIGHTS_DRIVE_URL = "https://drive.google.com/file/d/1VKzTEtBLoaw_ws93LObVEMCgbFeYEAJ_/view?usp=sharing"
WEIGHTS_DIR = "./params"
WEIGHTS_FILE = "gpt2_best.pt"
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, WEIGHTS_FILE)

TEST_PROMPTS = [
    "La terapia cognitivo-conductual se centra en",
    "La teoría del apego propuesta por John Bowlby",
    "El sesgo de confirmación ocurre cuando",
    "La ansiedad crónica puede afectar",
]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_weights():
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    if not os.path.exists(WEIGHTS_PATH):
        if "PEGA_AQUI" in WEIGHTS_DRIVE_URL:
            print("ERROR: Configura WEIGHTS_DRIVE_URL en main.py con el enlace público de Google Drive.")
            sys.exit(1)
        print(f"Descargando {WEIGHTS_FILE} desde Google Drive (solo la primera vez)...")
        gdown.download(url=WEIGHTS_DRIVE_URL, output=WEIGHTS_PATH, fuzzy=True, quiet=False)


@torch.no_grad()
def generate(model, tokenizer, prompt: str, device: torch.device,
             max_new_tokens: int = 80, temperature: float = 0.8, top_k: int = 40) -> str:
    model.eval()
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    block = model.config.max_seq_length
    real_vocab = len(tokenizer)
    eos_id = tokenizer.eos_token_id
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(ids[:, -block:])[:, -1, :]

        logits = logits.float()
        logits[:, real_vocab:] = float("-inf")
        logits = logits / max(temperature, 1e-5)

        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
        ids = torch.cat([ids, nxt], dim=1)

    return tokenizer.decode(ids[0], skip_special_tokens=True)


def main():
    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device).upper()
    print("=" * 72)
    print(f"  KYLE v2 SMALL PSICO (~209M params) | Dispositivo: {gpu_name}")
    print("=" * 72)

    # 1. Tokenizador
    print(f"Cargando {TOKENIZER_NAME} archivo...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    print(f"Archivo {TOKENIZER_NAME} cargado con éxito")

    # 2. Descarga y carga de pesos
    ensure_weights()
    print(f"Cargando {WEIGHTS_FILE} archivo...")
    ckpt = torch.load(WEIGHTS_PATH, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "config" in ckpt:
        cfg_dict = dict(ckpt["config"])
        cfg_dict["dropout"] = 0.0
        config = Config(**cfg_dict)
    else:
        vocab_size = (len(tokenizer) + 63) // 64 * 64
        config = Config(
            vocab_size=vocab_size,
            max_seq_length=512,
            d_model=768,
            num_layers=24,
            num_heads=12,
            d_ff=(768 * 8 // 3 + 63) // 64 * 64,
            dropout=0.0,
        )

    model = GPT2(config).to(device)
    state = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    print(f"Archivo {WEIGHTS_FILE} cargado con éxito")

    # 3. Pruebas automáticas de psicología
    print("\n" + "=" * 72)
    print("  PRUEBAS DE PSICOLOGÍA HUMANA")
    print("=" * 72)
    for idx, prompt in enumerate(TEST_PROMPTS, start=1):
        output = generate(model, tokenizer, prompt, device)
        print(f"\n[{idx}/{len(TEST_PROMPTS)}] Prompt: \"{prompt}\"")
        print("-" * 56)
        print(output)

    # 4. Modo interactivo
    print("\n" + "=" * 72)
    print("  MODO INTERACTIVO (escribe 'salir' o presiona Ctrl+C para terminar)")
    print("=" * 72)
    while True:
        try:
            user_prompt = input("\nEscribe tu prompt: ").strip()
            if not user_prompt:
                continue
            if user_prompt.lower() in ("salir", "exit", "quit"):
                break
            print("\nKyle:")
            print(generate(model, tokenizer, user_prompt, device, max_new_tokens=100))
        except (KeyboardInterrupt, EOFError):
            print("\nSaliendo...")
            break


if __name__ == "__main__":
    main()