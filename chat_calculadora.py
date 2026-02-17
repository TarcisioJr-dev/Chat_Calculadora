import speech_recognition as sr # type: ignore
import whisper # type: ignore
import re
from text_to_num import text2num # type: ignore
from sympy import sympify, sqrt # type: ignore

# Carregar modelo Whisper
model = whisper.load_model("small")

# Inicializar reconhecimento de áudio
r = sr.Recognizer()
mic = sr.Microphone()

with mic as source:
    print("Fale sua operação matemática...")
    audio = r.listen(source)

# Salvar áudio temporário
with open("entrada.wav", "wb") as f:
    f.write(audio.get_wav_data())

# Transcrever com Whisper
result = model.transcribe("entrada.wav", fp16=False, language="pt")
texto = result["text"].lower()
print(f"Você disse: {texto}")

# Remover pontuação
texto = re.sub(r'[^\w\s]', '', texto)

# Substituir operadores por símbolos
operacoes = {
    "mais": "+",
    "menos": "-",
    "vezes": "*",
    "multiplicado": "*",
    "dividido": "/",
    "elevado": "**",
    "ao quadrado": "**2",
    "ao cubo": "**3"
}
for palavra, simbolo in operacoes.items():
    texto = texto.replace(palavra, simbolo)

# --- Tratamento especial para raiz quadrada ---
if "raiz quadrada de" in texto:
    numero = texto.split("raiz quadrada de")[-1].strip()
    try:
        numero_convertido = text2num(numero, "pt")
    except Exception:
        numero_convertido = numero
    texto_convertido = f"sqrt({numero_convertido})"
else:
    # Tentar converter a frase inteira com text2num
    try:
        texto_convertido = text2num(texto, "pt")
        print(f"Expressão interpretada (frase inteira): { texto_convertido}")
    except Exception:
        # Se não funcionar, faz fallback token a token
        tokens_validos = []
        for token in texto.split():
            if token.isdigit() or token in operacoes.values():
                tokens_validos.append(token)
            else:
                try:
                    numero = text2num(token, "pt")
                    tokens_validos.append(str(numero))
                except Exception:
                    pass
        texto_convertido = " ".join(tokens_validos)
        print(f"Expressão interpretada (token a token): {texto_convertido}")


print(f"Expressão final: {texto_convertido}")

# Avaliar com Sympy
try:
    resultado = sympify(texto_convertido).evalf()
    print(f"Resultado: {resultado:.2f}")
except Exception as e:
    print(f"Não consegui calcular: {e}")