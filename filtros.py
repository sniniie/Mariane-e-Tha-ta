import os
import cv2
import requests
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageEnhance

MODELOS_IA = {
    "Anime": {
        "url": "https://huggingface.co",
        "path": "AnimeGANv2_Hayao.onnx",
    },
    "Anime Cinema": {
        "url": "https://huggingface.co",
        "path": "face_paint_512_v2_0.onnx",
    },
}

def _converter_para_bgr(imagem):
    img = np.array(imagem.convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def _retornar_rgb(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

@st.cache_resource
def _carregar_sessao_ia(estilo):
    info = MODELOS_IA[estilo]
    caminho = info["path"]

    # Apaga qualquer arquivo corrompido ou incompleto de tentativas anteriores
    if os.path.exists(caminho) and os.path.getsize(caminho) < 1_000_000:
        os.remove(caminho)

    if not os.path.exists(caminho):
        resposta = requests.get(info["url"], allow_redirects=True, timeout=60)
        resposta.raise_for_status()
        if len(resposta.content) < 1_000_000:
            raise ValueError("O arquivo baixado não é um modelo ONNX válido.")
        with open(caminho, "wb") as f:
            f.write(resposta.content)

    return ort.InferenceSession(caminho, providers=["CPUExecutionProvider"])

def _rodar_anime_ia(imagem, estilo):
    sessao = _carregar_sessao_ia(estilo)
    img_rgb = np.array(imagem.convert("RGB"))
    h_orig, w_orig = img_rgb.shape[:2]

    escala = min(1.0, 768 / max(w_orig, h_orig))
    novo_w = max(32, (int(w_orig * escala) // 32) * 32)
    novo_h = max(32, (int(h_orig * escala) // 32) * 32)
    img_resized = cv2.resize(img_rgb, (novo_w, novo_h), interpolation=cv2.INTER_AREA)

    entrada = img_resized.astype(np.float32) / 127.5 - 1.0
    entrada = np.expand_dims(entrada, axis=0)

    primeiro_input = next(iter(sessao.get_inputs()))
    resultados = sessao.run(None, {primeiro_input.name: entrada})
    primeiro_resultado = next(iter(resultados))
    imagem_gerada = next(iter(primeiro_resultado))

    saida = ((imagem_gerada + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    saida = cv2.resize(saida, (w_orig, h_orig), interpolation=cv2.INTER_LANCZOS4)
    return Image.fromarray(saida)

def anime(imagem):
    return _rodar_anime_ia(imagem, "Anime")

def anime_cinema(imagem):
    return _rodar_anime_ia(imagem, "Anime Cinema")

def cartoon(imagem):
    img_bgr = _converter_para_bgr(imagem)
    suave = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)
    suave = cv2.edgePreservingFilter(suave, flags=1, sigma_s=50, sigma_r=0.35)

    hsv = cv2.cvtColor(suave, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.05, 0, 255)
    vibrante = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    gray = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)
    blur1 = cv2.GaussianBlur(gray, (3, 3), 0)
    blur2 = cv2.GaussianBlur(gray, (9, 9), 0)
    dog = cv2.divide(blur1, blur2, scale=255)
    _, bordas = cv2.threshold(dog, 238, 255, cv2.THRESH_BINARY)
    bordas = cv2.medianBlur(bordas, 3)

    resultado = cv2.bitwise_and(vibrante, vibrante, mask=bordas)
    return _retornar_rgb(resultado)

def pixel_art(imagem):
    img = imagem.convert("RGB")
    w, h = img.size

    alvo = 110
    escala = alvo / min(w, h)
    nw, nh = max(1, int(w * escala)), max(1, int(h * escala))

    pequena = img.resize((nw, nh), Image.Resampling.BILINEAR)
    pequena = ImageEnhance.Color(pequena).enhance(1.35)
    pequena = ImageEnhance.Contrast(pequena).enhance(1.15)
    pequena = pequena.quantize(colors=24, method=Image.Quantize.MEDIANCUT).convert("RGB")

    return pequena.resize((w, h), Image.Resampling.NEAREST)

def aquarela(imagem):
    img_bgr = _converter_para_bgr(imagem)
    pintura = cv2.stylization(img_bgr, sigma_s=90, sigma_r=0.45)
    suave = cv2.edgePreservingFilter(pintura, flags=1, sigma_s=40, sigma_r=0.3)
    mistura = cv2.addWeighted(pintura, 0.7, suave, 0.3, 0)

    pil_img = _retornar_rgb(mistura)
    pil_img = ImageEnhance.Color(pil_img).enhance(1.25)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.1)
    return pil_img

def desenho(imagem):
    img_bgr = _converter_para_bgr(imagem)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (25, 25), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256)

    sketch = np.clip((sketch.astype(np.float32) - 20) * 1.15, 0, 255).astype(np.uint8)
    return Image.fromarray(sketch).convert("RGB")

def neon(imagem):
    img_bgr = _converter_para_bgr(imagem)
    suave = cv2.bilateralFilter(img_bgr, 9, 75, 75)
    gray = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.clip(mag * 1.8, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(suave, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = mag
    neon_base = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    glow1 = cv2.GaussianBlur(neon_base, (9, 9), 0)
    glow2 = cv2.GaussianBlur(neon_base, (25, 25), 0)
    resultado = cv2.addWeighted(neon_base, 1.0, glow1, 1.2, 0)
    resultado = cv2.addWeighted(resultado, 1.0, glow2, 0.9, 0)
    return _retornar_rgb(resultado)

def pop_art(imagem):
    img_bgr = _converter_para_bgr(imagem)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    arte = cv2.applyColorMap(gray, cv2.COLORMAP_TWILIGHT_SHIFTED)
    return _retornar_rgb(arte)

def espelhamento(imagem):
    return imagem.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

FILTROS = {
    "Anime (Studio Ghibli IA)": anime,
    "Anime Cinema (Retrato IA)": anime_cinema,
    "Cartoon": cartoon,
    "Pixel Art (16-bit)": pixel_art,
    "Aquarela": aquarela,
    "Desenho a Lápis": desenho,
    "Neon Cyberpunk": neon,
    "Pop Art": pop_art,
    "Espelhamento": espelhamento,
}
