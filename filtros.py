import cv2
import torch
import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance

def _converter_para_bgr(imagem):
    img = np.array(imagem.convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def _retornar_rgb(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def _vibrar_cores(img_bgr, saturacao=1.35, brilho=1.05):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturacao, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brilho, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

@st.cache_resource
def _carregar_animegan():
    modelo = torch.hub.load(
        "bryandlee/animegan2-pytorch:main",
        "generator",
        pretrained="face_paint_512_v2",
        trust_repo=True
    )
    modelo.eval()
    face2paint = torch.hub.load(
        "bryandlee/animegan2-pytorch:main",
        "face2paint",
        size=512,
        trust_repo=True
    )
    return modelo, face2paint
'''
def anime(imagem):
    modelo, face2paint = _carregar_animegan()

    img_rgb = imagem.convert("RGB")

    resultado = face2paint(modelo, img_rgb)

    print("Tipo do resultado:", type(resultado))
    print("Resultado:", resultado)

    return resultado
'''
def anime(imagem):
    modelo, face2paint = _carregar_animegan()
    img_rgb = imagem.convert("RGB")
    w_orig, h_orig = img_rgb.size
    resultado = resultado.convert("RGB")
    if resultado.size != (w_orig, h_orig):
        resultado = resultado.resize((w_orig, h_orig),Image.Resampling.LANCZOS)
    return resultado
    '''
    resultado = face2paint(modelo, img_rgb)
    return resultado.resize((w_orig, h_orig), Image.Resampling.LANCZOS)
    '''
def cartoon(imagem):
    img_bgr = _converter_para_bgr(imagem)
    suave = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=80, sigmaSpace=80)
    suave = cv2.edgePreservingFilter(suave, flags=1, sigma_s=50, sigma_r=0.35)
    vibrante = _vibrar_cores(suave, saturacao=1.4, brilho=1.05)

    gray = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)
    bordas = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 8
    )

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
    suave = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=80, sigmaSpace=80)
    suave = cv2.edgePreservingFilter(suave, flags=1, sigma_s=50, sigma_r=0.35)
    vibrante = _vibrar_cores(suave, saturacao=1.4, brilho=1.05)

    gray = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)
    bordas = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 8
    )

    resultado = cv2.bitwise_and(vibrante, vibrante, mask=bordas)
    return _retornar_rgb(resultado)

    """
    img_bgr = _converter_para_bgr(imagem)
    pintura = cv2.stylization(img_bgr, sigma_s=90, sigma_r=0.45)
    suave = cv2.edgePreservingFilter(pintura, flags=1, sigma_s=40, sigma_r=0.3)
    mistura = cv2.addWeighted(pintura, 0.7, suave, 0.3, 0)

    pil_img = _retornar_rgb(mistura)
    pil_img = ImageEnhance.Color(pil_img).enhance(1.25)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.1)
    return pil_img
"""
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
    "Anime (IA Real)": anime,
    "Cartoon": cartoon,
    "Pixel Art": pixel_art,
    "Aquarela": aquarela,
    "Desenho a Lápis": desenho,
    "Neon Cyberpunk": neon,
    "Pop Art": pop_art,
    "Espelhamento": espelhamento,
}
