import os
import cv2
import requests
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

MODELO_URL = "https://github.com"
MODELO_PATH = "AnimeGANv2_Hayao.onnx"

def _converter_para_bgr(imagem):
    img = np.array(imagem)
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def _retornar_rgb(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def _quantizar_cores(img_bgr, k=8):
    dados = np.float32(img_bgr).reshape((-1, 3))
    criterios = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, labels, centros = cv2.kmeans(dados, k, None, criterios, 10, cv2.KMEANS_RANDOM_CENTERS)
    centros = np.uint8(centros)
    return centros[labels.flatten()].reshape(img_bgr.shape)

def _aumentar_saturacao(img_bgr, fator=1.35):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * fator, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

@st.cache_resource
def _carregar_modelo_anime():
    if not os.path.exists(MODELO_PATH):
        resposta = requests.get(MODELO_URL, timeout=30)
        resposta.raise_for_status()
        with open(MODELO_PATH, "wb") as f:
            f.write(resposta.content)
    return ort.InferenceSession(MODELO_PATH, providers=["CPUExecutionProvider"])

def anime(imagem):
    sessao = _carregar_modelo_anime()
    img_rgb = np.array(imagem.convert("RGB"))
    h_orig, w_orig = img_rgb.shape[:2]

    escala = min(1.0, 768 / max(w_orig, h_orig))
    novo_w = max(32, (int(w_orig * escala) // 32) * 32)
    novo_h = max(32, (int(h_orig * escala) // 32) * 32)
    img_resized = cv2.resize(img_rgb, (novo_w, novo_h))

    entrada = img_resized.astype(np.float32) / 127.5 - 1.0
    entrada = np.expand_dims(entrada, axis=0)

    nome_input = sessao.get_inputs()[0].name
    saida = sessao.run(None, {nome_input: entrada})[0][0]

    saida = ((saida + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    saida = cv2.resize(saida, (w_orig, h_orig))
    return Image.fromarray(saida)

def pixel_art(imagem):
    img_bgr = _converter_para_bgr(imagem)
    h, w = img_bgr.shape[:2]
    
    alvo_menor_lado = 80
    escala = alvo_menor_lado / min(w, h)
    novo_w = max(1, int(w * escala))
    novo_h = max(1, int(h * escala))
    
    pequena = cv2.resize(img_bgr, (novo_w, novo_h), interpolation=cv2.INTER_AREA)
    pequena = _aumentar_saturacao(pequena, fator=1.3)
    pequena = _quantizar_cores(pequena, k=12)
    
    resultado = cv2.resize(pequena, (w, h), interpolation=cv2.INTER_NEAREST)
    return _retornar_rgb(resultado)

def cartoon(imagem):
    img_bgr = _converter_para_bgr(imagem)
    h, w = img_bgr.shape[:2]
    pequena = cv2.resize(img_bgr, (max(1, w // 2), max(1, h // 2)))
    for _ in range(5):
        pequena = cv2.bilateralFilter(pequena, d=9, sigmaColor=75, sigmaSpace=75)
    colorido = cv2.resize(pequena, (w, h))
    colorido = _aumentar_saturacao(colorido, fator=1.25)
    
    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cinza = cv2.medianBlur(cinza, 7)
    bordas = cv2.adaptiveThreshold(
        cinza, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize=11, C=7
    )
    
    resultado = cv2.bitwise_and(colorido, colorido, mask=bordas)
    return _retornar_rgb(resultado)

def aquarela(imagem):
    img_bgr = _converter_para_bgr(imagem)
    estilizada = cv2.stylization(img_bgr, sigma_s=80, sigma_r=0.45)
    resultado = _aumentar_saturacao(estilizada, fator=1.25)
    return _retornar_rgb(resultado)

def desenho(imagem):
    img_bgr = _converter_para_bgr(imagem)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img_contraste = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    
    cinza, _ = cv2.pencilSketch(img_contraste, sigma_s=50, sigma_r=0.08, shade_factor=0.04)
    resultado = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
    return _retornar_rgb(resultado)

def espelhamento(imagem):
    img_bgr = _converter_para_bgr(imagem)
    resultado = cv2.flip(img_bgr, 1)
    return _retornar_rgb(resultado)

def neon(imagem):
    img_bgr = _converter_para_bgr(imagem)
    suave = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    bordas = cv2.Canny(suave, 60, 150)
    bordas = cv2.dilate(bordas, np.ones((2, 2), np.uint8), iterations=1)
    
    vibrante = _aumentar_saturacao(img_bgr, fator=2.0)
    linhas_coloridas = cv2.bitwise_and(vibrante, vibrante, mask=bordas)
    
    glow = cv2.GaussianBlur(linhas_coloridas, (15, 15), 0)
    resultado = cv2.addWeighted(linhas_coloridas, 1.0, glow, 1.5, 0)
    return _retornar_rgb(resultado)

FILTROS = {
    "Anime": anime,
    "Pixel Art": pixel_art,
    "Cartoon": cartoon,
    "Aquarela": aquarela,
    "Desenho": desenho,
    "Espelhamento": espelhamento,
    "Neon": neon
}

