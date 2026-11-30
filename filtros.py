import cv2
import numpy as np
from PIL import Image, ImageEnhance

def _converter_para_bgr(imagem):
    img = np.array(imagem.convert("RGB"))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def _retornar_rgb(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)

def _quantizar_cores(img_bgr, k=12):
    dados = np.float32(img_bgr).reshape((-1, 3))
    criterios = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5)
    _, labels, centros = cv2.kmeans(dados, k, None, criterios, 5, cv2.KMEANS_PP_CENTERS)
    centros = np.uint8(centros)
    return centros[labels.flatten()].reshape(img_bgr.shape)

def _vibrar_cores(img_bgr, saturacao=1.35, brilho=1.05):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturacao, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brilho, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def anime(imagem):
    img_bgr = _converter_para_bgr(imagem)
    h, w = img_bgr.shape[:2]

    # Suaviza a pele mantendo traços do rosto nítidos
    pequena = cv2.resize(img_bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    for _ in range(4):
        pequena = cv2.bilateralFilter(pequena, d=9, sigmaColor=65, sigmaSpace=65)
    suave = cv2.resize(pequena, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # Cores vibrantes estilo animação japonesa e blocos de sombra (cel shading)
    vibrante = _vibrar_cores(suave, saturacao=1.45, brilho=1.08)
    pintura = _quantizar_cores(vibrante, k=14)
    mistura = cv2.addWeighted(vibrante, 0.45, pintura, 0.55, 0)

    # Linhas finas e limpas (sem sujeira no rosto)
    gray = cv2.cvtColor(suave, cv2.COLOR_BGR2GRAY)
    blur1 = cv2.GaussianBlur(gray, (3, 3), 0)
    blur2 = cv2.GaussianBlur(gray, (9, 9), 0)
    dog = cv2.divide(blur1, blur2, scale=255)
    _, bordas = cv2.threshold(dog, 240, 255, cv2.THRESH_BINARY)
    bordas = cv2.medianBlur(bordas, 3)

    resultado = cv2.bitwise_and(mistura, mistura, mask=bordas)
    return _retornar_rgb(resultado)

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
    "Anime": anime,
    "Cartoon": cartoon,
    "Pixel Art": pixel_art,
    "Aquarela": aquarela,
    "Desenho a Lápis": desenho,
    "Neon Cyberpunk": neon,
    "Pop Art": pop_art,
    "Espelhamento": espelhamento,
}
