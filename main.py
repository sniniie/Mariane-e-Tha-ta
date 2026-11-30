import streamlit as st
from PIL import Image, ImageOps
from io import BytesIO

from filtros import FILTROS

st.set_page_config(
    page_title="ArtFilter",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 ArtFilter")
st.write("Transforme suas fotografias em diferentes estilos artísticos com Visão Computacional e IA!")

st.divider()

arquivo = st.file_uploader(
    "Escolha uma fotografia ou tire uma foto:",
    type=["jpg", "jpeg", "png", "webp"]
)

@st.cache_data(show_spinner=False)
def _processar_imagem(bytes_imagem, nome_filtro):
    img = ImageOps.exif_transpose(Image.open(BytesIO(bytes_imagem))).convert("RGB")
    img.thumbnail((1200, 1200))
    return img, FILTROS[nome_filtro](img)

if arquivo is not None:
    col_ctrl1, col_ctrl2 = st.columns(2)

    with col_ctrl1:
        filtro_escolhido = st.selectbox(
            "Escolha o estilo artístico:",
            list(FILTROS.keys())
        )

    with col_ctrl2:
        intensidade = st.slider(
            "Intensidade do efeito:",
            min_value=0.2,
            max_value=1.0,
            value=1.0,
            step=0.1
        )

    with st.spinner("Aplicando estilo artístico..."):
        imagem_original, imagem_filtrada = _processar_imagem(arquivo.getvalue(), filtro_escolhido)
        if intensidade < 1.0:
            resultado_final = Image.blend(imagem_original, imagem_filtrada, intensidade)
        else:
            resultado_final = imagem_filtrada

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            imagem_original,
            caption="Imagem original",
            use_container_width=True
        )

    with col2:
        st.image(
            resultado_final,
            caption=f"{filtro_escolhido} ({int(intensidade * 100)}%)",
            use_container_width=True
        )

    buffer = BytesIO()
    resultado_final.save(buffer, format="PNG")

    st.download_button(
        label="⬇️ Baixar imagem",
        data=buffer.getvalue(),
        file_name=f"artfilter_{filtro_escolhido.lower().replace(' ', '_')}.png",
        mime="image/png"
    )

else:
    st.info("Envie uma fotografia para começar a utilizar os filtros!")

st.divider()
st.caption("ArtFilter | Projeto acadêmico desenvolvido em Python por Mariane & Thaita")
