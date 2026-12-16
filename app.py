from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps

from scenery import build_model, image_transform


ROOT = Path(__file__).resolve().parent
LABELS = dict(buildings='Bangunan', forest='Hutan', glacier='Gletser',
              mountain='Gunung', sea='Laut', street='Jalan')
MODELS = {'MobileNetV2': 'mobilenet', 'CNN Sederhana': 'cnn'}


@st.cache_resource
def load_model(path, modified):
    data = torch.load(path, map_location='cpu', weights_only=True)
    classes = data['classes']
    model = build_model(path.stem, len(classes))
    model.load_state_dict(data['state'])
    return model.eval(), classes


def predict(image, path):
    model, classes = load_model(path, path.stat().st_mtime_ns)
    with torch.inference_mode():
        scores = model(image_transform()(image).unsqueeze(0)).softmax(1)[0].tolist()
    return sorted(zip(scores, classes), reverse=True)


def main():
    st.set_page_config(page_title='Jelajah | Foto perjalanan', page_icon='🏔️', layout='wide')
    st.caption('JELAJAH    /    TRAVEL LAB     •     01 — 06')
    st.title('Ke mana fotomu membawamu?')
    st.write('Kenali pemandangan dari satu foto perjalanan. Ganti model untuk membandingkan hasilnya.')
    left, right = st.columns([1.1, 1], gap='large')
    with left:
        upload = st.file_uploader('Foto perjalanan', type=['jpg', 'jpeg', 'png'])
        if upload is not None:
            try:
                with Image.open(upload) as source:
                    if source.format not in ('JPEG', 'PNG') or source.width * source.height > 24000000:
                        raise ValueError
                    image = ImageOps.exif_transpose(source).convert('RGB')
            except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
                st.error('Gunakan foto JPEG atau PNG yang valid hingga 24 megapiksel.')
                return
            st.image(image, width='stretch')
    with right:
        selected = st.radio('Model prediksi', list(MODELS), horizontal=True)
        path = ROOT / 'models' / (MODELS[selected] + '.pt')
        if not path.exists():
            st.info('Checkpoint model ini belum tersedia.')
            return
        if upload is None:
            st.subheader('Enam jenis pemandangan')
            st.write(' · '.join(LABELS.values()))
            st.caption('Unggah foto untuk melihat prediksi dan probabilitas setiap kelas.')
            return
        scores = predict(image, path)
        score, label = scores[0]
        st.metric('Prediksi utama', f'{LABELS[label]} · {score:.1%}')
        for value, key in scores:
            st.progress(value, text=f'{LABELS[key]}  ·  {value:.2%}')
        st.caption('Skor softmax menunjukkan keyakinan relatif model. Foto di luar enam kategori tetap mendapat prediksi.')


if __name__ == '__main__':
    main()
