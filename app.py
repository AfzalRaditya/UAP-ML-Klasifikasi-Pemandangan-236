from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps

from scenery import build_model, image_transform


ROOT = Path(__file__).resolve().parent
LABELS = dict(buildings='Bangunan', forest='Hutan', glacier='Gletser',
              mountain='Gunung', sea='Laut', street='Jalan')
MODELS = {'MobileNetV2': 'mobilenet', 'CNN Sederhana': 'cnn'}
MODEL_NOTES = {
    'MobileNetV2': 'Model transfer learning dengan bobot awal ImageNet. Hasil uji proyek 93,30%.',
    'CNN Sederhana': 'Model konvolusi yang dilatih dari awal sebagai pembanding. Hasil uji proyek 86,97%.'
}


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
    st.caption('JELAJAH  /  ASISTEN KATEGORI FOTO PERJALANAN')
    st.title('Temukan jenis pemandangan di fotomu')
    st.write('Unggah satu foto perjalanan untuk mendapatkan kategori yang paling sesuai dan melihat kelas lain yang mungkin cocok.')
    with st.container(border=True):
        model_name = st.radio('Pilih model', list(MODELS), horizontal=True, index=0)
        st.caption(MODEL_NOTES[model_name])
        upload = st.file_uploader('Pilih foto dari perangkat', type=['jpg', 'jpeg', 'png'], help='Format JPEG atau PNG, maksimal 24 megapiksel.')
    left, right = st.columns([1.05, 0.95], gap='large')
    with left:
        if upload is None:
            st.subheader('Mulai dari sebuah foto')
            st.write('Foto alam atau perkotaan akan memberi hasil terbaik. Pastikan pemandangan utama terlihat jelas.')
            st.markdown('**Kategori yang dikenali**')
            st.write(' · '.join(LABELS.values()))
            st.info('Model selalu memilih satu dari enam kategori ini. Foto di luar kategori dapat tetap memperoleh prediksi.')
            return
        try:
            with Image.open(upload) as source:
                if source.format not in ('JPEG', 'PNG') or source.width * source.height > 24000000:
                    raise ValueError
                image = ImageOps.exif_transpose(source).convert('RGB')
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            st.error('File tidak dapat dibaca sebagai JPG atau PNG yang valid hingga 24 megapiksel.')
            return
        st.image(image, caption=f'Foto siap dianalisis · {image.width} × {image.height} piksel', width='stretch')
    with right:
        path = ROOT / 'models' / f"{MODELS[model_name]}.pt"
        if not path.exists():
            st.error('Checkpoint model belum tersedia. Periksa folder models.')
            return
        scores = predict(image, path)
        score, label = scores[0]
        st.subheader('Hasil analisis')
        st.metric('Kategori paling sesuai', LABELS[label], f'Skor model {score:.1%}')
        st.caption('Kelas alternatif')
        for value, key in scores[1:]:
            st.progress(value, text=f'{LABELS[key]} · {value:.1%}')
        st.caption('Skor menunjukkan keyakinan relatif antar-enam kelas. Skor ini belum dikalibrasi dan bukan jaminan kebenaran.')
        st.divider()
        st.markdown('**Tentang hasil**')
        st.write('Model membandingkan pola visual foto dengan enam kategori dataset. Pencahayaan, cuaca, objek yang bertumpuk, atau pemandangan di luar kategori dapat memengaruhi prediksi.')


if __name__ == '__main__':
    main()
