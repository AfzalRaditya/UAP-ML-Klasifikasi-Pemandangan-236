from pathlib import Path
import base64
import csv
import io

import streamlit as st
import torch
from PIL import Image, ImageOps

from scenery import build_model, image_transform


ROOT = Path(__file__).resolve().parent
LABELS = {'buildings':'Bangunan','forest':'Hutan','glacier':'Gletser','mountain':'Gunung','sea':'Laut','street':'Jalan'}
DESCRIPTIONS = {
    'buildings':'Bangunan dan struktur perkotaan yang menjadi fokus foto.',
    'forest':'Pepohonan rapat dan vegetasi hutan.',
    'glacier':'Bentang es atau salju luas dengan ciri gletser.',
    'mountain':'Punggung bukit, puncak, atau lereng pegunungan.',
    'sea':'Laut, pesisir, dan hamparan air laut.',
    'street':'Jalan dan suasana lingkungan perkotaan.'
}
SAMPLE_FILES = {
    'buildings':'buildings.jpg','forest':'hutan.jpeg','glacier':'glacier.jpg',
    'mountain':'gunung.webp','sea':'sea.jpg','street':'street.jpg'
}
CLASS_PHOTOS = {
    'buildings':'https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=600&h=420&q=80',
    'forest':'https://images.unsplash.com/photo-1448375240586-882707db888b?auto=format&fit=crop&w=600&h=420&q=80',
    'glacier':'https://images.unsplash.com/photo-1665855016262-deb42b1343b7?auto=format&fit=crop&w=600&h=420&q=80',
    'mountain':'https://images.unsplash.com/photo-1501785888041-af3ef285b470?auto=format&fit=crop&w=600&h=420&q=80',
    'sea':'https://images.unsplash.com/photo-1500375592092-40eb2168fd21?auto=format&fit=crop&w=600&h=420&q=80',
    'street':'https://images.unsplash.com/photo-1519608487953-e999c86e7455?auto=format&fit=crop&w=600&h=420&q=80'
}


@st.cache_resource
def load_model(model_name, modified):
    data = torch.load(ROOT / 'models' / f'{model_name}.pt', map_location='cpu', weights_only=True)
    model = build_model(model_name, len(data['classes']))
    model.load_state_dict(data['state'])
    return model.eval(), data['classes']


def predict_model(image, model_name):
    path = ROOT / 'models' / f'{model_name}.pt'
    if not path.exists():
        return None
    model, classes = load_model(model_name, path.stat().st_mtime_ns)
    with torch.inference_mode():
        probs = model(image_transform()(image).unsqueeze(0)).softmax(1)[0].tolist()
    return sorted([(probs[i], LABELS[label]) for i, label in enumerate(classes)], reverse=True)


@st.cache_data
def make_thumbnail(path, modified):
    with Image.open(path) as source:
        image = ImageOps.fit(source.convert('RGB'), (600, 420), method=Image.Resampling.LANCZOS)
        return image


def sample_card(path, key, label, selected=False):
    image = make_thumbnail(path, path.stat().st_mtime_ns)
    buffer = __import__('io').BytesIO()
    image.save(buffer, format='JPEG', quality=86)
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    selected_class = ' is-selected' if selected else ''
    return f'''<a class="sample-card sample-{key}{selected_class}" href="?sample={key}" target="_self" tabindex="0" aria-label="Coba foto kategori {label}">
        <img src="data:image/jpeg;base64,{encoded}" alt="Contoh kategori {label}">
        <span class="sample-hover">Coba foto ini</span>
        <span class="sample-label">{label}</span>
    </a>'''


def build_results_csv(result_records):
    rows = []
    for record in result_records:
        current_results = record['hasil']
        mobile_label = current_results['MobileNetV2'][0][1]
        cnn_label = current_results['CNN Sederhana'][0][1]
        for model_name, ranking in current_results.items():
            top_score, top_label = ranking[0]
            second_score, second_label = ranking[1]
            rows.append({
                'nama_file': record['foto'],
                'model': model_name,
                'kandidat_1': top_label,
                'skor_1': f'{top_score:.6f}',
                'kandidat_2': second_label,
                'skor_2': f'{second_score:.6f}',
                'selisih_skor': f'{top_score - second_score:.6f}',
                'hasil_kedua_model': 'sepakat' if mobile_label == cnn_label else 'berbeda',
                'prediksi_MobileNetV2': mobile_label,
                'prediksi_CNN_Sederhana': cnn_label,
            })
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode('utf-8-sig')


def main():
    st.set_page_config(page_title='Dashboard identifikasi perjalanan', page_icon='🌿', layout='wide')
    st.markdown('''<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
    .stApp{background:#f7f6f1;color:#183c35} h1,h2,h3{font-family:'Playfair Display',Georgia,serif!important;color:#183c35}
    [data-testid="stMetric"]{background:white;border:1px solid #e6e2d8;padding:1rem;border-radius:14px}
    [data-testid="stMetricValue"]{color:#1d6356}
    [data-testid="stButton"] button{background:#e8efe8;border:1px solid #c8d8ca;color:#21483d;border-radius:10px}
    [data-testid="stButton"] button:hover{background:#d8e6dc;border-color:#79977e;color:#183c35}
    [data-testid="stFileUploader"]{background:white;border:1px dashed #9aa99a;border-radius:14px}
    [data-testid="stHorizontalBlock"]{border-radius:14px}
    [data-testid="stFileUploader"] section{background:#e8eef2;border-radius:10px}
    .st-key-category_gallery{background:#e8eef2;padding:1rem;border-radius:16px;margin:.5rem 0 1rem}
    .step{border-top:1px solid #deddd4;padding-top:.8rem;color:#718078;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase}
    .sample-card{position:relative;display:block;overflow:hidden;border-radius:12px;aspect-ratio:10/7;background:#e9e5d9;color:white;text-decoration:none;margin-bottom:.5rem}
    .sample-card.is-selected{outline:4px solid #1d6356;outline-offset:3px}
    .sample-card.is-selected .sample-label:after{content:'  ✓';font-size:.92rem}
    .sample-card img{display:block;width:100%;height:100%;object-fit:cover;transition:transform .25s ease}
    .sample-card:after{content:'';position:absolute;left:0;right:0;bottom:0;height:5px;z-index:1}
    .sample-buildings:after{background:#c47b54}.sample-forest:after{background:#4d795d}.sample-glacier:after{background:#78b8c6}
    .sample-mountain:after{background:#c99755}.sample-sea:after{background:#438da0}.sample-street:after{background:#d1a83e}
    .sample-card:hover img,.sample-card:focus img{transform:scale(1.045)}
    .sample-card:focus-visible{outline:4px solid #173f76;outline-offset:4px;z-index:2}
    .sample-hover{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(18,47,39,.56);opacity:0;transition:opacity .2s ease;color:white;font-weight:700}
    .sample-card:hover .sample-hover,.sample-card:focus .sample-hover{opacity:1}
    .sample-label{position:absolute;left:.6rem;bottom:.55rem;background:transparent;color:#fff;padding:0;border-radius:0;font-size:.82rem;font-weight:700;text-shadow:0 1px 3px rgba(0,0,0,.95),0 2px 9px rgba(0,0,0,.85)}
    @media (hover:none){.sample-hover{opacity:1;inset:auto .4rem .4rem auto;background:rgba(24,60,53,.86);padding:.25rem .45rem;border-radius:8px;font-size:.7rem}}
    </style>''', unsafe_allow_html=True)
    st.title('Dashboard identifikasi perjalanan')
    st.write('Upload foto perjalananmu dan lihat jenis pemandangannya.')
    st.markdown('### Pilih contoh foto')
    with st.container(key='category_gallery'):
        cards = st.columns(6, gap='small')
        query_sample = st.query_params.get('sample')
        if query_sample in SAMPLE_FILES:
            st.session_state['sample_key'] = query_sample
        for card, key in zip(cards, LABELS):
            with card:
                sample_path = ROOT / 'assets' / 'examples' / SAMPLE_FILES[key]
                st.markdown(sample_card(sample_path, key, LABELS[key], st.session_state.get('sample_key') == key), unsafe_allow_html=True)
                st.caption(DESCRIPTIONS[key])
    st.markdown('<div class="step">Upload foto sendiri</div>', unsafe_allow_html=True)
    upload_key = st.session_state.setdefault('upload_key_version', 0)
    upload = st.file_uploader('Upload foto JPG, JPEG, atau PNG', type=['jpg','jpeg','png'], key=f'photo_upload_{upload_key}', help='Ukuran maksimal 24 megapiksel. Gunakan foto dengan pemandangan utama yang terlihat jelas.')
    st.caption('Privasi: foto diproses untuk menghasilkan prediksi dan tidak disimpan sebagai riwayat oleh aplikasi.')
    if st.button('Pilih foto lain', disabled=upload is None and st.session_state.get('sample_key') is None):
        st.session_state.pop('sample_key', None)
        st.session_state['upload_key_version'] += 1
        st.query_params.clear()
        st.rerun()
    image = None
    source_label = ''
    if upload is not None:
        try:
            with Image.open(upload) as source:
                if source.format not in ('JPEG','PNG') or source.width * source.height > 24000000:
                    raise ValueError
                image = ImageOps.exif_transpose(source).convert('RGB')
                source_label = getattr(upload, 'name', 'Upload foto')
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            st.error('File belum dapat dibaca. Pilih JPG atau PNG yang valid dengan ukuran maksimum 24 megapiksel.')
            return
    elif st.session_state.get('sample_key'):
        key = st.session_state['sample_key']
        source_label = f'Contoh {LABELS[key]}'
        image = Image.open(ROOT / 'assets' / 'examples' / SAMPLE_FILES[key]).convert('RGB')
    if image is None:
        st.info('Pilih salah satu dari enam contoh atau upload foto untuk memulai.')
        with st.expander('Tentang model dan data'):
            st.write('Model dilatih dengan 14.034 foto training dan diuji pada 3.000 foto dari Intel Image Classification. Kategori yang dikenali ialah Bangunan, Hutan, Gletser, Gunung, Laut, dan Jalan.')
            st.markdown('[Sumber dataset](https://huggingface.co/datasets/sfarrukhm/intel-image-classification)')
            st.write('Skor softmax adalah perbandingan relatif antar-enam kelas. Skor belum dikalibrasi dan tidak menunjukkan probabilitas pasti bahwa prediksi benar.')
        return
    preview, output = st.columns([1,1.2], gap='large')
    with preview:
        st.markdown('<div class="step">Foto pilihan</div>', unsafe_allow_html=True)
        st.image(image, width='stretch')
        st.caption(f'Nama file: {source_label} · Ukuran: {image.width} × {image.height} piksel')
    with output:
        st.markdown('<div class="step">Perbandingan hasil</div>', unsafe_allow_html=True)
        result_cols = st.columns(2, gap='medium')
        current_results = {}
        for col, (display_name, model_name) in zip(result_cols, [('MobileNetV2','mobilenet'),('CNN Sederhana','cnn')]):
            path = ROOT / 'models' / f'{model_name}.pt'
            with col:
                if not path.exists():
                    st.error(f'Model {display_name} belum tersedia. Pastikan {path.relative_to(ROOT)} ada.')
                    continue
                with st.spinner(f'Menganalisis dengan {display_name}...'):
                    ranking = predict_model(image, model_name)
                current_results[display_name] = ranking
                top_score, top_label = ranking[0]
                second_score, second_label = ranking[1]
                gap = top_score - second_score
                st.markdown(f'**{display_name}**')
                st.metric('Prediksi utama', top_label, f'Skor model {top_score:.1%}')
                st.write(f'Kandidat kedua: **{second_label}** · {second_score:.1%}')
                if gap < 0.10:
                    st.warning(f'Hasil ambigu: skor {top_label} dan {second_label} berdekatan, selisih {gap:.1%}.')
                else:
                    st.caption(f'{top_label} unggul {gap:.1%} dari kandidat kedua.')
                st.caption('Selisih skor adalah jarak antara kandidat pertama dan kedua. Nilai ini bukan jaminan prediksi benar.')
                with st.expander('Tentang kategori ini'):
                    st.write(DESCRIPTIONS[next(k for k,v in LABELS.items() if v == top_label)])
                st.progress(top_score, text=f'{top_label} · {top_score:.1%}')
                st.progress(second_score, text=f'{second_label} · {second_score:.1%}')
        if len(current_results) == 2:
            mobile_label = current_results['MobileNetV2'][0][1]
            cnn_label = current_results['CNN Sederhana'][0][1]
            if mobile_label == cnn_label:
                st.success(f'✓ Kedua model sepakat · kategori utama **{mobile_label}**')
            else:
                st.warning(f'Kedua model berbeda · MobileNetV2 memilih **{mobile_label}**, CNN Sederhana memilih **{cnn_label}**. Foto mungkin memiliki ciri dari kedua kategori.')
            export_record = {'foto': source_label, 'hasil': current_results}
            export_history = st.session_state.setdefault('prediction_exports', [])
            if not export_history or export_history[-1] != export_record:
                export_history.append(export_record)
            st.download_button(
                'Unduh ringkasan hasil (CSV)',
                data=build_results_csv(export_history),
                file_name='ringkasan_identifikasi.csv',
                mime='text/csv',
                use_container_width=True,
                help='CSV berisi hasil foto-foto yang sudah dianalisis di sesi ini, termasuk dua kandidat, skor, selisih, dan perbandingan model.',
            )
            history = st.session_state.setdefault('prediction_history', [])
            record = {'foto': source_label, 'MobileNetV2': mobile_label, 'CNN Sederhana': cnn_label}
            if not history or history[-1] != record:
                history.append(record)
            with st.expander('Riwayat prediksi sesi ini'):
                st.caption('Riwayat hanya tersimpan sementara di sesi browser. File foto tidak disimpan.')
                for item in reversed(history[-8:]):
                    st.write(f"**{item['foto']}** — MobileNetV2: {item['MobileNetV2']} · CNN: {item['CNN Sederhana']}")
        st.caption('Skor softmax adalah keyakinan relatif, belum dikalibrasi, dan bukan jaminan kebenaran. Foto di luar enam kategori tetap memperoleh label terdekat.')

    with st.expander('Tentang model dan data'):
        st.write('Eksperimen memakai 14.034 foto training dan 3.000 foto test dari Intel Image Classification. Dua model yang dibandingkan ialah MobileNetV2 dan CNN Sederhana.')
        st.markdown('[Sumber dataset](https://huggingface.co/datasets/sfarrukhm/intel-image-classification)')
        st.write('Skor softmax menunjukkan keyakinan relatif antar-enam kelas dan belum dikalibrasi. Foto yang tidak termasuk enam kategori tetap akan dipetakan ke salah satunya.')


if __name__ == '__main__':
    main()
