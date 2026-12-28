from pathlib import Path
import csv
import io
from PIL import Image
from streamlit.testing.v1 import AppTest
from app import LABELS, SAMPLE_FILES, build_results_csv, decode_pasted_image, predict_model, sample_card

page = AppTest.from_file('app.py', default_timeout=60).run()
assert not page.exception
result_page = AppTest.from_file('app.py', default_timeout=60)
result_page.query_params['sample'] = 'forest'
result_page.run()
assert not result_page.exception
assert len(result_page.metric) == 2
assert len(result_page.get('progress')) == 4
assert any('sepakat' in item.value or 'berbeda' in item.value for item in list(result_page.success) + list(result_page.warning))
result_page.button[0].click().run()
assert not result_page.exception and len(result_page.metric) == 0
for key, filename in SAMPLE_FILES.items():
    path = Path('assets/examples') / filename
    assert path.exists()
    card = sample_card(path, key, LABELS[key])
    assert f'?sample={key}' in card and 'Coba foto ini' in card
    assert 'tabindex="0"' in card and f'aria-label="Coba foto kategori {LABELS[key]}"' in card
    image = Image.open(path).convert('RGB')
    for model_name in ['mobilenet', 'cnn']:
        scores = predict_model(image, model_name)
        assert len(scores) == 6
    print('kartu dan prediksi teruji:', key)

sample_results = {
    'foto': 'contoh.jpg',
    'hasil': {
        'MobileNetV2': [(0.72, 'Hutan'), (0.18, 'Gunung')],
        'CNN Sederhana': [(0.61, 'Hutan'), (0.22, 'Gunung')],
    },
}
csv_bytes = build_results_csv([sample_results, {**sample_results, 'foto': 'contoh-kedua.jpg'}])
csv_rows = list(csv.DictReader(io.StringIO(csv_bytes.decode('utf-8-sig'))))
assert len(csv_rows) == 4
assert csv_rows[0]['nama_file'] == 'contoh.jpg'
assert csv_rows[2]['nama_file'] == 'contoh-kedua.jpg'
assert csv_rows[0]['kandidat_1'] == 'Hutan' and csv_rows[0]['kandidat_2'] == 'Gunung'
assert csv_rows[0]['hasil_kedua_model'] == 'sepakat'
app_source = Path('app.py').read_text(encoding='utf-8')
assert 'Selisih adalah jarak skor dua kandidat teratas' in app_source
assert 'Ringkasan perbandingan' in app_source and 'Dashboard Identifikasi Perjalanan' in app_source
assert app_source.index('Ringkasan perbandingan') < app_source.index("st.markdown(f'### {display_name}')")
assert '.sample-card:focus-visible' in app_source
assert 'overflow-x:auto' in app_source and 'flex:0 0 300px' in app_source
assert 'role="list"' in app_source and 'Geser ke samping' in app_source
assert "document.addEventListener('wheel'" in app_source and 'capture: true, passive: false' in app_source
assert 'unsafe_allow_javascript=True' in app_source
png_buffer = io.BytesIO()
Image.new('RGB', (12, 8), color=(50, 100, 150)).save(png_buffer, format='PNG')
png_data_url = 'data:image/png;base64,' + __import__('base64').b64encode(png_buffer.getvalue()).decode('ascii')
pasted_image, pasted_name, paste_error = decode_pasted_image({'name': 'capture.png', 'data_url': png_data_url})
assert pasted_image is not None and pasted_image.size == (12, 8)
assert pasted_name == 'capture.png' and paste_error is None
assert decode_pasted_image({'name': 'bad.png', 'data_url': 'data:image/png;base64,broken'})[0] is None
paste_component = Path('components/paste_screenshot/index.html').read_text(encoding='utf-8')
assert 'id="clear-paste"' in paste_component and ' hidden>' in paste_component
assert "event.data.args?.has_pasted" in paste_component
assert "clear-paste').hidden = false" in paste_component
print('Prediksi, ringkasan, galeri, CSV, screenshot, dan akses keyboard teruji')
