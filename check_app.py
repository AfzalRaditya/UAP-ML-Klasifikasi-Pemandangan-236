from pathlib import Path
import csv
import io
from PIL import Image
from streamlit.testing.v1 import AppTest
from app import LABELS, SAMPLE_FILES, build_results_csv, predict_model, sample_card

page = AppTest.from_file('app.py', default_timeout=60).run()
assert not page.exception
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
assert 'Selisih skor adalah jarak' in Path('app.py').read_text(encoding='utf-8')
assert '.sample-card:focus-visible' in Path('app.py').read_text(encoding='utf-8')
print('CSV, penjelasan skor, dan fokus keyboard teruji')
