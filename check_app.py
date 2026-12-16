from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest


def check():
    page = AppTest.from_file('app.py', default_timeout=60).run()
    assert not page.exception
    with patch('streamlit.file_uploader', return_value=BytesIO(b'invalid')):
        page.run()
        assert page.error and not page.exception
    page.run()
    sample = next(Path('dataset/data/seg_test/forest').glob('*.jpg'))
    for name, suffix in [('CNN Sederhana', 'cnn'), ('MobileNetV2', 'mobilenet')]:
        if not Path(f'models/{suffix}.pt').exists():
            print('Belum diuji', name)
            continue
        for fmt in ['JPEG', 'PNG']:
            file = BytesIO()
            with Image.open(sample) as image:
                image.convert('RGB').save(file, format=fmt)
            file.seek(0)
            with patch('streamlit.file_uploader', return_value=file):
                page.radio[0].set_value(name).run()
                assert not page.exception and len(page.metric) == 1
                bars = page.get('progress')
                assert len(bars) == 6
                print(name, fmt, page.metric[0].value)


if __name__ == '__main__':
    check()
