# Membaca bobot eksperimen kedua

Berkas `.pt` berisi nilai parameter numerik model, bukan kode Python. Definisi arsitektur yang dapat dibaca ada di `scenery.py`. Metadata checkpoint dan daftar nama lapisan ada di `metadata.json`. Salinan tensor bobot tanpa metadata checkpoint ada di `cnn_state_dict.pt` dan `mobilenet_state_dict.pt`.

Contoh memuat MobileNetV2 di Python:

```python
import json
import torch
from scenery import build_model

metadata = json.load(open('eksperimen_2/kode_bobot/metadata.json', encoding='utf-8'))['mobilenet']
classes = metadata['kelas_berurutan']
model = build_model('mobilenet', len(classes))
state = torch.load('eksperimen_2/kode_bobot/mobilenet_state_dict.pt', map_location='cpu', weights_only=True)
model.load_state_dict(state)
model.eval()
```

CNN dapat dimuat dengan mengganti nama arsitektur dan berkas menjadi `cnn`.
