# Menggelinding atau Selip? Dinamika Rotasi Benda pada Bidang Miring dan Rantai Ukur Encoder

Tugas Fisika Terapan - Teknik Instrumentasi, ITS. Kelompok:

| Nama | NRP |
|---|---|
| Adzikra Maulana Fabiano Ramadhan | 2042251069 |
| Rafli Hilmi Effendy | 2042251103 |

## Kasus dan pertanyaan
Sebuah silinder aluminium (R = 25 mm) dilepas dari diam pada bidang miring sepanjang L = 1 m.
1. Pada sudut berapa benda berhenti menggelinding murni dan mulai selip, bergantung pada bentuk (k = I/MR^2) dan mu_s?
2. Berapa selisih waktu tempuh antarbentuk dan berapa energi yang terdisipasi bila terjadi selip?
3. Dapatkah rotary encoder + sensor jarak mengukur percepatan dan mendeteksi selip, dengan ketidakpastian berapa?

## Isi folder
| Berkas | Fungsi |
|---|---|
| `rotasi.py` | Model fisika, integrator RK4/Euler dengan pergantian mode menggelinding/selip, pembanding analitik |
| `instrumen.py` | Model rantai ukur: encoder inkremental x4, sensor jarak, Monte Carlo, deteksi selip |
| `run_all.py` | Verifikasi, eksperimen numerik, analisis instrumentasi, grafik, CSV |
| `diagram.py` | Diagram benda bebas (`output/fig/fig0_diagram_benda_bebas.png`) |
| `config.json` | SEMUA parameter + asal tiap parameter (`sumber_parameter`) |
| `test_rotasi.py` | Uji otomatis (pytest) |
| `laporan/` | Laporan: `Laporan_Rotasi.tex` (sumber, butuh folder `fig/`) dan `Laporan_Rotasi.pdf` |
| `output/` | Hasil: `fig/*.png`, `data/*.csv`, `ringkasan.json` |

## Cara menjalankan (dari nol)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python diagram.py            # diagram benda bebas
python run_all.py            # menghasilkan ulang seluruh isi output/ (+/- 10 detik)
python -m pytest -q          # 6 uji
```
Hasil bersifat deterministik (seed Monte Carlo tetap di `instrumen.py`).

## Mengubah parameter
Ubah `config.json` lalu jalankan ulang `run_all.py`. Contoh: `benda.k` (bentuk), `bidang.theta_deg`,
`bidang.mu_s`, `eksperimen.sudut_deg`, `sensor.encoder_ppr`. Dari Python:
```python
import rotasi as ro
p = ro.params_dari_config(ro.muat_config("config.json"), theta_deg=35, k=1.0)
h = ro.simulasi(p); print(h["t_L"])
```

## Asumsi yang HARUS diganti dengan data sendiri
mu_s, mu_k, dimensi benda, spesifikasi encoder dan sensor jarak pada `config.json` berstatus ASUMSI orde besar
(lihat `sumber_parameter`). Ukur ulang di laboratorium, lalu perbarui nilainya.

## Batas keberlakuan model
Benda tegar; bidang miring datar dan kaku; tanpa hambatan guling; hambatan udara kuadratik dengan Cd tetap;
mu_s dan mu_k konstan; tanpa pantulan atau gerak lateral; dt = 1 ms.

## Laporan
Kompilasi ulang: `cd laporan && pdflatex Laporan_Rotasi.tex` (jalankan dua kali agar referensi silang terbaca).
