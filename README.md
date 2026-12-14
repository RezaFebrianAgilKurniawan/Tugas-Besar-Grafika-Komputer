# Persimpangan Lalu Lintas 3D — Tugas Besar Grafika Komputer (Studi Kasus 2)

Python + NumPy + Matplotlib (mplot3d). Dijalankan dari Geany.

## Instalasi
    pip install -r requirements.txt
    # Linux (jika jendela tidak muncul):  sudo apt install python3-tk

## Menjalankan di Geany
Buka `main.py` -> tekan **F5** (Build > Execute). Pastikan perintah Execute memakai `python3`.

## Perintah lain (terminal)
| Perintah | Fungsi |
|---|---|
| `python3 main.py` | Aplikasi interaktif |
| `python3 main.py --selftest` | 8 uji otomatis -> `bukti/hasil_uji.txt` |
| `python3 main.py --render` | Gambar bukti (perspektif, ortografis, tampak atas, malam) -> `bukti/` |
| `python3 main.py --demo-transform` | Cetak hierarki, contoh T/R/S, pivot, urutan transformasi |

## Kontrol
| Input | Fungsi |
|---|---|
| Mouse kiri (seret) | Orbit kamera |
| Mouse kanan (seret) | Zoom |
| Spasi / tombol Jeda | Jeda / lanjut animasi |
| O | Perspektif <-> ortografis |
| R | Reset kamera (sudut & zoom; proyeksi tidak diubah) |
| M | Mode lampu otomatis <-> manual |
| N | Fase berikutnya (hanya mode manual) |
| D | Siang <-> malam |
| S | Simpan tangkapan layar ke `bukti/` |

## Struktur kode (main.py)
1. Matriks homogen T, S, Rx, Ry, Rz
2. Mesh primitif: box, silinder, bola
3. `Node` — graf scene, matriks lokal `T . R . S . T(-pivot)`, dunia = induk . lokal
4. Objek majemuk: kendaraan (mobil, bus), lampu lalu lintas A & B, halte, 2 pohon
5. `TrafficController` (6 fase, tak pernah 2 hijau) & `Driver` (berhenti di garis henti)
6. `Scene` (model) dan `App` (tampilan, kamera, tombol, animasi)

## Batasan yang diketahui
- Urutan gambar memakai painter's algorithm bawaan Matplotlib; pada sudut ekstrem bisa ada sisi tumpang tindih sesaat.
- Kendaraan tidak mendeteksi satu sama lain; keamanan persimpangan dijamin oleh fase lampu (kuning 2 s + semua merah 1,5 s).
- Perubahan rotasi mouse dan zoom ditangani Matplotlib (bukan kode sendiri).
