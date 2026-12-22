<p align="center">
  <img src="assets/app_logo.png" alt="Desen AI Studio" width="140" />
</p>

<h1 align="center">Desen AI Studio v1.0</h1>

<p align="center">
  <strong>Tekstil Desinatörleri için Yapay Zekâ Destekli Kayıpsız Metraj, Ekose, Bordür &amp; Placement Desen Stüdyosu</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/UI-Edge_WebView2-0078D7?style=for-the-badge" alt="WebView2" />
  <img src="https://img.shields.io/badge/Output-100--600_DPI_Layered_PSD-31A8FF?style=for-the-badge" alt="Layered PSD" />
  <img src="https://img.shields.io/badge/GPU-Real--ESRGAN_4x-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="GPU AI Upscale" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Nedir ve Neyi Çözer?

Standart yapay zekâ görsel üreticileri kullanıcının kendi `.PNG` / `.SVG` motiflerini yeniden çizer, detayları eritir ve yazıları bozar. **Desen AI Studio** ise tekstil baskı standartlarına uygun **%100 kayıpsız desinatör mimarisi** ile çalışır:

- **Çoklu Motif Havuzu & Seçimi:** Klasörden veya dosya seçiciden 30–100+ `.PNG`, `.SVG`, `.WebP` ve tipografi/yazı PNG'si yükleyip içlerinden istediğin motifleri tıklayarak seçebilirsin.
- **Sıfır Kalite Kaybı + Akıllı GPU AI 4x Netleştirme:**
  - Yüksek çözünürlüklü PNG ve vektör `.SVG` dosyaları **asla yeniden çizilmeden** orijinal keskinlikleriyle yerleşir (`.SVG` dosyaları hedef DPI'da çift-matlı tam şeffaflıkla render edilir).
  - Düşük çözünürlüklü PNG'ler için iki koruma modu bulunur: **`⚡ Otomatik GPU AI Upscale`** (büyütme gerekiyorsa `Real-ESRGAN 4x` + kenar renk taşmalı şeffaflık korumalı netleştirme) veya **`🔒 Asla Büyütme`** (sadece orijinal piksel boyutunda net yerleştirme).
- **Doğal Türkçe Komut (Prompt-First) Tasarım Yönetmeni:**
  - Kalabalık düğme menüleri yerine doğal Türkçe komutla çalışır:
    - *"Seçtiğim çiçeklerle klasik bej-kırmızı ekoseli metraj desen yap"*
    - *"Etek ucu kenar metraj bordür desen yap, altta yoğun yukarı doğru seyrekleşsin"*
    - *"Metrajı olmayan tişört ön göğüs baskısı yap, yazı ortada çiçekler etrafında"*
    - *"Şort deseni yap, lacivert zemin, seyrek ve dinamik açılı dağılım"*
    - *"Pötikare / çapraz ekose / ince çizgili zemin"*
  - Çevrimdışı yerel Türkçe motorla internetsiz anında çalışır; isteğe bağlı olarak yerel **Ollama** veya kendi **Gemini API** anahtarınla hibrit olarak güçlendirilebilir.
- **Canlı `2×2 Metraj Tekrar Kontrolü` & İnce Ayar:** Tek tıkla kesintisiz tekrar ek yerlerini doğrula; 1×1 görünümde herhangi bir motife tıklayıp sürükle, döndür, büyüt/küçült veya sil.
- **100 / 150 / 200 / 300 / 600 DPI Katmanlı Adobe Photoshop `.PSD` / `.PSB` Aktarımı:**
  - `Zemin Rengi`, `Ekose / Doku Deseni` ve yerleştirilen her motif **kendi ayrı düzenlenebilir şeffaf katmanında** kaydedilir.
  - Tek tıkla **Photoshop'a Aktar (.PSD)** veya düz **PNG / TIF** baskı çıktısı alabilirsin.

---

## Kurulum ve Çalıştırma

### Gereksinimler
- Windows 10/11 (Microsoft Edge WebView2 yerleşiktir)
- Python 3.10 veya üzeri
- *(İsteğe bağlı)* NVIDIA CUDA GPU + PyTorch (`Real-ESRGAN 4x` GPU hızlandırması için — model ağırlığı `models/RealESRGAN_x4plus.pth` ilk kullanımda otomatik indirilir)

### Adımlar

```bash
git clone https://github.com/murtiuzun/desen-ai-studio.git
cd desen-ai-studio

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python app.py
```

Kurulumdan sonra doğrudan `run.bat` dosyasına çift tıklayarak da başlatabilirsin.

---

## Proje Yapısı

```text
desen-ai-studio/
├── app.py                # PyWebView masaüstü uygulaması ve JS-Python köprüsü
├── ai_director.py        # Hibrit Türkçe AI Tasarım Yönetmeni (Çevrimdışı NLP / Ollama / Gemini)
├── pattern_engine.py     # 300 DPI prosedürel ekose/pötikare & metraj/bordür/placement motoru
├── upscale_engine.py     # Dual-Matte SVG motoru & RTX GPU Real-ESRGAN 4x alfa-korumalı büyütücü
├── psd_writer.py         # Yerel 100-600 DPI çok katmanlı Adobe Photoshop .PSD/.PSB yazıcı
├── ui/
│   └── index.html        # Sade, komut odaklı koyu/açık temalı masaüstü arayüz
├── assets/
│   ├── app_logo.png      # Uygulama logosu
│   └── app_icon.ico      # Windows uygulama ikonu
├── run.bat               # Taşınabilir başlatıcı
├── requirements.txt
└── LICENSE
```

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında açık kaynak olarak sunulmaktadır.  
© 2026 **MurtiUzun (MURTİ UZUN)**
