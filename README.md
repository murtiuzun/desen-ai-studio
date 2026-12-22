<p align="center">
  <img src="assets/app_logo.png" alt="Desen AI Studio" width="140" />
</p>

<h1 align="center">Desen AI Studio v2.0 PRO</h1>

<p align="center">
  <strong>Tekstil Desinatörleri için Yapay Zekâ Destekli Kayıpsız Metraj, Zincirleme, Ekose, Varyant &amp; Renk Ayrımı Stüdyosu</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/UI-Edge_WebView2-0078D7?style=for-the-badge&logo=windows&logoColor=white" alt="WebView2" />
  <img src="https://img.shields.io/badge/Output-100--600_DPI_Layered_%26_ColorSep_PSD-31A8FF?style=for-the-badge" alt="Layered PSD" />
  <img src="https://img.shields.io/badge/GPU-Real--ESRGAN_4x-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="GPU AI Upscale" />
  <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
</p>

---

## Nedir ve Neyi Çözer?

Standart yapay zekâ görsel üreticileri kullanıcının kendi `.PNG` / `.SVG` motiflerini yeniden çizer, detayları eritir ve yazıları bozar. **Desen AI Studio** ise tekstil baskı standartlarına uygun **%100 kayıpsız desinatör mimarisi** ile çalışır:

- **Çoklu Motif Havuzu, Tek Tık Beyaz Zemin Silme (`✂`) &amp; cm Boyutlandırma:** Klasörden veya dosya seçiciden 30–100+ `.PNG`, `.SVG`, `.WebP` ve tipografi/yazı PNG'si yükleyip seçebilir, beyaz zeminli görsellerin arka planını tek tıkla şeffaflaştırabilir, her motif için ayrı `cm` baskı boyutu ve `Aralık / Boşluk (cm)` tanımlayabilirsin.
- **Sıfır Çakışma (Piksel-Maske), Tersli-Düzlü &amp; Zincirleme Motoru:**
  - Piksel maskesi çarpışma kontrolü ile motifler **asla birbirine değmez** ve belirlenen `cm` boşluğa sadık kalır (4 kenar toroidal seamless wrap dahil).
  - **Tersli-Düzlü (0°/180°)**, **Tersli-Düzlü + Aynalı**, **4 Yönlü**, **Serbest 360°** ve **Tek Yön** seçenekleri.
  - Lüks moda metrajları için **Çapraz Zincirleme (`⛓️`)**, **Baklava Kafes Zincir (`❖`)** ve **Dikey Şerit Zincir** düzenleri.
- **🎨 Gölge Korumalı CIE-LAB Renk Varyant Stüdyosu (Colorways):** Tek tıkla hazır tekstil varyantları (*Bordo &amp; Krem, Lacivert &amp; Altın, Zümrüt &amp; Ekru, Gece &amp; Gümüş, Pastel Pudra vb.*) veya özel Zemin + Motif renk seçimi — motiflerin iç ışık/gölge tonlarını bozmadan yeniden renklendirir.
- **🧵 Canlı Kumaş Dökümü &amp; 👕 Tişört Mockup Önizlemesi:** Tek tıkla `1×1`, `2×2 Metraj`, **gölgeli 3D kumaş kıvrımı** ve **tişört giyim mockup** görünümleri arasında geçiş yap; `📏` ile canlı cm cetvelini aç, `Ctrl+Z / Ctrl+Y` ile hamlelerini geri al.
- **Sıfır Kalite Kaybı + Akıllı GPU AI 4x Netleştirme:**
  - Yüksek çözünürlüklü PNG ve vektör `.SVG` dosyaları **asla yeniden çizilmeden** orijinal keskinlikleriyle yerleşir (`.SVG` dosyaları hedef DPI'da çift-matlı tam şeffaflıkla render edilir).
  - Düşük çözünürlüklü PNG'ler için **`⚡ Otomatik GPU AI Upscale`** (`Real-ESRGAN 4x` alfa-korumalı netleştirme) veya **`🔒 Asla Büyütme`** modu (`Seçenekler → Ayarlar` içinde).
- **Doğal Türkçe Komut (Prompt-First) Tasarım Yönetmeni:**
  - Kalabalık menüler yerine doğal Türkçe komutla çalışır:
    - *"Seçtiğim motiflerle çapraz zincirleme metraj desen yap, beyaz zemin"*
    - *"Seçtiğim çiçeklerle klasik bej-kırmızı ekoseli metraj desen yap"*
    - *"Etek ucu kenar metraj bordür desen yap, altta yoğun yukarı doğru seyrekleşsin"*
    - *"Metrajı olmayan tişört ön göğüs baskısı yap, yazı ortada çiçekler etrafında"*
  - Çevrimdışı yerel Türkçe motorla internetsiz anında çalışır; isteğe bağlı olarak yerel **Ollama** veya **Gemini API** ile güçlendirilebilir.
- **100–600 DPI Katmanlı `.PSD`/`.PSB` + 🌈 Spot Renk Ayrımı `.PSD` (Rotasyon / Empirme):**
  - **Photoshop (.PSD):** Zemin, ekose dokusu ve her motif ayrı düzenlenebilir şeffaf katmanda doğrudan Adobe Photoshop'ta açılır.
  - **Renk Ayrımı PSD (6 veya 8 Renk):** CIE-LAB K-Means ile baskı yüzeyini spot renk katmanlarına (`Renk_01_#HEX (%)`) böler; empirme, şablon ve rotasyon baskıya hazır hâlde çıkarır.
  - Ayrıca tek menüden **PNG**, **TIF (LZW)** ve **JPG** baskı çıktıları alınabilir.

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
├── pattern_engine.py     # 300 DPI prosedürel ekose, zincirleme, sıfır-çakışma metraj/bordür motoru
├── pro_tools.py          # CIE-LAB gölge korumalı varyant, kumaş/tişört mockup & spot renk ayrımı PSD
├── upscale_engine.py     # Dual-Matte SVG motoru, beyaz zemin silici & RTX Real-ESRGAN 4x büyütücü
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
