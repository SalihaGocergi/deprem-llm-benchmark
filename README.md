# Deprem Sonrası Sosyal Medya Acil Durum Sınıflandırması (LLM Benchmark)

Bu proje, deprem sonrası X (Twitter) platformunda paylaşılan Türkçe tweetleri, arama-kurtarma ve lojistik süreçlerine yardımcı olmak adına Büyük Dil Modelleri (LLM) kullanarak acil durum kategorilerine göre otomatik sınıflandırmayı amaçlar. 

Proje kapsamında **SmolLM2-360M**, **TinyLlama-1.1B**, **Qwen2.5-1.5B** ve **Gemma 4-E2B** modelleri **LoRA (Low-Rank Adaptation)** yöntemiyle parametre-verimli bir şekilde fine-tuning işlemine tabi tutulmuş ve benchmark sonuçları raporlanmıştır.


## Kullanılan Seed Değerleri

Bilimsel tekrarlanabilirliği, modellerin kararlılığını (stability) ölçmek ve doğrulamak adına projede her bir model **3 farklı rassal seed** değeri ile ayrı ayrı (toplamda 3'er kez) eğitilmiştir:
* **Seed 1:** `42`
* **Seed 2:** `101`
* **Seed 3:** `2023`

Performans tablolarında yer alan metriklerin tamamı, bu 3 farklı seed çalıştırılmasından elde edilen sonuçların **Ortalama ± Standart Sapma** hesaplamasıyla elde edilmiştir.

---

## Eğitim ve Değerlendirme Scriptleri

Projenin tüm aşamalarını içeren ana kod bloğu repodaki **`main.py`** dosyası altında sunulmuştur. Bu script şu yapılandırılmış adımları sırasıyla yürütmektedir:

1. **Veri Ön İşleme Hattı (Preprocessing Pipeline):** Ham sosyal medya gürültülerinin (URL, mention, mükerrer kayıtlar vb.) temizlenmesi ve etiketlerin 5 ana kriz sınıfına harmonize edilmesi.
2. **Sınıf Dengesizliği Çözümü:** Azınlık sınıfların kaybını dengelemek amacıyla `Class Weights` hesaplanması ve CrossEntropyLoss fonksiyonuna enjekte edilmesi.
3. **Zero-Shot Baseline Değerlendirmesi:** Modellerin fine-tuning öncesi afet terminolojisindeki ham başarımlarının ölçülmesi.
4. **LoRA Fine-Tuning Döngüsü:** Belirlenen 3 farklı seed (`42`, `101`, `2023`) için PEFT/LoRA konfigürasyonu ile ağırlıklı eğitimlerin yapılması.
5. **Metrik Hesaplama ve Raporlama:** Eğitim sonrası test veri seti üzerinde Macro-F1 ve Weighted-F1 metriklerinin hesaplanıp raporlanması.

---

## Özet Benchmark Sonuçları

Aşağıdaki tablo, 3 seed'in ortalaması alınarak elde edilen nihai test sonuçlarını göstermektedir:

| Model | Parametre | FT Yöntemi | Macro-F1 (Metrik-1) | Weighted-F1 (Metrik-2) | Eğitim Süresi | Inference (ms) | Model Boyutu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SmolLM2-360M** | LoRA-r8 | Fine-tuned | 0.1020 ± 0.0000 | 0.1744 ± 0.0000 | 100.5s | 64.12 ms | 690.1 MB |
| **TinyLlama-1.1B** | LoRA-r8 | Fine-tuned | 0.9224 ± 0.0327 | 0.9300 ± 0.0269 | 95.1s | 44.88 ms | 1973.2 MB |
| **Qwen2.5-1.5B** | LoRA-r8 | Fine-tuned | 0.8954 ± 0.0058 | 0.9030 ± 0.0060 | 247.0s | 58.10 ms | 2943.6 MB |
| **Gemma 4-E2B** | LoRA-r8 | Fine-tuned | 0.9815 ± 0.0201 | 0.9823 ± 0.0166 | 167.4s | 64.12 ms | 4986.5 MB |

---

## Kurulum ve Çalıştırma Adımları (Google Colab / Yerel)

### 1. Gerekli Kütüphanelerin Kurulumu
Projenin çalışması için gerekli kütüphaneleri `requirements.txt` dosyasından yükleyebilirsiniz:

Not: Eğer Google Colab ortamında çalışıyorsanız, kütüphane çatışmalarını engellemek için kodun en başında şu komutun çalıştırılması önerilir:

!pip uninstall -y torchao
!pip install -U peft transformers accelerate bitsandbytes datasets openpyxl scikit-learn

### 2. Çalıştırma

Gerekli ortam sağlandıktan ve veri seti (tweets.xlsx) yüklendikten sonra eğitim ve değerlendirme scriptini tetiklemek için:

python main.py
