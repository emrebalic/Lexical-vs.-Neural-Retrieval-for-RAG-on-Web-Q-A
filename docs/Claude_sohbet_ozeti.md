# Proje özeti: sunum çalışması için (Claude sohbetine yüklenecek)

## Claude'a not

Merhaba Claude. Ben Emre Baliç (öğrenci no 25011610). Bilgi Erişim dersi (BLM3120) dönem projemi
pazartesi hocaya sunacağım. Bu dosya projenin bütün detaylarını içeriyor. Bilgisayarım yanımda yok;
benimle Türkçe konuş, cevaplarını kısa tut ve şunlara yardım et:

1. Aşağıdaki "Hocanın sorduğu sorular" bölümünden bana tek tek soru sor; cevabımı bu dosyadaki
   bilgilere göre değerlendir, eksiğimi ve yanlışımı söyle.
2. Bir kavramı anlamadığımda (BM25, NDCG, Wilcoxon, ajanlar...) basitçe açıkla.
3. Sayıları bu dosyadan al; dosyada olmayan bir sayı uydurma, "dosyada yok" de.

---

## Hocanın sorduğu sorular (başka öğrencilerin sunumlarından)

Arkadaşlarımın anlattığına göre hoca koda bakmıyor, kod değişikliği de istemedi. Herkese şunları sordu:

1. Proposal teslim ettin mi?
2. Hangi algoritmaları kullandın?
3. Hangi ajan ne yapıyor?
4. Hangi agentic AI kütüphanesini kullandın?
5. LLM olarak ne kullandın?
6. Rapordaki performans analizini göster ve açıkla.
7. Kodun uçtan uca çalıştığı bir koşu göster.

### Kısa cevaplar

**1. Proposal:** Evet, 1 sayfalık proposal teslim ettim. Proje proposal'daki gibi yapıldı: aynı veri
seti (FiQA-2018), aynı üç algoritma (TF-IDF, BM25, dense). *(Emre: teslim tarihini kendin hatırla.)*

**2. Algoritmalar (hepsi sıralama ailesinden):**
- **TF-IDF** (temel çizgi): vektör uzayı modeli; alt-doğrusal tf (1 + log tf), idf, kosinüs benzerliği.
- **BM25** (alternatif): olasılıksal model; tf doygunluğu (k1 = 0.9) ve belge uzunluğu normalizasyonu
  (b = 0.4).
- **Dense retrieval** (ileri yöntem): all-MiniLM-L6-v2 cümle gömmeleri (384 boyut), kosinüs benzerliği.
  Önceden eğitilmiş model, FiQA üzerinde eğitim yok.

**3. Ajanlar:** Bir ana ajan ve altı görev ajanı. Kullanıcı yalnızca ana ajanla konuşur.

| Ajan | Ne yapıyor |
|---|---|
| Ana ajan (orkestratör) | Planı çıkarır ve kullanıcıya onaylatır; görev ajanlarını sırayla başlatır; aykırı değerleri silmeden önce kullanıcıya sorar; sonunda üç algoritmayı karşılaştıran özeti yazar |
| 1. Data Transformation | FiQA'yı indirir, ham JSONL/TSV dosyalarını temiz tablolara çevirir (metin normalizasyonu: HTML karakterleri, Unicode, boşluklar) |
| 2. Data Filtering | 38 boş cevabı çıkarır, 2 kopyayı birleştirir, yargısız 2 soruyu çıkarır; test sorularını (648) değerlendirme için ayırır, dev sorularını (500) BM25 ayarı için tutar |
| 3. Feature Extraction | Terim sayımları, TF-IDF matrisi ve dense gömmeleri üretir (gömmeler bir kez hesaplanıp önbelleğe alınır) |
| 4. Outlier Detection | Çok kısa/uzun cevapları (log kelime sayısında IQR) ve yakın kopyaları (kosinüs ≥ 0.98) bulur; kullanıcının kararına göre çıkarır ya da tutar |
| 5. Algorithm Execution | Üç algoritmayı aynı veride çalıştırır; her soru için ilk 100 cevabı kaydeder; süre ve belleği ölçer |
| 6. Evaluation | P@k, MAP@100, NDCG@10, Recall@100 hesaplar; algoritma çiftlerini Wilcoxon testiyle karşılaştırır; farkları, oranları ve süre/bellek karşılaştırmasını da araç hesaplar |

İki önemli kural:
- **LLM'e veri gitmez.** Ajanlar Python araçları çalıştırır; araçlar dosyaları okuyup yazar ve LLM'e
  yalnızca sayı, istatistik ve dosya yolu döner.
- **Her sayı araçtan gelir, LLM hesap yapmaz.** Onaylar da kodda zorlanır: plan onaylanmadan hiçbir ajan
  başlamaz, kullanıcı onaylamadan aykırı değer silinmez.

**4. Kütüphane:** **smolagents** (Hugging Face), sürüm 1.26.0. Her ajan bir `ToolCallingAgent`: LLM
araç çağrısı döndürür, framework Python fonksiyonunu çalıştırır, sonucu LLM'e geri verir; ajan
`final_answer` diyene kadar devam eder. Ana ajan, görev ajanlarını kendi araçları olarak görür. Arayüz
Streamlit (3 ekran).

**5. LLM:** **Claude Haiku 4.5** (Anthropic). Doğrudan değil, each::labs adlı LLM yönlendiricisinin
OpenAI uyumlu API'si üzerinden kullanılıyor (bulut API, on-prem değil). Sıcaklık 0. Her LLM çağrısı
(gönderilen mesaj, cevap, token, süre) loglanıyor.

**6. Performans analizi:** aşağıda ayrıntılı (Tablolar 1-8).

**7. Uçtan uca koşu:** aşağıda adım adım.

---

## Proje bir bakışta

- **Başlık:** Lexical vs. Neural Retrieval for RAG on Web Q&A
- **Soru:** RAG'de LLM'in cevabı, retriever'ın getirdiği metin kadar iyidir. Gerçek web soru-cevap
  verisinde sinirsel (dense) bir retriever klasik kelime tabanlı yöntemlere göre ne kadar kazandırıyor,
  bedeli ne? (Proje RAG'in retrieval adımını ölçüyor; cevap üretimi kapsam dışı.)
- **Veri:** FiQA-2018 (BEIR sürümü), finans soru-cevap. StackExchange ve Reddit'ten 57.638 cevap,
  6.648 soru (train/dev/test: 5.500 / 500 / 648), ikili ilgililik yargıları. Filtrelemeden sonra
  57.598 cevap. Test sorusu başına ortalama 2,63 ilgili cevap.
- **Ortam:** Python 3.12, yalnızca CPU (diskte CUDA sürümüne yer yoktu), Windows 11, Intel i5, 8 GB RAM.
- **Rapor:** 9 sayfa (şekiller hariç 5 sayfa), 8 tablo, 10 şekil.

## Performans analizi (rapordaki tablolar)

**Tablo 1: Ana sonuç** (648 test sorusu, 57.598 cevap, aykırı değerler tutuldu)

| Algoritma | P@1 | P@10 | MAP@100 | NDCG@10 | Recall@100 | İndeks s | Arama s | Bellek MB |
|---|---|---|---|---|---|---|---|---|
| TF-IDF | 0.1481 | 0.0505 | 0.1352 | 0.1682 | 0.4761 | 0.10 | 0.32 | 113 |
| BM25 | 0.2052 | 0.0645 | 0.1893 | 0.2348 | 0.5135 | 0.07 | 0.29 | 113 |
| **Dense** | **0.3457** | **0.1045** | **0.3089** | **0.3681** | **0.7062** | 0.21* | 1.90 | 169 |

*Önbellekteki gömmeleri yükleme süresi. Korpusu bir kez kodlamak 1.229 s (20,5 dk) sürdü, saniyede
yaklaşık 46 cevap. Dense'in arama süresinin çoğu 648 soruyu kodlamak.

Yorum: Dense her ölçüde en iyi, BM25 TF-IDF'ten iyi. BM25 (0.2348) ve dense (0.3681) yayımlanmış
değerlerle uyumlu (BEIR'de BM25 0.236; MTEB'de bu model yaklaşık 0.37). Bu, uygulamanın doğru olduğunu
gösteriyor.

**Tablo 2: Anlamlılık ve uyum** (soru başına NDCG@10 üzerinde Wilcoxon işaretli sıra testi)

| Çift | NDCG@10 farkı | Overlap@10 | Kendall tau | Wilcoxon p |
|---|---|---|---|---|
| BM25 − TF-IDF | +0.0667 | 0.338 | 0.242 | 1.7·10⁻¹⁴ |
| Dense − TF-IDF | +0.2000 | 0.167 | 0.141 | 4.7·10⁻⁴³ |
| Dense − BM25 | +0.1333 | 0.159 | 0.148 | 2.8·10⁻²¹ |

Yorum: Üç fark da istatistiksel olarak anlamlı. Dense BM25'e göre %57 daha iyi. Kelime tabanlı ve
dense listeler ilk 10'da yalnızca %16-17 örtüşüyor: farklı cevaplar buluyorlar.

**Tablo 3: k'nın etkisi.** Dense her kesimde önde. NDCG@5: TF-IDF 0.146, BM25 0.214, dense 0.344.
k büyüdükçe NDCG artıyor, çünkü ilgili cevapların daha fazlası listeye giriyor.

**Tablo 4: BM25 parametreleri** (500 dev sorusunda k1 × b ızgarası). En iyisi k1 = 0.9, b = 0.4, yani
bizim varsayılanlar. Yüzey oldukça düz; büyük b en çok zarar veriyor, çünkü uzun cevaplar genelde
bilgili ve tam uzunluk normalizasyonu onları fazla cezalandırıyor. Kontrol: k1 = 1.2, b = 0.75 testte
0.2266 verdi (0.2348'den düşük).

**Tablo 5: Aykırı değerleri çıkarmanın etkisi.** IQR (log kelime sayısında) 204 kısa (11,5 kelimeden
az) ve 358 uzun (744 kelimeden fazla) cevap buldu; kosinüs ≥ 0.98, 81 yakın kopya buldu: toplam 643
(%1,1). Çıkarmak NDCG@10'u 0.004'ten az değiştiriyor ama 27 test yargısını siliyor ve 4 test sorusunu
ilgili cevapsız bırakıyor. Bu yüzden tutmak daha güvenli.

**Tablo 6: Ölçekleme** (korpusun %10 / %50 / %100'ü, yargılı cevapların hepsi tutularak).
TF-IDF ve BM25'in süresi ve belleği doğrusal artıyor. Dense'in sorgu süresi neredeyse değişmiyor
(çoğu soruları kodlamak). Korpus küçülünce skorlar artıyor (daha az dikkat dağıtıcı cevap):
%10'da dense 0.570, BM25 0.385, TF-IDF 0.341. Ama algoritmaların sırası değişmiyor.

**Tablo 7: Her ajanın araç süresi.** En hızlı büyüyen adım yakın kopya tespiti, çünkü her cevap öncekilerle
karşılaştırılıyor (karesel).

**Tablo 8: Ajanlar ve LLM maliyeti.** Tam bir koşu: 25 LLM çağrısı, yaklaşık 100 s; bunun yalnızca
yaklaşık 21 s'si araçlarda. Ana ajan 66 bin girdi token'ı gönderdi (her çağrı geçmişi taşıyor). LLM
süresi veri boyutundan bağımsız, çünkü veri LLM'e gitmiyor.

**Sonuç cümlesi:** Dense retrieval açık ara en iyi (NDCG@10 0.368; BM25 0.235; TF-IDF 0.168), farklar
anlamlı. Bedeli: korpusun bir kez kodlanması (CPU'da 20 dk), %50 daha fazla bellek, daha yavaş sorgu.
BM25 TF-IDF kadar ucuz, model gerektirmiyor, sürekli değişen veriler için uygun.

## Uçtan uca koşu (sunumda yapılacak)

1. Terminal: `.venv\Scripts\python -m streamlit run app/streamlit_app.py` → tarayıcıda http://localhost:8501
2. **Dataset Manager** ekranı: veri sayıları, dağılımlar, filtreler (kısaca göster).
3. **Workflow Runner & Agent Monitor** ekranı. Görev metni hazır gelir:
   "Rank the FiQA-2018 answers for the test questions with TF-IDF, BM25 (k1=0.9, b=0.4) and dense
   retrieval (all-MiniLM-L6-v2), top 100 results per query. Detect length outliers and near-duplicate
   answers, and compare the three algorithms." → **Start**
4. Ana ajan 6 adımlık planı sunar → **Yes, approve**.
5. Ajanlar sırayla çalışır; ekranda göster: hangi ajan çalışıyor, ana ajanın verdiği talimat, dönen
   rapor, LLM çağrıları ve token sayıları.
6. Aykırı değer sorusu gelir (204 kısa, 358 uzun, 81 yakın kopya = 643; 27'si yargılı test cevabı) →
   **No** (tut).
7. Ana ajanın son özeti: Tablo 1'deki NDCG@10 değerlerinin aynısı.
8. **Results & Analysis** ekranı: ölçüler yan yana, soru başına en iyi cevaplar, grafikler, LLM kullanımı.
9. (İsteğe bağlı) Takip mesajı: "Rerun BM25 with k1=1.2 and b=0.75 and compare it with the previous
   BM25 result." → yalnızca Execution ve Evaluation ajanları yeniden çalışır → 0.2266.

Süre: yaklaşık 2-2,5 dakika, 25-33 LLM çağrısı. Bir şey takılırsa: **New conversation**.

## Olası ek sorular ve kısa cevaplar

- **k1 ve b ne?** k1: tf'nin ne kadar çabuk doyduğu (bir kelimenin 10 kez geçmesi 10 kat önemli değil).
  b: uzunluk cezasının gücü (0 = hiç, 1 = tam).
- **Dense neden kazandı?** Kelime uyuşmazlığı: soru "Where should I park my emergency fund?", iyi cevap
  "savings account", "money market" diyor. Kelime tabanlı yöntemler ortak kelime arar, dense anlamı
  karşılaştırır.
- **Dense'in zayıf yanı?** Korpusu kodlamak pahalı; model en fazla 256 token okuyor (uzun cevapların
  sonu kesiliyor); tam kelime gereken yerde (hisse kodu, sayı) kaçırabilir.
- **NDCG neden ana ölçü?** Listenin üstüne daha çok ağırlık veriyor; kullanıcı ve RAG ilk sonuçları
  okuyor; BEIR'in ana ölçüsü, yayımlanmış değerlerle karşılaştırılabilir.
- **Neden Wilcoxon, t-testi değil?** Aynı sorularda eşleştirilmiş karşılaştırma; soru başına NDCG normal
  dağılmıyor (çok sayıda 0), Wilcoxon parametrik değil.
- **Train bölümü neden yok?** Hiçbir model eğitilmedi. Dev yalnızca BM25 ayarı için, test yalnızca
  raporlanan skorlar için; test sorularına dokunmadan ayar yapıldı.
- **Aykırı değer neden log uzunlukta?** Cevap uzunlukları çok sağa çarpık; log alınca IQR sınırları
  anlamlı oluyor.
- **Bir araç hata verirse?** Görev ajanı bir kez düzeltip dener, ana ajan bir kez yeniden başlatır;
  olmazsa durur ve hangi adımın hangi hatayla düştüğünü söyler.
- **Bir ajanı kapatmak?** `src/params.py` içinde `DISABLED_AGENTS` listesi; ana ajan o ajanı hiç görmez.
- **Parametreler nerede?** Hepsi tek dosyada: `src/params.py` (TOP_K, BM25_K1, BM25_B, eşikler...).
- **Teknik zorluklar:** (1) Disk dolu, CUDA PyTorch kurulamadı → CPU. (2) Bir hata yüzünden ana ajan bir
  aracı 31 kez denedi ve sonuç yerine genel tavsiye yazdı → "iki denemeden sonra dur, hatayı söyle"
  kuralı eklendi. (3) LLM'in kendi hesapladığı yüzdeler → bütün farkları ve oranları değerlendirme
  aracı hesaplıyor. (4) Kendall tau tanımı düzeltildi (yalnızca iki listede ortak cevaplar).
- **Gelecek çalışma:** hibrit (BM25 + dense), cross-encoder ile yeniden sıralama, finansa uyarlanmış
  gömmeler, GPU, yaklaşık en yakın komşu araması, tam RAG cevap kalitesinin ölçülmesi.
