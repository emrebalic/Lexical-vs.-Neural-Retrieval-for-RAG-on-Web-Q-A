# Sunum hazırlığı (pazartesi)

Bu dosya yalnızca sunum içindir; teslim zip'ine girmez. Değişiklik tarifleri `docs/DEMO.md` içinde.

## Sunumun akışı (yaklaşık 5 dakika)

1. **Tek cümlelik özet (30 sn):** "RAG sistemlerinde cevap, retriever'ın getirdiği metin kadar iyidir.
   FiQA finans soru-cevap verisinde klasik kelime tabanlı yöntemlerle (TF-IDF, BM25) sinirsel yoğun
   retrieval'ı (MiniLM) aynı koşullarda karşılaştırdım; işi bir ana ajan ve altı görev ajanı yapıyor."
2. **Mimari (1 dk):** Kullanıcı yalnızca ana ajanla konuşur. Ana ajan planı onaylatır, sonra altı ajanı
   sırayla başlatır: dönüştürme → filtreleme → öznitelik → aykırı değer → çalıştırma → değerlendirme.
   Ajanlar veriyi görmez; Python araçları `workspace/` klasöründeki dosyaları okuyup yazar ve LLM'e
   yalnızca sayı ve dosya yolu döner.
3. **Canlı koşu (2,5 dk):** Workflow Runner → görev → "Yes, approve" → aykırı değer sorusu → "No".
   Koşarken monitörü göster: hangi ajan çalışıyor, ana ajanın ona verdiği talimat, dönen rapor, LLM
   çağrıları ve token sayıları.
4. **Sonuç (1 dk):** Results & Analysis: dense NDCG@10 0.368, BM25 0.235, TF-IDF 0.168; üç fark da
   anlamlı (Wilcoxon). Neden: kelime uyuşmazlığı. Bedeli: korpusun bir kez kodlanması (CPU'da 20 dk).

Ezber cümleler:
- "Her sayı bir araçtan gelir; LLM hesap yapmaz. Bunu loglardan gösterebilirim."
- "Onaylar kodda zorlanır, yalnızca istemde değil: plan onaylanmadan hiçbir ajan başlamaz."

## Mantık soruları ve kısa cevaplar

### Genel

**Neden bu üç algoritma?** Aynı ailede (sıralama) üç kuşak: TF-IDF temel çizgi (vektör uzayı modeli),
BM25 onun olasılıksal iyileştirmesi ve endüstri standardı, dense ise sinirsel yaklaşım. Böylece
"kelime eşleşmesi mi, anlam mı?" sorusu doğrudan ölçülür.

**RAG nerede?** Proje RAG'in retrieval adımını ölçüyor. Cevap üretme (LLM'in cevabı yazması) kapsam
dışı; retrieval kötüyse üretim de kötü olacağı için önce bu adım karşılaştırıldı. Gelecek çalışma
olarak raporda var.

**Neden FiQA?** Gerçek web soru-cevap verisi (StackExchange, Reddit), insan yapımı ilgililik
yargıları var, BEIR'in parçası; bu yüzden sonuçlarımızı yayımlanmış değerlerle karşılaştırabildim
(BM25 0.236, bizimki 0.2348).

**Train bölümünü neden kullanmadın?** Hiçbir model eğitilmedi; dense model hazır (zero-shot). 500 dev
sorusu yalnızca BM25 parametrelerini seçmek için, 648 test sorusu bütün raporlanan skorlar için.
Test sorularına hiç dokunmadan ayar yapmak, skorun iyimser çıkmasını önler.

### Algoritmalar

**TF-IDF nasıl çalışıyor?** Belge ve soru, terim ağırlıklarından oluşan vektörlere dönüşür.
tf alt-doğrusal (1 + log tf: bir kelimenin 10 kez geçmesi 10 kat önemli değildir), idf nadir
kelimelere ağırlık verir, satırlar L2 ile normalize edilir; skor kosinüs benzerliğidir.
Kod: `src/tools/retrieval.py` (`TfidfTransformer(sublinear_tf=True)`).

**BM25 nasıl çalışıyor, TF-IDF'ten farkı ne?**
`skor = Σ idf · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))`, idf = ln(1 + (N − df + 0.5)/(df + 0.5)).
İki fark: (1) **tf doygunluğu**: k1 ile tf'nin katkısı bir tavana yaklaşır; (2) **uzunluk
normalizasyonu**: b ile uzun belgeler, kelimeyi sırf uzun oldukları için çok içermelerinden dolayı
ödüllendirilmez. Kod: `bm25_weights`, `src/tools/retrieval.py`.

**k1 ve b ne demek, neden 0.9 ve 0.4?** k1: tf'nin ne kadar çabuk doyduğu (0 → tf önemsiz, büyük →
TF-IDF'e yakın). b: uzunluk cezasının gücü (0 → hiç, 1 → tam). 0.9/0.4 Lucene/Pyserini
varsayılanları (BEIR de bunu kullanır); dev sorularındaki ızgara aramada da en iyisi çıktı
(Tablo 4). Büyük b kötü: FiQA'da uzun cevaplar genelde bilgilidir, cezalandırmak zarar verir.

**Dense retrieval nasıl çalışıyor?** all-MiniLM-L6-v2 (6 katmanlı, 384 boyutlu bir sentence
transformer, yaklaşık 1 milyar cümle çiftiyle karşıtsal öğrenme ile eğitilmiş) her belgeyi ve soruyu
bir vektöre çevirir; vektörler normalize, skor kosinüs (nokta çarpım). Belgeler bir kez kodlanıp
önbelleğe alınır (1.229 s); sorgu anında yalnızca 648 soru kodlanır (yaklaşık 2 s).

**Dense neden daha iyi?** Kelime uyuşmazlığı: soru "Where should I park my emergency fund?", iyi
cevap "savings account", "money market" der. TF-IDF ve BM25 ortak kelime arar, dense anlamı
karşılaştırır. Fark +0.133 NDCG@10 (BM25'e göre %57).

**Dense'in zayıf yanı?** Korpusu kodlamak pahalı (CPU'da saniyede 46 cevap, 20 dakika), %50 daha
fazla bellek, model en fazla 256 token okur (uzun cevapların sonu kesilir), tam kelime eşleşmesi
gereken yerde (hisse kodu, sayı) kaçırabilir. BM25 modelsizdir, ucuzdur, değişen korpusa anında uyar.

**Arama nasıl yapılıyor, indeks var mı?** Kesin (brute-force) arama: TF-IDF ve BM25 için seyrek
matris çarpımı, dense için yoğun matris çarpımı; her soru için ilk 100 belge alınır. Yaklaşık en
yakın komşu (ANN) kullanılmadı; 57 bin belgede gerek yok, gelecek çalışmada var.

### Değerlendirme

**Neden NDCG@10 ana ölçü?** Sıralamanın üstüne daha çok ağırlık verir (log2 indirim); kullanıcı ve
RAG ilk birkaç sonucu okur. BEIR'in ana ölçüsü olduğu için karşılaştırılabilir. Yargılar ikili
(ilgili/değil), kazanç doğrusal.

**MAP@100, Recall@100, P@k ne söylüyor?** P@k: ilk k'daki ilgili oranı. Recall@100: ilgili
cevapların ne kadarı ilk 100'de (RAG'de "bulunabilirlik"). MAP: her ilgili cevabın bulunduğu
noktadaki precision'ların ortalaması, ilgili sayısına bölünür (trec_eval tanımı).

**Neden Wilcoxon, neden t-testi değil?** Aynı 648 soruda eşleştirilmiş karşılaştırma; soru başına
NDCG normal dağılmaz (çok sayıda 0 var), Wilcoxon işaretli sıra testi parametrik değildir. p ≤ 2·10⁻¹⁴:
farklar şansla açıklanamaz.

**Overlap ve Kendall tau neden?** Yöntemlerin aynı cevapları bulup bulmadığını ölçmek için.
Kelime tabanlı ve dense listeler ilk 10'da yalnızca %16-17 örtüşüyor: farklı cevaplar buluyorlar
(hibrit yöntem için güçlü bir gerekçe). Tau yalnızca iki listede ortak olan belgeler üzerinden: ilk
sürümde birleşim üzerinden hesaplanıyordu ve ortak olmayan belgeleri uyumsuz sayıyordu, düzelttim.

### Veri hazırlama ve aykırı değerler

**Filtreleme ne yaptı?** 38 boş cevap çıktı, 2 birebir kopya birleşti (yargıları korunarak), yargısı
olmayan 2 soru çıktı. Sonuç 57.598 cevap.

**Aykırı değerler nasıl bulunuyor?** İki tür: (1) uzunluk: kelime sayısı çok çarpık olduğu için
log(1 + kelime) üzerinde IQR sınırları (Q1 − 1.5·IQR, Q3 + 1.5·IQR) → 11.5 kelimeden kısa 204, 744
kelimeden uzun 358 cevap; (2) yakın kopya: gömmelerin kosinüs benzerliği ≥ 0.98 → 81 cevap. Toplam 643
(%1.1). Kod: `src/tools/outliers.py`.

**Neden kaldırmadın?** Kaldırmak NDCG@10'u 0.004'ten az değiştiriyor ama 27 test yargısını siliyor ve
4 test sorusunu hiç ilgili cevapsız bırakıyor. Kısa ya da uzun bir cevap yanlış veri değil; kaldırmak
değerlendirmeyi bozar. Karar kullanıcıya soruluyor; araç onaysız silmeyi reddediyor.

**Yakın kopya araması neden yavaş büyüyor?** Her belge önceki bütün belgelerle karşılaştırılıyor:
karesel (57 bin² ≈ 3,3 milyar çarpım, 1.024'lük bloklarla). Ölçekleme tablosunda en hızlı büyüyen adım.

### Ajanlar

**Bir ajan nasıl çalışıyor?** smolagents `ToolCallingAgent`: LLM'e rolü, kuralları, araçların
şeması (ad, açıklama, argümanlar) ve o ana kadarki adımlar gider; LLM bir araç çağrısı döndürür,
framework Python fonksiyonunu çalıştırır, sonucu belleğe ekler; `final_answer` çağrılana kadar
tekrar eder (görev ajanı en çok 6, ana ajan 30 adım). Model Claude Haiku 4.5, sıcaklık 0.

**Ana ajan görev ajanlarını nasıl çağırıyor?** Her görev ajanı, ana ajan için bir araç
(`StartTaskAgent`): tek argümanı talimat metni. Araç alt ajanı çalıştırır ve
`{agent, status, report, tool_results}` döner; ana ajan aracın kendi sayılarını görür.

**LLM'e veri gitmediğini nasıl garanti ediyorsun?** Araçlar veriyi okur ama yalnızca sayı, dosya yolu
ve istatistik döndürür; metin hiç dönmez. Her LLM çağrısı (gönderilen mesaj ve cevap) loglanır
(`logs/llm_calls_*.jsonl`), kontrol edilebilir.

**Sayıların LLM'den gelmediğini nasıl garanti ediyorsun?** Kural: her sayı araç sonucundan kopyalanır,
fark, oran ve yüzde araç tarafından hesaplanır (`evaluate_rankings` bunları döndürür). Dürüst örnek:
prova sırasında ana ajanın süre oranını kendisi hesapladığını (ve yanlış hesapladığını) loglarda
yakaladım; çözüm istemi sıkılaştırmak değil, değerlendirme aracına süre ve bellek oranlarını eklemekti.
Sonraki koşuda bütün oranlar araçtan geldi.

**Onaylar nasıl zorlanıyor?** Kodda: plan onaylanmadan `StartTaskAgent` başlatmayı reddeder; bir ajan
çalışırken ikincisini reddeder; `apply_outlier_decision(remove=True)` kullanıcı `ask_user` ile
onaylamadıysa reddeder. Onay kullanıcının cümlesinden ayrıştırılır (`is_approval`: "no", "do not" →
red). Takip isteğinde plan yeniden onaylanır.

**Takip isteğinde ne oluyor?** Ana ajan konuşmayı hatırlar ve yalnızca gereken ajanları çalıştırır:
BM25 parametresi değişirse yalnızca çalıştırma ve değerlendirme; yeni sonuç önceki koşuyla araçta
karşılaştırılır (`compare_with`).

**Bir araç hata verirse?** Görev ajanı bir kez düzeltip dener; ana ajan ajanı en çok bir kez yeniden
başlatır; yine olmazsa durur ve hangi adımın hangi hatayla düştüğünü söyler (kural 10). Bu kural,
bir hatanın ajanı 31 kez denemeye ve sonuç yerine genel tavsiye yazmaya ittiği bir olaydan sonra
eklendi.

**Bir ajanı kapatabilir misin?** `src/params.py` içinde `DISABLED_AGENTS`; ana ajan o ajanı araç
olarak hiç görmez. Tarif: `docs/DEMO.md`, bölüm 3.

### Maliyet ve sınırlamalar

**Ne kadar sürüyor?** Tam koşu yaklaşık 2-2,5 dakika ve 25-33 LLM çağrısı; araçların kendi süresi
yaklaşık 21 s, gerisi LLM. LLM süresi veri boyutundan bağımsız, çünkü veri LLM'e gitmiyor.

**Sınırlamalar:** yalnızca CPU (disk CUDA sürümünü kaldırmadı), tek veri seti ve tek gömme modeli,
ikili yargılar, kesin arama, cevap üretimi ölçülmedi. Gelecek: hibrit (BM25 + dense), cross-encoder
yeniden sıralama, finansa uyarlanmış gömmeler, ANN, tam RAG cevap kalitesi.

## Bilmediğin bir soru gelirse

"Bunu ölçmedim, ama şu şekilde ölçerdim: ..." de ve ilgili parametreyi ya da aracı göster. Tahmin
edilen bir sayı söyleme; projenin ana kuralı da bu.
