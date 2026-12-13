# Demo kopya kâğıdı (4-5 dakika)

Bu dosya yalnızca sunum içindir; teslim zip'ine girmez.

## Demodan önce

- C: diskinde en az 300 MB boş yer olsun (gün içinde 4 MB'a kadar düştü).
- GUI'yi başlat ve bir kez tam koşu yap; model önbelleği ısınır, koşu yaklaşık 2-2,5 dakika sürer:
  `.venv\Scripts\python -m streamlit run app/streamlit_app.py` → http://localhost:8501
- Görev metni (Workflow Runner ekranına yapıştır):

  > Rank the FiQA-2018 answers for the test questions with TF-IDF, BM25 (k1=0.9, b=0.4) and dense
  > retrieval (all-MiniLM-L6-v2), top 100 results per query. Detect length outliers and near-duplicate
  > answers, and compare the three algorithms.

- Plan sorusuna "Yes, approve", aykırı değer sorusuna "No" (tutar) ya da "Yes" (çıkarır) de.
- Göster: 6 ajanın durumu ve LLM çağrıları, başlatma ve rapor mesajları, sonra Results & Analysis ekranı.

## Kod değiştirdikten sonra (her seferinde)

1. Dosyayı kaydet.
2. Streamlit'in çalıştığı terminalde `Ctrl+C`, sonra aynı komutla yeniden başlat. Python modülleri
   bellekte kalır; yeniden başlatmazsan `src/params.py` değişikliği garanti görünmez.
3. Workflow Runner → **New conversation** → görev metni → onayla.

Terminalden denemek istersen: `.venv\Scripts\python -m src.agents.cli "<görev>"`

## 1. Parametre değiştir

**Kodsuz yol (en hızlı, raporda gösterildi):** ilk koşu bittikten sonra aynı sohbette takip mesajı yaz.
Ana ajan yalnızca gereken ajanları yeniden çalıştırır (kural 7):

> Set BM25 k1 to 1.2 and b to 0.75 and run only the last two agents again, with run tag bm25_k1_1.2.

Sonra Results & Analysis ekranında "Run" kutusundan `bm25_k1_1.2` etiketini seç.

**Kodla yol:** `src/params.py` içindeki değeri değiştir, yeniden başlat, yeni sohbet aç.

| Parametre (`src/params.py`) | Satır | Yeniden çalışan ajanlar | Beklenen etki (rapordaki sayılar) |
|---|---|---|---|
| `BM25_K1`, `BM25_B` | 14-15 | 5, 6 | Yalnızca BM25 değişir. k1=1.2, b=0.75 → NDCG@10 0.2348'den 0.2266'ya düşer. b büyüdükçe uzun cevaplar cezalanır (Tablo 4). |
| `TOP_K` | 7 | 5, 6 | Örneğin 10: P@k ve NDCG@10 aynı kalır; MAP@100 ve Recall@100 yalnızca 10 sonuca bakar, düşer; arama biraz hızlanır. |
| `CORPUS_FRACTION` | 36 | 5, 6 | 0.1 → daha hızlı, skorlar yükselir (daha az dikkat dağıtıcı cevap): dense NDCG@10 0.570, BM25 0.385, TF-IDF 0.341 (Tablo 6). Sıralama değişmez. |
| `NDCG_K` | 9 | 6 | Ölçünün adı değişir (NDCG@5 vb.). NDCG@5: TF-IDF 0.146, BM25 0.214, dense 0.344 (Tablo 3). |
| `OUTLIER_IQR_FACTOR` | 26 | 4, 5, 6 | Büyürse sınırlar genişler, daha az uzunluk aykırı değeri çıkar (1.5'te 204 kısa + 358 uzun). |
| `NEAR_DUP_THRESHOLD` | 27 | 4, 5, 6 | Düşerse (örneğin 0.95) daha çok yakın kopya bulunur (0.98'de 81). |

Kaçın: `EMBED_MODEL`, `STOP_WORDS`, `TOKEN_PATTERN` öznitelik çıkarımını yeniden gerektirir. Yeni bir
gömme modeli CPU'da yaklaşık 20 dakika kodlama demektir. Sorulursa nedenini söyle, uygulama.

## 2. Bir ajanın raporuna alan ekle

İki adım. Sayı her zaman koddan gelir, LLM'den değil; bu ödevde notlandırılıyor.

1. Ajanın aracının döndürdüğü sözlüğe yeni anahtarı ekle.
2. `src/agents/task_agents.py` içinde o ajanın `AgentSpec` görev cümlesinin sonuna
   "Always include <alan> in your report." ekle. Böylece LLM alanı raporuna yazar.

| Ajan | Dosya ve fonksiyon | Raporun kurulduğu yer |
|---|---|---|
| 1 Transformation | `src/tools/transform.py`, `transform_dataset` | `return {...}` |
| 2 Filtering | `src/tools/filtering.py`, `filter_dataset` | satır 47, `return {...}` |
| 3 Feature extraction | `src/tools/features.py`, `extract_features` | `return {...}` |
| 4 Outlier detection | `src/tools/outliers.py`, `detect_outliers` / `apply_outlier_decision` | `return {...}` |
| 5 Execution | `src/tools/retrieval.py`, `run_algorithms` | `report["algorithms"][method] = {...}` |
| 6 Evaluation | `src/tools/evaluation.py`, `evaluate_runs` | `report = {...}` |

`AgentSpec` görev cümleleri `task_agents.py` satır 182-217 arasında. Ana ajan araç sonuçlarını
`outputs` ve `examples` dışında olduğu gibi görür (`_compact`).

**Hazır örnek A, Execution agent: saniyede sorgu.** `retrieval.py` içinde `"peak_memory_mb": ...`
satırının altına:

```python
            "queries_per_second": round(nq / m_search["seconds"], 1),
```

`task_agents.py` içinde execution agent görevinin sonuna:
`" Always include queries_per_second of each algorithm in your report."`

Beklenen (2026-12-19'da denendi): TF-IDF yaklaşık 740, BM25 yaklaşık 2.100, dense yaklaşık 300 sorgu/s.
Yorum: dense aramanın süresi neredeyse tamamen soruların kodlanmasıdır; BM25 sorgusu TF-IDF'ten hızlı,
çünkü sorgu vektörü ham terim sayısıdır, TF-IDF dönüşümü gerekmez.

**Hazır örnek B, Filtering agent: toplam çıkarılan belge.** `filtering.py` içinde `"docs": {...}`
sözlüğüne:

```python
                 "removed_total": n_docs - len(docs),
```

Beklenen: 40 (38 boş belge + 2 birleştirilen kopya).

## 3. Bir ajanı kapat

`src/params.py` satır 30:

```python
DISABLED_AGENTS: list[str] = ["outlier_detection_agent"]
```

Yeniden başlat, yeni sohbet aç. Ana ajanın planı ajanın atlandığını söyler, monitörde 5 ajan görünür.
Geri açmak için listeyi boşalt: `[]`.

| Kapatılan ajan | Etki |
|---|---|
| `outlier_detection_agent` | Kullanıcıya aykırı değer sorusu gelmez; 57.598 belgenin hepsi sıralanır. Sonuç aykırı değerler tutulduğundaki gibidir (Tablo 1); çıkarmanın etkisi zaten küçüktü (NDCG@10 farkı < 0.004, Tablo 5). |
| `evaluation_agent` | Sıralamalar üretilir ama kalite ölçüsü yok; ana ajanın özeti yalnızca süre ve bellek verir. Results ekranı o etiketin önceki değerlendirmesini gösterir. |
| `execution_agent` | Yeni sıralama yok; değerlendirme ajanı aynı etiketin önceki koşusunu ölçer, sonuçlar eskidir. |
| `feature_extraction_agent`, `filtering_agent`, `transformation_agent` | Sonraki ajanlar `workspace/` içindeki önceki koşunun dosyalarını kullanır; sonuçlar değişmez, yalnızca koşu kısalır. Boş bir workspace'te iş akışı durur ve ana ajan hangi adımın başarısız olduğunu söyler (kural 10). |

Kapatma kodda uygulanır: ana ajan kapalı ajanı araç olarak hiç görmez (`main_agent.py`,
`build_main_agent`). Aykırı değer ajanı kapalıyken önceki koşunun maskesi de kullanılmaz
(`retrieval.py`, `select_documents`).

## 4. Yeni bir ölçü ekle (örnek: MRR@10)

2026-12-19'da denendi; Results ekranı yeni ölçüyü kendiliğinden gösterir. İki dosya, değerlendirme
ajanı yeniden çalışır.

1. `src/tools/metrics.py` içinde `def ndcg_at_k` satırının üstüne:

```python
def reciprocal_rank(ranked, rel, k):
    """1 / rank of the first relevant document in the top k (0 if none)."""
    for i, d in enumerate(ranked[:k], start=1):
        if d in rel:
            return 1 / i
    return 0.0
```

2. `src/tools/evaluation.py` içinde `row[f"Recall@{params.RECALL_K}"] = ...` satırının altına:

```python
                row[f"MRR@{params.NDCG_K}"] = metrics.reciprocal_rank(ranked, r, params.NDCG_K)
```

Takip mesajı: "Evaluate the main run again." Beklenen MRR@10: TF-IDF 0.2052, BM25 0.2863, dense 0.4442.
Yorum: dense ilk ilgili cevabı ortalama daha üst sıraya koyuyor (MRR = 1 / ilk ilgili cevabın sırası).

## 5. Değerlendirmeyi dev sorularıyla yap

Kodsuz: takip mesajı "Rerun the algorithms and the evaluation on the dev queries with run tag dev."
Kodla: `src/params.py` satır 38 `QUERY_SPLIT = "dev"`. Beklenen (denendi): 500 soru, NDCG@10 TF-IDF 0.1812,
BM25 0.2432, dense 0.3881. Sıralama testtekiyle aynı; yöntemler arasındaki fark tesadüf değil.

## 6. Ajan davranışını değiştir (istem)

- Ana ajanın kuralları: `src/agents/main_agent.py`, `MAIN_INSTRUCTIONS` (satır 11-49). Örneğin özetin
  Türkçe olmasını isterse kural 9'un sonuna "Write the final answer in Turkish." ekle.
- Bütün görev ajanlarının ortak kuralları: `src/agents/task_agents.py`, `COMMON_RULES` (satır 19-33).
- Tek bir ajanın rolü: aynı dosyada o ajanın `AgentSpec` görev cümlesi.
- LLM modeli: `.env` içinde `LLM_MODEL_ID` (anahtarı ekranda gösterme). Sıcaklık 0: `src/agents/llm.py`.

## Etkiyi anlatma kalıbı

1. Neyi değiştirdim, hangi dosyada.
2. Hangi ajanlar yeniden çalıştı, neden (veri akışı: 1 → 2 → 3 → 4 → 5 → 6).
3. Hangi sayı değişti, öncesi ve sonrası (Results & Analysis ekranında iki etiketi karşılaştır).
4. Neden: TF-IDF ve BM25 kelime eşleşmesine bakar, dense anlama bakar; parametre bunlardan hangisini etkiliyor.

## Sorun çıkarsa

- Ajan bekliyorsa: ekrandaki soru kutusunu cevapla.
- Monitörde hata: mesajı oku; ana ajan iki denemeden sonra durur ve hatayı söyler.
- Her şey karışırsa: **New conversation**.
