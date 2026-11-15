# POI Taxonomy Lab

Türkiye'deki POI verilerinden açıklanabilir ve hiyerarşik mekân taksonomisi
üretmeye yönelik bitirme çalışması prototipi.

Veri kaynakları ve alım sınırları için [tasarım notuna](docs/data-ingestion.md)
bakın. Araştırma problemi ve deney tasarımı için
[araştırma tasarımına](docs/research-design.md) bakın. Mevcut kaynak adaptörleri
ve çıkarıcılar deney amaçlı prototiplerdir.

## Gereksinimler

- Python 3.11, 3.12 veya 3.13
- Node.js 22.12 veya üzeri

## Python API

Proje kökünde PowerShell ile sanal ortamı bir kez oluşturup geliştirme ve API
bağımlılıklarını kurun:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,api]"
```

API'yi çalıştırın:

```powershell
python -m uvicorn poi_classifier.api.app:app --reload
```

API belgeleri `http://127.0.0.1:8000/docs` adresindedir.

### AnythingPOI Turkey örneklemesi

`data/raw/anythingpoi_turkey_v0.1.zip` dosyasını ekledikten sonra, her Parquet
kategorisinden sabit tohumlu küçük bir örnek yazdırabilirsiniz:

```powershell
python -m poi_classifier.first
```

Bu işlem tüm kategori dosyalarını tarar, ancak bellekte her kategori için yalnızca
beş POI tutar. Tam veri kümesini belleğe yüklemez.

Aynı küçük örnekte ad n-gramlarını ve kaynaklar arasında anlamı karışık olabilen
ham `cuisine` sütununu gözlemlemek için:

```powershell
python -m poi_classifier.pilot
```

Komut varsayılan olarak `Food_and_Beverage` bölümünden 24 kayıt seçer. Bölüm,
seed, örnek sayısı ve aday destek eşiğini değiştirebilirsiniz:

```powershell
python -m poi_classifier.pilot --partition Food_and_Beverage --sample-size 50 --seed 2026 --min-support 3
```

Bu demo yöntem başarısı ölçmez. `cuisine` sütunu doğrulanmış mutfak metadatası
değildir; kategori benzeri değerler içerebildiği için burada yalnızca veri alanı
denetimi amacıyla gösterilir. Adaylar, destekleyen POI adlarıyla birlikte
incelenebilir. İlgili alanlar ve sınırlar için
[araştırma tasarımına](docs/research-design.md) bakın.

### Taksonomi ilişki önerileri

İlk aşamada sabit bir örneklemden terim adayları ve destek POI'leri çıkarılır;
boş kavram değerlendirme dosyası `data/interim/hierarchy-pilot/candidate-review.csv`
olarak yazılır:

```powershell
python -m poi_classifier.hierarchy_pilot --partition Food_and_Beverage --sample-size 500 --seed 2026 --min-support 3
```

İnceleme dosyasını kopyalayıp `place_type_candidate` ve `include_in_taxonomy`
sütunlarını `yes`, `no` veya `uncertain` ile doldurun. Ardından aynı bölüm,
örneklem, seed ve destek eşiğini koruyarak ilişki önerilerini üretin:

```powershell
python -m poi_classifier.hierarchy_pilot --partition Food_and_Beverage --sample-size 500 --seed 2026 --min-support 3 --reviewed-candidates experiments/pilots/reviewed-candidates.csv
```

İkinci aşama yalnızca insanın mekân türü ve taksonomi kavramı olarak onayladığı
adayları kullanır. İlişki hipotezleri `data/interim/hierarchy-pilot/hierarchy-proposals.csv`
dosyasına, POI kimlikleri ve yöntem ayarları ise manifestine yazılır. Öneriler
taksonomi değildir; destek kümesi subsumption'ı anlamsal `is-a` ilişkisini tek
başına doğrulamaz. Girdi örneklemi veya ayarları değişirse inceleme dosyası
geçersiz sayılır.

### Çok bölümlü sızıntısız yöntem karşılaştırması (`benchmark`)

Tüm 18 AnythingPOI Parquet bölümünden eşit sayıda POI'yi (`id` ve `name` dışında
hiçbir kategori/bölüm sütununu okumadan) kör havuzda toplayıp 5 farklı
taksonomi yaklaşımını aynı girdi üzerinde yan yana karşılaştırmak için:

```powershell
.\activate_py.ps1
python -m poi_classifier.benchmark --per-partition 30 --seed 2026 --min-support 3
```

Başlıca bayraklar:
- `--per-partition`: Her bölümden alınacak örneklem sayısı (varsayılan `30`, toplam 540 POI)
- `--seed`: Tekrarlanabilir reservoir sampling tohumu (varsayılan `2026`)
- `--min-support`: Aday/küme en az POI desteği eşiği (varsayılan `3`)
- `--partitions`: İsteğe bağlı alt bölüm listesi (örn. `--partitions Retail Services`)
- `--output-dir`: Çıktı klasörü (varsayılan `data/interim/benchmark`)
- `--refresh-sample`: Önbelleğe alınmış örneklem yerine ZIP arşivini yeniden tarar

Karşılaştırma tablosu, örnek hiyerarşi dalları ve üretilen JSON taksonomileri
`data/interim/benchmark/` altına (`summary.md`, `manifest.json`, `taxonomies/*.json`)
kaydedilir.

Embedding deneylerinin bağımlılıkları gerektiğinde ayrıca eklenebilir:

```powershell
python -m pip install -e ".[embedding]"
```

## Frontend

Yeni bir terminal açıp:

```powershell
cd frontend
npm install
npm run dev
```

Frontend, geliştirme sırasında `/api` isteklerini Python API'sine yönlendirir.
Önce Python API'sini, sonra Vite geliştirme sunucusunu başlatın.
