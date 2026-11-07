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
