# POI Taxonomy Lab

Türkiye'deki POI verilerinden açıklanabilir ve hiyerarşik mekân taksonomisi
üretmeye yönelik bitirme çalışması prototipi.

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
