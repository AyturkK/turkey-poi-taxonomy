# Frontend

React + TypeScript arayüzü. Geliştirme sırasında `/api` istekleri Vite
üzerinden Python API'sine (`http://127.0.0.1:8000`) yönlendirilir.

Proje kökünden Python API'sini başlatın:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn poi_classifier.api.app:app --reload
```

Bu klasörde, ilk kurulumda `npm install`; ardından arayüzü başlatmak için:

```powershell
npm run dev
```

Üretim derlemesi `npm run build` komutuyla oluşturulur.
