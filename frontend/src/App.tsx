import { useEffect, useState } from 'react'
import { fetchHealth } from './api/health'
import { CalibrationWorkbench } from './components/CalibrationWorkbench'
import { PipelineLab } from './components/PipelineLab'
import { TurkishPhraseAnalyzer } from './components/TurkishPhraseAnalyzer'
import './App.css'

type ApiStatus = 'checking' | 'connected' | 'unavailable'
type ActivePage = 'overview' | 'lab' | 'analyzer' | 'calibration'

function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')
  const [activePage, setActivePage] = useState<ActivePage>('lab')

  useEffect(() => {
    let isMounted = true

    fetchHealth()
      .then(() => {
        if (isMounted) setApiStatus('connected')
      })
      .catch(() => {
        if (isMounted) setApiStatus('unavailable')
      })

    return () => {
      isMounted = false
    }
  }, [])

  const statusLabel = {
    checking: 'Bağlantı kontrol ediliyor',
    connected: 'Backend bağlantısı hazır',
    unavailable: 'Backend bağlantısı kurulamadı',
  }[apiStatus]

  return (
    <main className="app-shell">
      <header className="topbar">
        <a
          className="brand"
          href="#overview"
          aria-label="Atlas ana sayfa"
          onClick={(e) => {
            e.preventDefault()
            setActivePage('overview')
          }}
        >
          <span className="brand-mark" aria-hidden="true">A</span>
          <span>atlas</span>
        </a>

        <nav className="topbar-nav" aria-label="Ana menü">
          <button
            type="button"
            className={`nav-link ${activePage === 'overview' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('overview')}
          >
            Genel Bakış
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'lab' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('lab')}
          >
            Pipeline Deney Stüdyosu
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'analyzer' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('analyzer')}
          >
            Metin Çözümleyici
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'calibration' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('calibration')}
          >
            Uzman &amp; Kalibrasyon
          </button>
        </nav>

        <span className="project-label">POI TAXONOMY LAB</span>
      </header>

      {activePage === 'lab' ? (
        <PipelineLab />
      ) : activePage === 'analyzer' ? (
        <TurkishPhraseAnalyzer />
      ) : activePage === 'calibration' ? (
        <CalibrationWorkbench />
      ) : (
        <>
          <section className="hero" aria-labelledby="page-title">
            <p className="eyebrow">TÜRKİYE · MEKÂN VERİSİ</p>
            <h1 id="page-title">Mekânları anlamlandırın.</h1>
            <p className="intro">
              Farklı kaynaklardan gelen POI verilerini inceleyin, kavramları keşfedin
              ve kanıta dayalı bir kategori ağacı oluşturun.
            </p>

            <div className="hero-actions">
              <div className={`connection-card connection-card--${apiStatus}`} role="status">
                <span className="status-indicator" aria-hidden="true" />
                <span>{statusLabel}</span>
              </div>
              <button
                type="button"
                className="hero-cta"
                onClick={() => setActivePage('lab')}
              >
                Pipeline Deney Stüdyosu →
              </button>
            </div>
          </section>

          <section className="workflow" aria-label="Araştırma akışı">
            <article className="workflow-step">
              <span className="step-number">01</span>
              <h2>Veriyi içe aktarın</h2>
              <p>Kaynak adaptörleri veriyi ortak bir biçime hazırlar.</p>
            </article>
            <article className="workflow-step">
              <span className="step-number">02</span>
              <h2>Kavramları keşfedin</h2>
              <p>Yöntemleri aynı koşullarda deneyip sonuçlarını karşılaştırın.</p>
            </article>
            <article className="workflow-step">
              <span className="step-number">03</span>
              <h2>Taksonomiyi değerlendirin</h2>
              <p>Önerileri örnekler ve izlenebilir kanıtlarla gözden geçirin.</p>
            </article>
          </section>
        </>
      )}

      <footer className="footer">
        <span>Bitirme çalışması araştırma prototipi</span>
        <span>Geliştirme aşamasında</span>
      </footer>
    </main>
  )
}

export default App
