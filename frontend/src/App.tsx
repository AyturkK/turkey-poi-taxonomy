import { useEffect, useState } from 'react'
import { fetchHealth } from './api/health'
import './App.css'

type ApiStatus = 'checking' | 'connected' | 'unavailable'

function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')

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
        <a className="brand" href="/" aria-label="Atlas ana sayfa">
          <span className="brand-mark" aria-hidden="true">A</span>
          <span>atlas</span>
        </a>
        <span className="project-label">POI TAXONOMY LAB</span>
      </header>

      <section className="hero" aria-labelledby="page-title">
        <p className="eyebrow">TÜRKİYE · MEKÂN VERİSİ</p>
        <h1 id="page-title">Mekânları anlamlandırın.</h1>
        <p className="intro">
          Farklı kaynaklardan gelen POI verilerini inceleyin, kavramları keşfedin
          ve kanıta dayalı bir kategori ağacı oluşturun.
        </p>

        <div className={`connection-card connection-card--${apiStatus}`} role="status">
          <span className="status-indicator" aria-hidden="true" />
          <span>{statusLabel}</span>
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

      <footer className="footer">
        <span>Bitirme çalışması araştırma prototipi</span>
        <span>Geliştirme aşamasında</span>
      </footer>
    </main>
  )
}

export default App
