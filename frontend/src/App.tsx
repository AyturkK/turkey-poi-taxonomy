import { useEffect, useState } from 'react'
import { fetchHealth } from './api/health'
import { CalibrationWorkbench } from './components/CalibrationWorkbench'
import {
  ComponentWorkbench,
  type WorkbenchModuleId,
} from './components/ComponentWorkbench'
import { DeveloperDebugPage } from './components/DeveloperDebugPage'
import { PipelineLab } from './components/PipelineLab'
import {
  SystemShowcase,
  type ShowcaseTargetPage,
} from './components/SystemShowcase'
import { TurkishPhraseAnalyzer } from './components/TurkishPhraseAnalyzer'
import './App.css'

type ApiStatus = 'checking' | 'connected' | 'unavailable'
type ActivePage =
  | 'overview'
  | 'components'
  | 'lab'
  | 'analyzer'
  | 'calibration'
  | 'debug'

function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')
  const [activePage, setActivePage] = useState<ActivePage>('overview')
  const [workbenchSeed, setWorkbenchSeed] = useState<{
    module?: WorkbenchModuleId
    nonce: number
  }>({ nonce: 0 })
  const [analyzerSeed, setAnalyzerSeed] = useState<{
    phrase?: string
    menu?: string
    mode?: 'single' | 'corpus'
    nonce: number
  }>({ nonce: 0 })

  const handleShowcaseNavigate = (
    page: ShowcaseTargetPage,
    options?: {
      phrase?: string
      menu?: string
      analyzerMode?: 'single' | 'corpus'
      workbenchModule?: WorkbenchModuleId
    },
  ) => {
    if (page === 'analyzer' && options) {
      setAnalyzerSeed((prev) => ({
        phrase: options.phrase,
        menu: options.menu,
        mode: options.analyzerMode,
        nonce: prev.nonce + 1,
      }))
    }
    if (page === 'components' && options?.workbenchModule) {
      setWorkbenchSeed((prev) => ({
        module: options.workbenchModule,
        nonce: prev.nonce + 1,
      }))
    }
    setActivePage(page)
  }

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
            Sistemi Keşfet
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'components' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('components')}
          >
            Bileşen Atölyesi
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
            className={`nav-link ${activePage === 'lab' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('lab')}
          >
            Pipeline Deney Stüdyosu
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'calibration' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('calibration')}
          >
            Uzman &amp; Kalibrasyon
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'debug' ? 'nav-link--active' : ''}`}
            onClick={() => setActivePage('debug')}
          >
            Geliştirici Debug
          </button>
        </nav>

        <span className="project-label">POI TAXONOMY LAB</span>
      </header>

      {activePage === 'components' ? (
        <ComponentWorkbench
          initialModule={workbenchSeed.module}
          moduleNonce={workbenchSeed.nonce}
        />
      ) : activePage === 'debug' ? (
        <DeveloperDebugPage />
      ) : activePage === 'lab' ? (
        <PipelineLab />
      ) : activePage === 'analyzer' ? (
        <TurkishPhraseAnalyzer
          initialPhrase={analyzerSeed.phrase}
          initialMenu={analyzerSeed.menu}
          initialMode={analyzerSeed.mode}
          seedNonce={analyzerSeed.nonce}
        />
      ) : activePage === 'calibration' ? (
        <CalibrationWorkbench />
      ) : (
        <SystemShowcase
          apiStatus={apiStatus}
          statusLabel={statusLabel}
          onNavigate={handleShowcaseNavigate}
        />
      )}

      <footer className="footer">
        <span>Bitirme çalışması araştırma prototipi</span>
        <span>Geliştirme aşamasında</span>
      </footer>
    </main>
  )
}

export default App
