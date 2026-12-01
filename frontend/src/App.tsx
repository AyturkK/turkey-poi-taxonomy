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
import { TaxonomyMapExplorer } from './components/TaxonomyMapExplorer'
import { TurkishPhraseAnalyzer } from './components/TurkishPhraseAnalyzer'
import './App.css'

type ApiStatus = 'checking' | 'connected' | 'unavailable'
type ActivePage =
  | 'overview'
  | 'map'
  | 'components'
  | 'lab'
  | 'analyzer'
  | 'calibration'
  | 'debug'

function getInitialPage(): ActivePage {
  if (typeof window !== 'undefined' && window.location.hash.startsWith('#map')) {
    return 'map'
  }
  return 'overview'
}

function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')
  const [activePage, setActivePage] = useState<ActivePage>(getInitialPage)
  const [mapInitialTaxonomyId, setMapInitialTaxonomyId] = useState<string | null>(
    null,
  )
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

  useEffect(() => {
    const syncFromHash = () => {
      if (window.location.hash.startsWith('#map')) {
        setActivePage('map')
      }
    }
    window.addEventListener('hashchange', syncFromHash)
    return () => window.removeEventListener('hashchange', syncFromHash)
  }, [])

  const openPage = (page: ActivePage, taxonomyId?: string | null) => {
    setActivePage(page)
    if (page === 'map') {
      setMapInitialTaxonomyId(taxonomyId ?? null)
      const nextHash = taxonomyId
        ? `#map?taxonomy=${encodeURIComponent(taxonomyId)}`
        : '#map'
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, '', nextHash)
      }
    } else if (window.location.hash.startsWith('#map')) {
      setMapInitialTaxonomyId(null)
      window.history.replaceState(null, '', window.location.pathname)
    }
  }

  if (activePage === 'map') {
    return (
      <TaxonomyMapExplorer
        initialTaxonomyId={mapInitialTaxonomyId}
        onBackToApp={() => openPage('overview')}
      />
    )
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a
          className="brand"
          href="#overview"
          aria-label="Atlas ana sayfa"
          onClick={(e) => {
            e.preventDefault()
            openPage('overview')
          }}
        >
          <span className="brand-mark" aria-hidden="true">A</span>
          <span>atlas</span>
        </a>

        <nav className="topbar-nav" aria-label="Ana menü">
          <button
            type="button"
            className={`nav-link ${activePage === 'overview' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('overview')}
          >
            Sistemi Keşfet
          </button>
          <button
            type="button"
            className="nav-link"
            onClick={() => openPage('map')}
          >
            Harita Gezgini
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'components' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('components')}
          >
            Bileşen Atölyesi
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'analyzer' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('analyzer')}
          >
            Metin Çözümleyici
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'lab' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('lab')}
          >
            Pipeline Deney Stüdyosu
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'calibration' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('calibration')}
          >
            Uzman &amp; Kalibrasyon
          </button>
          <button
            type="button"
            className={`nav-link ${activePage === 'debug' ? 'nav-link--active' : ''}`}
            onClick={() => openPage('debug')}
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
        <PipelineLab onOpenInMap={(taxonomyId) => openPage('map', taxonomyId)} />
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
