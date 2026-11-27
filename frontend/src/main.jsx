import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity, Aperture, ArrowUpRight, Camera, ChartNoAxesColumnIncreasing, Circle, CircleHelp,
  Clock3, FileText, FlaskConical, Focus, Layers, ScanLine, Triangle,
} from 'lucide-react';
import { dateLabel, request } from './api';
import { Capture } from './capture';
import { PageHeading } from './components';
import { Results } from './results';
import './styles.css';

const navigation = [
  ['home', 'Overview'], ['capture', 'New analysis'], ['history', 'History'], ['about', 'About'],
];
const shapeCards = [
  { name: 'Rounded', note: 'Smooth, curved outline', icon: Circle, color: '#168474' },
  { name: 'Angular', note: 'Pronounced corners', icon: Triangle, color: '#3a62a8' },
  { name: 'Flaky', note: 'Low measured thickness', icon: Layers, color: '#9a5e19' },
  { name: 'Elongated', note: 'High measured length', icon: ScanLine, color: '#7352aa' },
  { name: 'Flaky and Elongated', note: 'Both dimensional criteria', icon: Activity, color: '#b04762' },
];

const readRoute = () => window.location.hash.slice(1) || 'home';

function App() {
  const [route, setRoute] = useState(readRoute);
  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState('');
  const [record, setRecord] = useState(null);
  const [running, setRunning] = useState(false);
  const [analysisError, setAnalysisError] = useState('');
  const isRunning = useRef(false);
  const main = useRef(null);
  const [page, id] = route.split('/');

  function navigate(next) {
    window.location.hash = next;
    setRoute(next);
  }

  function refreshConfig() {
    setConfigError('');
    request('/config').then(setConfig).catch(error => setConfigError(error.message));
  }

  useEffect(refreshConfig, []);
  useEffect(() => {
    const respond = () => setRoute(readRoute());
    window.addEventListener('hashchange', respond);
    return () => window.removeEventListener('hashchange', respond);
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [route]);

  async function start(path, options) {
    if (isRunning.current) return;
    isRunning.current = true;
    setRunning(true);
    setAnalysisError('');
    navigate('analysis');
    try {
      const result = await request(path, options);
      setRecord(result);
      navigate('results/' + result.id);
    } catch (error) {
      setAnalysisError(error.message);
    } finally {
      isRunning.current = false;
      setRunning(false);
    }
  }

  const runDemo = () => start('/demo', { method: 'POST' });
  const upload = (file, reference) => {
    const form = new FormData();
    form.append('file', file);
    if (reference) form.append('reference', JSON.stringify(reference));
    start('/analyses', { method: 'POST', body: form });
  };
  const active = ['analysis', 'results'].includes(page) ? 'capture' : page;

  return <>
    <header className="topbar">
      <div className="shell top-inner">
        <a className="brand" href="#home" aria-label="Aggregate Lab home">
          <span className="brand-icon"><Aperture size={23} aria-hidden="true" /></span>
          <span>Aggregate Lab<small>Concrete Technology</small></span>
        </a>
        <nav aria-label="Main navigation">
          {navigation.map(([key, label]) => <a key={key} href={'#' + key}
            aria-current={active === key ? 'page' : undefined}>{label}</a>)}
        </nav>
        <span className="local-label"><span /> Local workspace</span>
      </div>
    </header>
    <main ref={main} tabIndex={-1} className="shell main">
      {page === 'home' && <Home runDemo={runDemo} />}
      <div hidden={page !== 'capture'}><Capture active={page === 'capture'} onAnalyze={upload} runDemo={runDemo} /></div>
      {page === 'analysis' && <Analysis running={running} error={analysisError} record={record} />}
      {page === 'results' && <Results key={id} id={id} initial={record?.id === id ? record : null}
        config={config}
        onCrowded={() => start('/analyses/' + id + '/crowded', { method: 'POST' })} />}
      {page === 'history' && <History />}
      {page === 'about' && <About config={config} error={configError} retry={refreshConfig} />}
      {!['home', 'capture', 'analysis', 'results', 'history', 'about'].includes(page) &&
        <div className="panel notice">Page unavailable. <a href="#home">Return to overview</a>.</div>}
    </main>
    <footer className="shell footer">
      <span><FlaskConical size={16} /> Aggregate Lab</span>
      <span>Concrete Technology · Particle shape workspace</span>
    </footer>
  </>;
}

function Home({ runDemo }) {
  return <>
    <section className="hero">
      <div className="hero-copy">
        <span className="eyebrow"><FlaskConical size={15} /> MATERIALS LABORATORY</span>
        <h1>Aggregate shape<br /><em>analysis</em></h1>
        <p>Photograph coarse aggregate to see the sample's overall shape. Include a scale for size estimates.</p>
        <div className="actions">
          <a href="#capture" className="button primary"><ScanLine size={18} /> Start analysis</a>
          <button className="button secondary" onClick={runDemo}>Try sample analysis</button>
        </div>
      </div>
      <figure className="hero-figure">
        <div className="hero-image"><img src="/api/demo/image" alt="Five synthetic coarse aggregate specimens arranged on a mint background" /></div>
        <figcaption><span><Focus size={17} /> Aggregate specimen tray</span><span>Synthetic sample</span></figcaption>
      </figure>
    </section>
    <section className="home-section" aria-labelledby="shapes">
      <div className="section-heading"><div><h2 id="shapes">Shape categories</h2>
        <p>Outline estimates and dimensional checks provide different evidence.</p></div>
        <a className="text-link" href="#about">View methodology <ArrowUpRight size={16} /></a>
      </div>
      <div className="shape-grid">
        {shapeCards.map(({ name, note, icon: Icon, color }) => <article className="shape-card" key={name} style={{ '--accent': color }}>
          <span className="shape-icon"><Icon size={22} strokeWidth={1.8} aria-hidden="true" /></span>
          <h3>{name}</h3><p>{note}</p>
        </article>)}
      </div>
    </section>
    <section className="home-section workflow">
      <div className="section-heading"><div><h2>Lab workflow</h2></div></div>
      <div className="workflow-grid">
        <article><Camera size={22} /><div><h3>Capture specimens</h3><p>Space particles apart on a plain background and shoot from directly above.</p></div></article>
        <article><ChartNoAxesColumnIncreasing size={22} /><div><h3>Classify the sample</h3><p>See the overall shape and add a scale for projected size groups.</p></div></article>
        <article><FileText size={22} /><div><h3>Export results</h3><p>Download the sample summary as a PDF, Excel workbook, or CSV.</p></div></article>
      </div>
    </section>
  </>;
}

function Analysis({ running, error, record }) {
  return <>
    <PageHeading title="Image analysis" icon={ScanLine}>Detecting particles and measuring the visible outlines.</PageHeading>
    <section className="panel state-panel" role={error ? 'alert' : 'status'}>
      {running ? <>
        <div className="spinner" /><h2>Processing the image</h2>
        <p>OpenCV is segmenting the foreground and calculating contour geometry.</p>
      </> : <>
        <h2>{error ? 'Analysis could not finish' : 'Ready for a new analysis'}</h2>
        {error && <p>{error}</p>}
        <div className="actions"><a className="button primary" href="#capture">{error ? 'Return to image' : 'Add an image'}</a>
          {!error && record && <a className="button secondary" href={'#results/' + record.id}>Last result</a>}</div>
      </>}
    </section>
  </>;
}

function History() {
  const [state, setState] = useState({ items: [], more: false, error: '', loading: true });
  const loadMore = offset => {
    setState(current => ({ ...current, loading: true, error: '' }));
    request('/analyses?offset=' + offset).then(result => {
      setState(current => ({ items: [...(offset ? current.items : []), ...result.items],
        more: result.has_more, loading: false, error: '' }));
    }).catch(error => setState(current => ({ ...current, loading: false, error: error.message })));
  };
  useEffect(() => loadMore(0), []);
  return <>
    <PageHeading title="Analysis history" icon={Clock3}
      action={<a className="button primary" href="#capture"><Camera size={17} /> New analysis</a>}>
      Reopen saved photos, sample classifications, and exports.
    </PageHeading>
    <section className="panel history">
      {state.error && <div className="notice error" role="alert">{state.error} <button className="button secondary" onClick={() => loadMore(state.items.length)}>Retry</button></div>}
      {state.loading && <p className="inline-status" role="status">Loading saved analyses…</p>}
      {!state.items.length && !state.loading && !state.error && <div className="state-panel">
        <Clock3 size={30} /><h2>No saved analyses yet</h2><a className="button secondary" href="#capture">Analyze an image</a>
      </div>}
      {state.items.map(item => <a className="history-row" href={'#results/' + item.id} key={item.id}>
        <img loading="lazy" src={'/api/analyses/' + item.id + '/image/original'} alt="" />
        <div><strong>{item.name}</strong><small>{dateLabel(item.created_at)}{item.is_demo ? ' · Synthetic sample' : ''}</small></div>
        <span>{(item.included_count ?? item.total) === item.total
          ? `${item.total} ${item.total === 1 ? 'particle' : 'particles'}`
          : `${item.included_count} of ${item.total} included`}</span><ArrowUpRight size={18} />
      </a>)}
      {state.more && <button className="button secondary" disabled={state.loading} onClick={() => loadMore(state.items.length)}>Load more</button>}
    </section>
  </>;
}

function About({ config, error, retry }) {
  const evaluation = config?.model.evaluation;
  return <>
    <PageHeading title="About the project" icon={CircleHelp}>A Concrete Technology workspace for coarse aggregate shape analysis.</PageHeading>
    <div className="about-grid">
      <article className="panel"><h2>Image processing</h2>
        <p>OpenCV estimates the background color in LAB space, thresholds the foreground, and removes small artifacts. Each separated contour supplies area, perimeter, equivalent diameter, rotated bounding axes, and outline descriptors.</p>
        <p>Use a plain contrasting background, diffuse light, and a perpendicular camera angle. Separate particles before capturing the image and review the outlines for merged or missed specimens.</p>
      </article>
      <article className="panel"><h2>Dimensional checks</h2>
        <p>A reference line gives approximate sizes in the photograph. Flakiness and elongation indices require physical sieving, gauge checks, and weighing.</p>
        <p>Rounded and angular describe visual outlines. The charts show shares by particle count. IS 2386 laboratory indices use mass, and the angularity number uses a separate laboratory procedure.</p>
        <a className="text-link" target="_blank" rel="noreferrer" href="https://law.resource.org/pub/in/bis/S03/is.2386.1.1963.pdf">IS 2386 (Part 1) with amendments <ArrowUpRight size={15} /></a>
      </article>
      <article className="panel"><h2>Model status</h2>
        {error ? <><p role="alert">{error}</p><button className="button secondary" onClick={retry}>Retry</button></> : <p>{config?.model.message || 'Checking the installed model…'}</p>}
        <p>The training workflow learns from labeled photographs, calibrates probabilities using a separate validation split, and reports performance on a held-out test split.</p>
        {config?.crowded_detection && <p>Crowded photos use the <a className="text-link" href="https://zenodo.org/records/15728186"
          target="_blank" rel="noreferrer">ImageGrains coarse-grain model</a> to propose individual boundaries.</p>}
        {evaluation && <Evaluation evaluation={evaluation} />}
      </article>
      <article className="panel"><h2>IS 10262 mix-design guidance</h2>
        <p>Aggregate photos can help screen a delivery, compare stockpiles, and select specimens for testing. Mix proportions use confirmed aggregate properties and trial-batch results.</p>
        <a className="text-link" href="/api/mix-design-guide" download>Download the IS 10262 guide</a>
      </article>
      <article className="panel"><h2>Data and exports</h2>
        <p>React provides the capture and reporting screens. FastAPI handles analysis and downloads. Your analysis history and images are saved to SQLite on the machine running the server.</p>
        <p>The synthetic demo shows the classification and export flow. Include a scale in your own photo for size estimates.</p>
      </article>
    </div>
  </>;
}

function Evaluation({ evaluation }) {
  const percent = number => (number * 100).toFixed(1) + '%';
  const labels = evaluation.classes;
  return <details className="evaluation">
    <summary>Held-out model accuracy {percent(evaluation.accuracy)} · Macro F1 {percent(evaluation.macro.f1_score)}</summary>
    {evaluation.dataset && <p>Test source and scope <a className="text-link" href={evaluation.dataset.url}
      target="_blank" rel="noreferrer">{evaluation.dataset.name}</a></p>}
    {evaluation.app_comparison && <p>Among {evaluation.app_comparison.total} held-out specimens, the model
      correctly resolved {evaluation.app_comparison.resolved_correctly} formerly unclassified outlines.
      {' '}Source-specific test results are shown below.</p>}
    <div className="table-wrap" tabIndex={0} role="region" aria-label="Model test metrics">
      <table><caption>Classifier test metrics</caption>
        <thead><tr><th>Shape</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
        <tbody>{[...labels, 'Macro average'].map(label => {
          const row = evaluation.per_class[label] || evaluation.macro;
          return <tr key={label}><th scope="row">{label}</th><td>{percent(row.precision)}</td>
            <td>{percent(row.recall)}</td><td>{percent(row.f1_score)}</td><td>{row.support}</td></tr>;
        })}</tbody>
      </table>
      <table><caption>Confusion matrix · Actual rows, predicted columns</caption>
        <thead><tr><th>Shape</th>{labels.map(label => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>{evaluation.confusion_matrix.map((row, index) => <tr key={labels[index]}>
          <th scope="row">{labels[index]}</th>{row.map((count, column) => <td key={labels[column]}>{count}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </details>;
}

createRoot(document.getElementById('root')).render(<App />);
