import { useEffect, useState } from 'react';
import { ChartNoAxesColumnIncreasing, Download, Image, Ruler, ScanLine } from 'lucide-react';
import { dateLabel, request, value } from './api';
import { PageHeading } from './components';

export function Results({ id, initial, config, onCrowded }) {
  const [record, setRecord] = useState(initial);
  const [loadError, setLoadError] = useState('');

  function load() {
    if (!id) return;
    setLoadError('');
    request('/analyses/' + id).then(setRecord).catch(error => setLoadError(error.message));
  }

  useEffect(() => { if (!initial) load(); }, [id]);

  if (!id || loadError) return <div className="panel state-panel" role="alert"><h2>{loadError || 'No analysis selected'}</h2>
    <div className="actions"><a className="button primary" href="#history">Go to history</a>
      {id && <button className="button secondary" onClick={load}>Retry</button>}</div></div>;
  if (!record) return <div className="panel state-panel" role="status"><div className="spinner" /><p>Loading analysis…</p></div>;

  const api = '/api/analyses/' + id;
  const sample = record.sample_summary;
  const shapes = record.distribution.filter(item => item.count > 0);
  const crowded = record.segmentation_method === 'crowded';

  return <>
    <PageHeading title="Sample results" icon={ChartNoAxesColumnIncreasing}
      action={<div className="actions">
        {config?.crowded_detection && !record.is_demo && !crowded &&
          <button className="button secondary" onClick={onCrowded}><ScanLine size={17} /> Reanalyze crowded photo</button>}
        <a className="button secondary" href="#capture">New analysis</a>
      </div>}>
      {record.name} · {dateLabel(record.created_at)}{record.is_demo && ' · Synthetic sample'}
    </PageHeading>
    <div className="image-grid">
      <section className="panel" aria-labelledby="sample-shape">
        <header className="section-heading"><div>
          <h2 id="sample-shape">{sample.classification}</h2>
          <p>Shape distribution by count across the included outlines.</p>
        </div></header>
        {sample.count ? <ShareChart items={shapes} total={sample.count} />
          : <p>Try a clear overhead photo with more space between the stones.</p>}
        {crowded && <p className="sample-note">Touching, hidden or cut-off stones can affect the result.</p>}
        {!crowded && sample.count > 0 && record.warnings.length > (record.is_demo ? 1 : 0) &&
          <p className="sample-note">Uneven lighting or touching stones can affect the result.</p>}
      </section>
      <figure className="panel result-image">
        <figcaption><Image size={18} /> Sample photo</figcaption>
        <a href={api + '/image/original'} target="_blank" rel="noreferrer" aria-label="Open original aggregate image">
          <img src={api + '/image/original'} alt="Original aggregate photograph" />
        </a>
      </figure>
    </div>
    <ProjectedSizes sizes={sample.sizes} calibrated={Boolean(record.mm_per_px)} />
    {record.mix_design?.notes.length > 0 && <section className="panel mix-design-panel" aria-labelledby="mix-design-title">
      <header className="section-heading"><div>
        <h2 id="mix-design-title">IS 10262 mix-design notes</h2>
        <p>{record.mix_design.scope}</p>
      </div><a className="button secondary compact" href="/api/mix-design-guide" download>Download guide</a></header>
      <dl className="mix-design-notes">
        {record.mix_design.notes.map(item => <div key={item.label}><dt>{item.label}</dt><dd>{item.note}</dd></div>)}
      </dl>
    </section>}
    <section className="panel export-panel">
      <div><h2>Download sample summary</h2><p>Overall shape, proportions and calibrated sizes when available.</p></div>
      <div className="actions">
        <a className="button primary" href={api + '/export/pdf?summary=true'} download><Download size={17} /> PDF report</a>
        <a className="button secondary" href={api + '/export/xlsx?summary=true'} download>Excel</a>
        <a className="button secondary" href={api + '/export/csv?summary=true'} download>CSV</a>
      </div>
    </section>
  </>;
}

function ProjectedSizes({ sizes, calibrated }) {
  return <section className="panel distribution" aria-labelledby="projected-size">
    <header className="section-heading"><div>
      <h2 id="projected-size">Projected size</h2>
      {sizes && <p>Longest visible axis, measured for {sizes.count} {sizes.count === 1 ? 'outline' : 'outlines'}.
        {' '}Thickness and sieve grading require laboratory measurements.</p>}
    </div></header>
    {sizes ? <>
      <p><strong>{value(sizes.minimum_mm, 1)}–{value(sizes.maximum_mm, 1)} mm</strong>
        {' '}length range · <strong>{value(sizes.median_mm, 1)} mm</strong> median length
        {' '}· <strong>{value(sizes.median_width_mm, 1)} mm</strong> median width</p>
      <ul className="size-bands">
        {sizes.bands.map(band => <li key={band.label}><span>{band.label}</span><strong>{band.count}</strong></li>)}
      </ul>
    </> : calibrated ? <p>No clear outlines could be measured from this photo.</p> : <>
      <p>Include a measured line beside the stones, then mark its endpoints to get size estimates in millimetres.</p>
      <div className="actions"><a className="button primary" href="#capture"><Ruler size={17} /> Analyze a photo with a scale</a></div>
    </>}
  </section>;
}

function ShareChart({ items, total }) {
  let position = 0;
  const gradient = items.filter(item => item.count).map(item => {
    const end = position + (100 * item.count / total);
    const stop = `${item.color} ${position}% ${end}%`;
    position = end;
    return stop;
  }).join(', ');
  return <div className="share-chart">
    <div className="donut" style={{ background: gradient ? `conic-gradient(${gradient})` : undefined }} aria-hidden="true">
      <div><strong>{total}</strong><span>visible outlines</span></div>
    </div>
    <ul className="chart-legend">
      {items.map(item => <li key={item.label}><i style={{ background: item.color }} />
        <span>{item.label}</span><strong>{value(item.percentage)}%</strong></li>)}
    </ul>
  </div>;
}

