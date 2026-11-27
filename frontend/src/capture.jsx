import { useEffect, useRef, useState } from 'react';
import { Camera, Check, CircleAlert, ImagePlus, Ruler, ScanLine, Sun, UploadCloud } from 'lucide-react';
import { PageHeading } from './components';

const stop = stream => stream?.getTracks().forEach(track => track.stop());
const frames = [
  [ImagePlus, 'Plain background', 'Choose a matte surface that contrasts with the stones.'],
  [Sun, 'Even lighting', 'Use bright, diffuse light and check that the stones are in focus.'],
  [ScanLine, 'Top-down view', 'Keep the camera square to the surface. Leave gaps between particles and around the edges.'],
  [Ruler, 'Scale in the photo', 'Draw a thin line of known length, such as 50 mm, using a ruler. Place the line beside the stones on the same flat surface.'],
];

export function Capture({ active, onAnalyze, runDemo }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [error, setError] = useState('');
  const [camera, setCamera] = useState(null);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [usingNative, setUsingNative] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [scaleMode, setScaleMode] = useState('');
  const calibrating = scaleMode === 'with-scale';
  const [points, setPoints] = useState([]);
  const [length, setLength] = useState('');
  const [cursor, setCursor] = useState([0.5, 0.5]);
  const fileInput = useRef(null);
  const nativeInput = useRef(null);
  const video = useRef(null);
  const stream = useRef(null);
  const cameraVersion = useRef(0);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!camera || !video.current) return;
    video.current.srcObject = camera;
  }, [camera]);

  function closeCamera() {
    cameraVersion.current += 1;
    stop(stream.current);
    stream.current = null;
    setCamera(null);
    setCameraBusy(false);
    setCameraReady(false);
  }

  useEffect(() => {
    if (!active) closeCamera();
  }, [active]);

  function choose(image) {
    setDragging(false);
    if (!image) return;
    if (image.size > 16 * 1024 * 1024) {
      setError('Choose an image that is 16 MB or smaller.');
      return;
    }
    if (!/\.(jpe?g|png)$/i.test(image.name) && !['image/jpeg', 'image/png'].includes(image.type)) {
      setError('Choose a JPG, JPEG or PNG image.');
      return;
    }
    closeCamera();
    setError('');
    setScaleMode('');
    setPoints([]);
    setLength('');
    setFile(image);
  }

  async function openCamera() {
    setError('');
    setUsingNative(false);
    if (!navigator.mediaDevices?.getUserMedia) {
      setUsingNative(true);
      nativeInput.current.click();
      return;
    }
    const version = ++cameraVersion.current;
    setCameraBusy(true);
    try {
      const input = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false,
      });
      if (version !== cameraVersion.current) {
        stop(input);
        return;
      }
      stream.current = input;
      setCamera(input);
    } catch {
      if (version !== cameraVersion.current) return;
      setError('The browser could not open the camera. Check camera permissions or choose a photo.');
      setUsingNative(true);
    } finally {
      if (version === cameraVersion.current) setCameraBusy(false);
    }
  }

  function takePhoto() {
    const source = video.current;
    if (!source?.videoWidth) return;
    const version = cameraVersion.current;
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 1920 / Math.max(source.videoWidth, source.videoHeight));
    canvas.width = Math.round(source.videoWidth * scale);
    canvas.height = Math.round(source.videoHeight * scale);
    canvas.getContext('2d').drawImage(source, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(blob => {
      if (version !== cameraVersion.current) return;
      if (blob) choose(new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' }));
      else setError('The camera frame could not be saved. Try again.');
    }, 'image/jpeg', 0.94);
  }

  function selectPoint(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const clamp = number => Math.max(0, Math.min(1, number));
    const location = event.detail ? [
      clamp((event.clientX - bounds.left) / bounds.width),
      clamp((event.clientY - bounds.top) / bounds.height),
    ] : cursor;
    setPoints(current => current.length === 2 ? [location] : [...current, location]);
  }

  function moveCursor(event) {
    const directions = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
    if (!(event.key in directions)) return;
    event.preventDefault();
    const distance = event.shiftKey ? 0.05 : 0.01;
    setCursor(current => current.map((number, axis) => Math.max(0, Math.min(1, number + distance * directions[event.key][axis]))));
  }

  function analyzeImage() {
    if (!file) return;
    if (!scaleMode) {
      setError('Choose whether your photo includes a scale.');
      return;
    }
    if (calibrating) {
      const scale = Number(length);
      if (points.length !== 2 || !Number.isFinite(scale) || scale <= 0 || scale > 1000) {
        setError('Mark both reference endpoints and enter a length above 0 and up to 1000 mm.');
        return;
      }
    }
    setError('');
    onAnalyze(file, calibrating ? { points, length_mm: Number(length) } : null);
  }

  return <>
    <PageHeading title="New analysis" icon={Camera}>Capture or upload a clear photograph of coarse aggregate.</PageHeading>
    <div className="capture-grid">
      <section className="panel capture-panel" aria-label="Image input">
        <input className="visually-hidden" type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" ref={fileInput}
          tabIndex={-1} aria-label="Choose an aggregate image" onChange={event => { choose(event.target.files[0]); event.target.value = ''; }} />
        <input className="visually-hidden" type="file" accept="image/*" capture="environment" ref={nativeInput}
          tabIndex={-1} aria-label="Take a device camera photo" onChange={event => { choose(event.target.files[0]); event.target.value = ''; }} />
        {error && <div className="notice error" role="alert"><CircleAlert size={18} />{error}</div>}
        {camera ? <>
          <video className="camera-video" ref={video} autoPlay playsInline muted onLoadedData={() => setCameraReady(true)} />
          <div className="actions"><button className="button primary" onClick={takePhoto} disabled={!cameraReady}><Camera size={18} /> Take photo</button>
            <button className="button secondary" onClick={closeCamera}>Close camera</button></div>
        </> : file ? <>
          <fieldset className="scale-choice">
            <legend><Ruler size={17} /> Does your photo include a scale?</legend>
            <label><input type="radio" name="photo-scale" checked={calibrating}
              onChange={() => { setScaleMode('with-scale'); setError(''); }} /> Yes, mark the reference line</label>
            <label><input type="radio" name="photo-scale" checked={scaleMode === 'shape-only'}
              onChange={() => { setScaleMode('shape-only'); setError(''); }} /> No, classify shape only</label>
          </fieldset>
          {calibrating && <p className="scale-instruction">Select both ends of the measured line on the photo. A third selection starts a new line.</p>}
          <div className="preview">
            <div className="photo-surface">
              {preview && <img src={preview} alt="Selected aggregate image preview" onError={() => setError('The image preview could not be opened. Try a different file.')} />}
              {calibrating && <button type="button" className="calibration-target" onClick={selectPoint} onKeyDown={moveCursor}
                aria-label="Mark the scale line endpoints. Click, or move the crosshair with arrow keys and press Enter.">
                {points.length === 2 && <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                  <line x1={points[0][0] * 100} y1={points[0][1] * 100} x2={points[1][0] * 100} y2={points[1][1] * 100}
                    stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke" strokeDasharray="5 3" />
                </svg>}
                {points.map(([x, y], i) => <span className="calibration-point" style={{ left: x * 100 + '%', top: y * 100 + '%' }} key={i}>{i + 1}</span>)}
                <span className="keyboard-cursor" style={{ left: cursor[0] * 100 + '%', top: cursor[1] * 100 + '%' }}>+</span>
              </button>}
            </div>
          </div>
          <div className="file-meta"><Check size={17} /><span>{file.name}</span><small>{(file.size / 1024).toFixed(0)} KB</small></div>
          {calibrating && <div className="calibration-settings">
            <label>Measured line length (mm)<input type="number" min="0.001" max="1000" step="any" value={length} onChange={event => setLength(event.target.value)} /></label>
            <span aria-live="polite">{points.length} of 2 endpoints marked.</span>
          </div>}
          <div className="actions"><button className="button primary" onClick={analyzeImage}><ScanLine size={18} /> {scaleMode === 'shape-only' ? 'Classify shape' : 'Analyze sample'}</button>
            <button className="button secondary" onClick={() => fileInput.current.click()}>Change image</button>
            <button className="button secondary" onClick={openCamera} disabled={cameraBusy}><Camera size={17} /> {cameraBusy ? 'Opening camera…' : 'Retake'}</button>
          </div>
        </> : <>
          <div className={'dropzone' + (dragging ? ' dragging' : '')} onDragOver={event => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); choose(event.dataTransfer.files[0]); }}>
            <span className="upload-icon"><UploadCloud size={28} /></span>
            <h2>Drop an aggregate photo here</h2><p>JPG, JPEG or PNG · Up to 16 MB</p>
            <div className="actions"><button className="button primary" onClick={() => fileInput.current.click()}>Choose image</button>
              <button className="button secondary" onClick={openCamera} disabled={cameraBusy}><Camera size={18} /> {cameraBusy ? 'Opening camera…' : 'Open camera'}</button></div>
          </div>
          <button className="text-link demo-link" onClick={runDemo}>Analyze the synthetic sample</button>
        </>}
        {usingNative && <button className="button secondary native-button" onClick={() => nativeInput.current.click()}><Camera size={17} /> Device camera or photo picker</button>}
      </section>
      <aside className="panel capture-guide">
        <h2>Set up the shot</h2>
        {frames.map(([Icon, title, description]) => <div className="guide-item" key={title}>
          <span><Icon size={19} /></span><div><h3>{title}</h3><p>{description}</p></div>
        </div>)}
      </aside>
    </div>
  </>;
}
