import { useEffect, useRef, useState } from 'react';
import { BrowserRouter, Link, NavLink, Route, Routes } from 'react-router-dom';
import { Activity, ArrowRight, Building2, ChevronDown, FileImage, Layers3, ScanLine, ShieldCheck, UploadCloud, X } from 'lucide-react';
import { toast, Toaster } from 'sonner';
import { analyzeImage } from './services/analysisService';
import './App.css';

const MAX_SIZE = 25 * 1024 * 1024;

function Navbar() {
  const [open, setOpen] = useState(false);
  return <header className="topbar" data-testid="navbar">
    <div className="nav-inner">
      <Link to="/" className="brand" data-testid="brand-link"><span className="brand-mark"><ShieldCheck size={19} /></span><span><span className="brand-name">MedTrace</span><span className="brand-tag">AI</span></span></Link>
      <nav className="nav-links" data-testid="main-navigation"><NavLink to="/" end>Home</NavLink><NavLink to="/about">About Us</NavLink></nav>
      <div className="org-menu"><button className="org-trigger" onClick={() => setOpen(!open)} data-testid="organization-menu-button"><Building2 size={14} color="var(--cyan)" /><span>MedTrace</span><ChevronDown size={13} /></button>
        {open && <div className="org-popover" data-testid="organization-menu"><p>Organization workspace</p><strong data-testid="organization-name">MedTrace</strong><button data-testid="account-settings-button" onClick={() => toast.info('Account settings are available to your organization administrator.')}>Account settings</button><button data-testid="logout-button" onClick={() => { setOpen(false); toast.success('You have been securely signed out.'); }}>Log out</button></div>}
      </div>
    </div>
  </header>;
}

function Footer() { return <footer className="footer"><div className="content-width footer-inner"><span data-testid="footer-description">MedTrace AI · AI-powered medical image authenticity and integrity verification.</span><span><Link to="/">Home</Link><Link to="/about">About</Link><a href="#privacy" data-testid="privacy-link">Privacy</a><a href="#terms" data-testid="terms-link">Terms</a></span></div></footer>; }

function Pipeline({ activeStep = -1 }) { const steps = [[FileImage, 'Original scan'], [ScanLine, 'ELA representation'], [ShieldCheck, 'Integrity signal']]; return <div className={`pipeline ${activeStep >= 0 ? 'is-running' : ''}`} data-testid="analysis-pipeline"><div className="pipeline-title">FORENSIC ANALYSIS PIPELINE / {activeStep >= 0 ? 'ACTIVE' : 'READY'}</div><div className="pipeline-row">{steps.map(([Icon, label], index) => <><div className={`pipeline-step ${index < activeStep ? 'complete' : ''} ${index === activeStep ? 'active' : ''}`} key={label}><div className="pipeline-icon"><Icon size={19} /></div><span>{label}</span></div>{index < steps.length - 1 && <ArrowRight className={`pipeline-arrow ${index < activeStep ? 'complete' : ''}`} size={18} />}</>)}</div></div>; }

function UploadZone({ onFile, busy }) {
  const input = useRef(); const [dragging, setDragging] = useState(false);
  const accept = (file) => {
    if (!file) return;
    if (file.size > MAX_SIZE) return toast.error('File exceeds the maximum supported size of 25 MB.');
    const extension = file.name.split('.').pop()?.toLowerCase();
    const expectedTypes = { png: ['image/png'], jpg: ['image/jpeg', 'image/jpg'], jpeg: ['image/jpeg', 'image/jpg'], webp: ['image/webp'] };
    if (!expectedTypes[extension]?.includes(file.type)) return toast.error('Unsupported format. Upload a PNG, JPG, JPEG, or WEBP image with a matching file type.');
    onFile(file);
  };
  return <div className={`upload-zone ${dragging ? 'dragging' : ''}`} onClick={() => !busy && input.current?.click()} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); accept(e.dataTransfer.files[0]); }} data-testid="upload-dropzone">
    <input ref={input} type="file" accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/jpg,image/webp" hidden onChange={(e) => accept(e.target.files[0])} data-testid="medical-image-file-input" />
    <div><div className="upload-icon"><UploadCloud size={24} /></div><h3>{busy ? 'Preparing verification…' : 'Drop your medical image here'}</h3><p>or browse files from your workstation</p><span className="browse">PNG · JPG · JPEG · WEBP</span><p style={{ marginTop: 17 }}>Maximum file size: 25 MB · Images are not retained</p></div>
  </div>;
}

const ANALYSIS_STAGES = ['Securing upload', 'Generating ELA representation', 'Extracting forensic signals', 'Verifying integrity result'];

function Progress({ file, stageIndex }) { const stage = ANALYSIS_STAGES[stageIndex] || ANALYSIS_STAGES[0]; const progress = ((stageIndex + 1) / ANALYSIS_STAGES.length) * 100; return <section className="progress-wrap content-width" data-testid="analysis-progress"><div className="progress-head"><h2>Analyzing image signal</h2><span data-testid="current-analysis-stage">{stage}</span></div><p className="processing-file" data-testid="processing-file-name">{file.name}</p><div className="progress-track"><div className="progress-fill" style={{ width: `${progress}%` }} /></div><div className="stage-list">{ANALYSIS_STAGES.map((label, index) => <div className={`stage ${index < stageIndex ? 'done' : ''} ${index === stageIndex ? 'current' : ''}`} key={label}><div className="stage-dot" /><span>{label}</span></div>)}</div><p className="processing-note">Running the forensic pipeline. Your image remains in this session only.</p></section>; }

function FileBar({ file, onAnalyze, onRemove }) { return <div className="file-bar" data-testid="selected-file-bar"><div className="file-meta"><FileImage color="var(--cyan)" size={20} /><div><strong data-testid="selected-file-name">{file.name}</strong><small data-testid="selected-file-details">{(file.size / 1024 / 1024).toFixed(2)} MB{file.type ? ` · ${file.type}` : ''}</small></div></div><div style={{ display: 'flex', gap: 7 }}><button className="button ghost" onClick={onRemove} data-testid="remove-file-button"><X size={14} /> Remove</button><button className="button primary" onClick={onAnalyze} data-testid="analyze-image-button">Analyze image <ArrowRight size={14} /></button></div></div>; }

function Probabilities({ result }) {
  const rows = [['Fake', result.probabilities.fake, 'alert'], ['Real', result.probabilities.real, '']];
  const featureLabels = { ela_mean: 'ELA mean', ela_std: 'ELA standard deviation', ela_max: 'ELA maximum', ela_hot_fraction: 'ELA hot-pixel fraction', noise_std: 'Noise standard deviation', width: 'Image width', height: 'Image height' };
  return <div className="panel" data-testid="probability-panel">
    <h3>Authenticity prediction</h3>
    <p data-testid="analysis-prediction"><strong>{result.prediction}</strong> · confidence {(result.confidence * 100).toFixed(2)}%</p>
    <div className="prob-row"><div className="prob-label"><span>Confidence</span><span data-testid="confidence-distribution">{(result.confidence * 100).toFixed(2)}%</span></div><div className="bar"><i style={{ width: `${result.confidence * 100}%` }} /></div></div>
    {rows.map(([name, value, tone]) => <div className="prob-row" key={name}><div className="prob-label"><span>{name}</span><span data-testid={`probability-${name.toLowerCase()}`}>{(value * 100).toFixed(2)}%</span></div><div className={`bar ${tone}`}><i style={{ width: `${value * 100}%` }} /></div></div>)}
    <div className="explain"><strong>Analysis summary</strong><p data-testid="analysis-summary">{result.summary}</p><p>Verification ID: <span data-testid="verification-id">{result.verificationId}</span></p><p>Analyzed: <time dateTime={result.timestamp}>{new Date(result.timestamp).toLocaleString()}</time></p></div>
    <div className="explain"><strong>Forensic signals</strong><dl data-testid="forensic-features">{Object.entries(result.features).map(([key, value]) => <div key={key} className="prob-label"><dt>{featureLabels[key] || key}</dt><dd>{Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 })}</dd></div>)}</dl></div>
    <div className="disclaimer" data-testid="diagnostic-disclaimer">Model confidence is an authenticity signal only and is not clinical diagnostic evidence.</div>
  </div>;
}


function Results({ result, file, reset }) {
  const [view, setView] = useState('original');
  const [showGradcam, setShowGradcam] = useState(false);
  const showingEla = view === 'ela';
  const gradcamSource = showingEla ? result.gradcamEla : result.gradcamOriginal;
  const hasGradcam = Boolean(gradcamSource);
  const gradcamActive = showGradcam && hasGradcam;

  const baseSource = showingEla ? result.elaImage : file.preview;
  const imageSource = gradcamActive ? gradcamSource : baseSource;

  const title = gradcamActive
    ? (showingEla ? 'ELA · GradCAM attention' : 'Original scan · GradCAM attention')
    : (showingEla ? 'ELA representation' : 'Uploaded image');
  const subtitle = gradcamActive
    ? (showingEla
        ? 'Compression-artefact regions that influenced the ELA branch'
        : 'Scan regions that influenced the original-image branch')
    : (showingEla ? 'Error Level Analysis visualization' : 'Original uploaded scan');
  const imageAlt = gradcamActive
    ? `${title} for ${file.name}`
    : (showingEla ? `Error level analysis for ${file.name}` : `Uploaded medical image: ${file.name}`);

  const width = result.features?.width ? Math.round(result.features.width) : null;
  const height = result.features?.height ? Math.round(result.features.height) : null;

  return (
    <section className="results content-width" data-testid="analysis-results">
      <div className="result-head">
        <div className="result-status">
          <div className="status-mark"><ShieldCheck size={25} /></div>
          <div>
            <div className="eyebrow">Analysis result</div>
            <h2 data-testid="confidence-result">{result.prediction} · {(result.confidence * 100).toFixed(2)}% confidence</h2>
            <p>{file.name}{width && height ? ` · ${width} × ${height} px` : ''}</p>
          </div>
        </div>
        <div className="result-actions">
          <button className="button ghost" onClick={reset} data-testid="analyze-another-button">Analyze another</button>
        </div>
      </div>

      <div className="result-grid">
        <div className="panel inspector-panel">
          <div className="section-label inspector-head">
            <div>
              <h3>{title}</h3>
              <p>{subtitle}</p>
            </div>
            <div className="viewer-controls">
              <div className="image-toggle" role="group" aria-label="Image view">
                <button
                  className={`tab ${!showingEla ? 'active' : ''}`}
                  onClick={() => setView('original')}
                  data-testid="show-original-button"
                >
                  Original
                </button>
                <button
                  className={`tab ${showingEla ? 'active' : ''}`}
                  onClick={() => setView('ela')}
                  disabled={!result.elaImage}
                  data-testid="show-ela-button"
                >
                  View ELA
                </button>
              </div>
              <button
                type="button"
                className={`tab gradcam-toggle ${gradcamActive ? 'active' : ''}`}
                onClick={() => setShowGradcam((prev) => !prev)}
                disabled={!hasGradcam}
                aria-pressed={gradcamActive}
                title={hasGradcam ? 'Toggle GradCAM explainability overlay for the selected view' : 'GradCAM overlay is unavailable for this mode'}
                data-testid="toggle-gradcam-button"
              >
                <Activity size={12} />
                <span>{gradcamActive ? 'GradCAM: On' : 'GradCAM'}</span>
              </button>
            </div>
          </div>

          <div
            className={`viewer ${showingEla ? 'ela-viewer' : ''} ${gradcamActive ? 'gradcam-viewer' : ''}`}
            data-testid="comparison-viewer"
          >
            {imageSource ? (
              <img src={imageSource} alt={imageAlt} />
            ) : (
              <p className="viewer-empty">
                {showingEla
                  ? 'ELA image is not included in this API response. Restart the backend and analyze the image again.'
                  : 'Preview is unavailable for this file type.'}
              </p>
            )}
          </div>

          {gradcamActive && (
            <div className="gradcam-legend" data-testid="gradcam-legend">
              <span>Low attention</span>
              <div className="gradcam-scale" aria-hidden="true" />
              <span>High attention</span>
            </div>
          )}
        </div>

        <Probabilities result={result} />
      </div>
    </section>
  );
}

function Home() {
  const [file, setFile] = useState(null); const [busy, setBusy] = useState(false); const [stageIndex, setStageIndex] = useState(-1); const [result, setResult] = useState(null);
  useEffect(() => () => file?.preview && URL.revokeObjectURL(file.preview), [file]);
  const playPipeline = () => new Promise((resolve) => { let index = 0; setStageIndex(index); const timer = setInterval(() => { index += 1; if (index === ANALYSIS_STAGES.length) { clearInterval(timer); resolve(); return; } setStageIndex(index); }, 700); });
  const startAnalysis = async (selectedFile) => { if (!selectedFile) return; setBusy(true); setResult(null); try { const [data] = await Promise.all([analyzeImage(selectedFile), playPipeline()]); setResult(data); toast.success('Analysis complete.'); } catch (error) { toast.error(error.message); } finally { setBusy(false); } };
  const choose = (item) => { if (!item) return; const selectedFile = Object.assign(item, { preview: item.type?.startsWith('image/') ? URL.createObjectURL(item) : null }); setFile(selectedFile); setResult(null); window.setTimeout(() => startAnalysis(selectedFile), 350); };
  const analyze = () => startAnalysis(file);
  return <main><div className="content-width hero"><div><div className="eyebrow">MedTrace AI / Verification console</div><h1>Verify what your <em>medical images</em> reveal.</h1><p className="hero-copy">MedTrace AI analyzes medical images for manipulation and synthetic generation, combining vision-based forensic analysis with clear, operational evidence.</p></div><Pipeline activeStep={busy ? Math.min(stageIndex, 2) : -1} /></div>{!busy && !result && <section className="content-width" style={{ paddingBottom: 90 }}><div className="section-label"><div><h2>Start a verification</h2><p>Upload one image to begin a dual-input authenticity review.</p></div><span className="eyebrow">Workspace / ready</span></div><UploadZone onFile={choose} busy={busy} />{file && <FileBar file={file} onAnalyze={analyze} onRemove={() => setFile(null)} />}</section>}{busy && <Progress file={file} stageIndex={Math.max(stageIndex, 0)} />}{result && <Results result={result} file={file} reset={() => { setResult(null); setFile(null); setStageIndex(-1); }} />}</main>;
}

function About() { return <main className="about content-width" data-testid="about-page"><div className="about-intro"><div className="eyebrow">About MedTrace AI</div><h1>Authenticity for the greater good.</h1><p>MedTrace AI helps organizations understand whether a medical image is authentic, or synthetically generated. It is an authenticity platform, not a diagnosis tool.</p></div><div className="about-grid"><article className="about-block"><h2>What we examine</h2><p>Our dual-input Vision Transformer compares the original scan with an Error Level Analysis representation to surface inconsistencies that ordinary inspection can miss.</p></article><article className="about-block"><h2>Why it matters</h2><ul><li>Protect research and medical record integrity</li><li>Support insurance and forensic review</li><li>Identify manipulated or AI-generated content</li></ul></article><article className="about-block" style={{ gridColumn: '1 / -1' }}><h2>How the signal is built</h2><div className="steps">{[['01','Upload'],['02','Preprocess'],['03','AI detection'],['04','Explainability'],['05','Integrity review']].map(([n, label]) => <div className="step-card" key={n} data-testid={`about-step-${n}`}><span>{n}</span><b>{label}</b></div>)}</div></article><article className="about-block"><h2>Technology</h2><p><Layers3 size={15} color="var(--cyan)" /> Dual Vision Transformer<br /><ScanLine size={15} color="var(--cyan)" /> Error Level Analysis<br /><Activity size={15} color="var(--cyan)" /> Explainable attention mapping</p></article><article className="about-block"><h2>Built for teams</h2><p>Hospitals, diagnostic centers, medical research organizations, insurance organizations, and healthcare forensic teams.</p></article></div></main>; }

export default function App() { return <BrowserRouter><div className="app-shell"><Toaster theme="dark" position="top-right" /><Navbar /><Routes><Route path="/" element={<Home />} /><Route path="/about" element={<About />} /></Routes><Footer /></div></BrowserRouter>; }
