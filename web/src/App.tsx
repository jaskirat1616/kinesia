import { useState, useRef, useEffect, useCallback } from 'react'

// Types
interface JointMetrics {
  angle: number | null
  velocity: number | null
  acceleration: number | null
  rom: number | null
  mean: number | null
}

interface BioReport {
  timestamp: number
  joints: Record<string, JointMetrics>
  symmetry: Record<string, number | null>
  com: number[] | null
  com_sway: number | null
  segment_lengths: Record<string, number>
  power: Record<string, number>
  cadence: number | null
  risk_flags: string[]
}

interface VideoInfo {
  session_id: string
  fps: number
  frame_count: number
  width: number
  height: number
  duration: number
}

const JOINT_LABELS: Record<string, string> = {
  elbow_r: 'R Elbow', elbow_l: 'L Elbow',
  knee_r: 'R Knee', knee_l: 'L Knee',
  hip_r: 'R Hip', hip_l: 'L Hip',
  shoulder_r: 'R Shoulder', shoulder_l: 'L Shoulder',
  ankle_r: 'R Ankle', ankle_l: 'L Ankle',
}

function fmtTime(s: number): string {
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${sec.toString().padStart(2, '0')}`
}

export default function App() {
  const [view, setView] = useState<'upload' | 'player'>('upload')
  const [uploading, setUploading] = useState(false)
  const [videoInfo, setVideoInfo] = useState<VideoInfo | null>(null)
  const [frameImg, setFrameImg] = useState('')
  const [mapImg, setMapImg] = useState('')
  const [pose3dImg, setPose3dImg] = useState('')
  const [bio, setBio] = useState<BioReport | null>(null)
  const [playing, setPlaying] = useState(true)
  const [position, setPosition] = useState(0)
  const [fps, setFps] = useState(0)
  const [sam3Available, setSam3Available] = useState(false)
  const [sport, setSport] = useState('tennis')
  const [perspective, setPerspective] = useState(0.18)
  const [vCrop, setVCrop] = useState(0.15)
  const [threshold, setThreshold] = useState(0.35)
  const [variant, setVariant] = useState('nano')
  const [noPose, setNoPose] = useState(false)
  const [enable3d, setEnable3d] = useState(true)
  const [enableSam3, setEnableSam3] = useState(false)
  const [bodyMass, setBodyMass] = useState(75)
  const [dragOver, setDragOver] = useState(false)
  const [activeTab, setActiveTab] = useState<'joints' | 'symmetry' | 'risk'>('joints')

  const wsRef = useRef<WebSocket | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const sendControl = useCallback((msg: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN)
      wsRef.current.send(JSON.stringify(msg))
  }, [])

  useEffect(() => { sendControl({ playing }) }, [playing, sendControl])
  useEffect(() => { sendControl({ sport }) }, [sport, sendControl])
  useEffect(() => { sendControl({ perspective }) }, [perspective, sendControl])
  useEffect(() => { sendControl({ v_crop: vCrop }) }, [vCrop, sendControl])
  useEffect(() => { sendControl({ threshold }) }, [threshold, sendControl])
  useEffect(() => { sendControl({ enable_3d: enable3d }) }, [enable3d, sendControl])
  useEffect(() => { sendControl({ enable_sam3: enableSam3 }) }, [enableSam3, sendControl])
  useEffect(() => { sendControl({ body_mass_kg: bodyMass }) }, [bodyMass, sendControl])

  const handleUpload = async (file: File) => {
    setUploading(true)
    const form = new FormData()
    form.append('file', file)
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form })
      const info: VideoInfo = await res.json()
      setVideoInfo(info)
      setView('player')
      connectWS(info.session_id)
    } catch (e) {
      alert('Upload failed: ' + e)
    } finally {
      setUploading(false)
    }
  }

  const connectWS = (sid: string) => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/ws/stream/${sid}`)
    wsRef.current = ws
    ws.onmessage = (ev) => {
      try {
        const d = JSON.parse(ev.data)
        if (d.frame) setFrameImg('data:image/jpeg;base64,' + d.frame)
        if (d.map) setMapImg('data:image/jpeg;base64,' + d.map)
        if (d.pose3d) setPose3dImg('data:image/jpeg;base64,' + d.pose3d)
        if (d.bio) setBio(d.bio)
        if (d.position != null) setPosition(d.position)
        if (d.fps != null) setFps(d.fps)
        if (d.sam3_available != null) setSam3Available(d.sam3_available)
      } catch (e) { console.error(e) }
    }
    ws.onerror = (e) => console.error('ws error', e)
  }

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) handleUpload(f)
  }

  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!videoInfo) return
    const r = e.currentTarget.getBoundingClientRect()
    const t = ((e.clientX - r.left) / r.width) * videoInfo.duration
    setPosition(t); sendControl({ seek: t })
  }

  const exportData = (fmt: 'csv' | 'json') => {
    if (!videoInfo) return
    window.open(`/api/export/${videoInfo.session_id}?format=${fmt}`, '_blank')
  }

  const joints = bio?.joints ?? {}
  const symmetry = bio?.symmetry ?? {}
  const risks = bio?.risk_flags ?? []
  const jointNames = Object.keys(joints)

  // Upload screen
  if (view === 'upload') {
    return (
      <div className="app">
        <div className="header">
          <h1>Kinesia</h1>
          <span className="tagline">3D Biomechanics Analysis</span>
        </div>
        <div className="upload-screen">
          {uploading ? (
            <div className="upload-loading">
              <div className="spinner" />
              <span>Loading video & initializing models...</span>
            </div>
          ) : (
            <div
              className={`upload-zone ${dragOver ? 'dragover' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="upload-icon">🎬</div>
              <h2>Drop a sports video here</h2>
              <p>Basketball, soccer, tennis, football, volleyball — any angle</p>
              <p className="upload-sub">RF-DETR detection · 3D pose · biomechanics · field tracking</p>
              <input ref={fileInputRef} type="file" accept="video/*" style={{ display: 'none' }}
                onChange={(e) => { const f = e.target.files?.[0]; if (f) handleUpload(f) }} />
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="app">
      {/* Header */}
      <div className="header">
        <div className="header-left">
          <h1>Kinesia</h1>
          <span className="tagline">3D Biomechanics</span>
        </div>
        <div className="header-controls">
          <select value={sport} onChange={(e) => setSport(e.target.value)}>
            <option value="basketball">Basketball</option>
            <option value="soccer">Soccer</option>
            <option value="football">Football</option>
            <option value="tennis">Tennis</option>
            <option value="volleyball">Volleyball</option>
          </select>
          <select value={variant} onChange={(e) => setVariant(e.target.value)}>
            <option value="nano">RF-DETR Nano</option>
            <option value="small">RF-DETR Small</option>
            <option value="medium">RF-DETR Medium</option>
            <option value="large">RF-DETR Large</option>
          </select>
          <button className={`btn ${enable3d ? 'btn-active' : ''}`} onClick={() => setEnable3d(!enable3d)}>3D Pose</button>
          <button className={`btn ${noPose ? '' : 'btn-active'}`} onClick={() => setNoPose(!noPose)}>Skeleton</button>
          <button className={`btn ${enableSam3 ? 'btn-active' : ''}`} onClick={() => setEnableSam3(!enableSam3)}>
            SAM3 {sam3Available ? '' : '(N/A)'}
          </button>
          <button className="btn" onClick={() => exportData('csv')}>Export CSV</button>
          <button className="btn" onClick={() => { setView('upload'); wsRef.current?.close() }}>New Video</button>
        </div>
      </div>

      {/* Main layout: 3 columns */}
      <div className="main">
        {/* Left: video + playback */}
        <div className="video-area">
          <div className="video-canvas">
            {frameImg ? <img src={frameImg} alt="annotated" /> : <div className="loading-text">Loading...</div>}
          </div>
          <div className="playback">
            <button className="btn btn-primary" onClick={() => setPlaying(!playing)}>
              {playing ? '⏸' : '▶'}
            </button>
            <div className="timeline" onClick={seek}>
              <div className="timeline-fill" style={{ width: `${videoInfo ? (position / videoInfo.duration) * 100 : 0}%` }} />
            </div>
            <span className="time-label">{fmtTime(position)} / {videoInfo ? fmtTime(videoInfo.duration) : '--:--'}</span>
            <span className="time-label" style={{ minWidth: '40px' }}>{fps.toFixed(0)}fps</span>
          </div>
        </div>

        {/* Center: 3D pose + field map */}
        <div className="center-panel">
          <div className="panel-title">3D Pose</div>
          <div className="pose3d-canvas">
            {pose3dImg ? <img src={pose3dImg} alt="3d pose" /> : <div className="loading-text">No pose data</div>}
          </div>
          <div className="panel-title" style={{ marginTop: '8px' }}>Field Map</div>
          <div className="map-canvas">
            {mapImg ? <img src={mapImg} alt="field map" /> : <div className="loading-text">No map</div>}
          </div>
        </div>

        {/* Right: biomechanics dashboard */}
        <div className="sidebar">
          {/* Tabs */}
          <div className="tabs">
            <button className={`tab ${activeTab === 'joints' ? 'tab-active' : ''}`} onClick={() => setActiveTab('joints')}>Joints</button>
            <button className={`tab ${activeTab === 'symmetry' ? 'tab-active' : ''}`} onClick={() => setActiveTab('symmetry')}>Symmetry</button>
            <button className={`tab ${activeTab === 'risk' ? 'tab-active' : ''}`} onClick={() => setActiveTab('risk')}>Risk</button>
          </div>

          {/* Joints tab */}
          {activeTab === 'joints' && (
            <div className="panel">
              <div className="joints-grid">
                {jointNames.map((jname) => {
                  const j = joints[jname]
                  return (
                    <div className="joint-card" key={jname}>
                      <div className="joint-label">{JOINT_LABELS[jname] || jname}</div>
                      <div className="joint-angle">{j?.angle != null ? `${j.angle.toFixed(0)}°` : '--'}</div>
                      <div className="joint-sub">
                        <span>vel: {j?.velocity != null ? `${j.velocity.toFixed(0)}°/s` : '--'}</span>
                        <span>ROM: {j?.rom != null ? `${j.rom.toFixed(0)}°` : '--'}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* Symmetry tab */}
          {activeTab === 'symmetry' && (
            <div className="panel">
              {Object.entries(symmetry).map(([key, val]) => (
                <div className="sym-row" key={key}>
                  <span className="sym-label">{key.replace('_symmetry', '')}</span>
                  <div className="sym-bar">
                    <div className="sym-bar-fill" style={{
                      width: `${val ?? 0}%`,
                      background: (val ?? 0) > 90 ? 'var(--accent-2)' : (val ?? 0) > 75 ? '#ffc850' : '#ff6464'
                    }} />
                  </div>
                  <span className="sym-val">{val != null ? `${val.toFixed(0)}%` : '--'}</span>
                </div>
              ))}
              {Object.keys(symmetry).length === 0 && <div className="loading-text">No symmetry data</div>}
            </div>
          )}

          {/* Risk tab */}
          {activeTab === 'risk' && (
            <div className="panel">
              {risks.length === 0 ? (
                <div className="risk-ok">No risk factors detected</div>
              ) : (
                risks.map((r, i) => <div className="risk-flag" key={i}>⚠ {r}</div>)
              )}
              <div className="panel-title" style={{ marginTop: '16px' }}>Center of Mass</div>
              <div className="info-row">
                <span>Sway:</span>
                <span className="info-val">{bio?.com_sway != null ? `${bio.com_sway.toFixed(2)} cm` : '--'}</span>
              </div>
              <div className="info-row">
                <span>Cadence:</span>
                <span className="info-val">{bio?.cadence != null ? `${bio.cadence.toFixed(1)} /min` : '--'}</span>
              </div>
              <div className="panel-title" style={{ marginTop: '16px' }}>Power Output</div>
              {Object.entries(bio?.power ?? {}).map(([k, v]) => (
                <div className="info-row" key={k}>
                  <span>{k}:</span>
                  <span className="info-val">{v.toFixed(1)} W</span>
                </div>
              ))}
              {Object.keys(bio?.power ?? {}).length === 0 && <div className="loading-text">No power data</div>}
            </div>
          )}

          {/* Controls (always visible at bottom) */}
          <div className="panel controls-panel">
            <div className="panel-title">Calibration</div>
            <div className="control-group">
              <div className="control-label">Perspective <span>{perspective.toFixed(2)}</span></div>
              <input className="slider" type="range" min="0" max="0.45" step="0.01"
                value={perspective} onChange={(e) => setPerspective(parseFloat(e.target.value))} />
            </div>
            <div className="control-group">
              <div className="control-label">Top crop <span>{vCrop.toFixed(2)}</span></div>
              <input className="slider" type="range" min="0" max="0.5" step="0.01"
                value={vCrop} onChange={(e) => setVCrop(parseFloat(e.target.value))} />
            </div>
            <div className="control-group">
              <div className="control-label">Detection threshold <span>{threshold.toFixed(2)}</span></div>
              <input className="slider" type="range" min="0.1" max="0.9" step="0.05"
                value={threshold} onChange={(e) => setThreshold(parseFloat(e.target.value))} />
            </div>
            <div className="control-group">
              <div className="control-label">Body mass <span>{bodyMass} kg</span></div>
              <input className="slider" type="range" min="40" max="150" step="1"
                value={bodyMass} onChange={(e) => setBodyMass(parseInt(e.target.value))} />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
