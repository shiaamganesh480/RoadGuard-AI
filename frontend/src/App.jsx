
import { useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0]

    if (!selectedFile) return

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(selectedFile.type)) {
      setError('Please select a JPEG, PNG, or WEBP image.')
      return
    }

    setFile(selectedFile)
    setPreview(URL.createObjectURL(selectedFile))
    setResult(null)
    setError('')
  }

  const handlePredict = async () => {
    if (!file) {
      setError('Please upload a road image first.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed.')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Could not connect to the backend.')
    } finally {
      setLoading(false)
    }
  }

  const getRiskClass = (level) => {
    if (level === 'High') return 'high'
    if (level === 'Medium') return 'medium'
    return 'low'
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">RH</div>
          <div>
            <h2>RoadGuard AI</h2>
            <p>Intelligent Road Hazard Detection</p>
          </div>
        </div>
        <div className="status">
          <span className="status-dot"></span>
          AI Backend
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <span className="eyebrow">AI-POWERED ROAD SAFETY</span>
          <h1>Road Hazard Detection System</h1>
          <p>
            Upload a road image to detect potholes and road damage,
            estimate relative nearness, and assess potential risk.
          </p>
        </section>

        <section className="workspace">
          <div className="panel upload-panel">
            <div className="section-heading">
              <div>
                <span className="step">STEP 01</span>
                <h2>Upload Road Image</h2>
              </div>
            </div>

            <label className="upload-area">
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleFileChange}
              />
              {preview ? (
                <img src={preview} alt="Selected road preview" className="preview" />
              ) : (
                <div className="upload-placeholder">
                  <div className="upload-icon">↑</div>
                  <h3>Choose a road image</h3>
                  <p>Click here to browse JPEG, PNG or WEBP files</p>
                  <span>Maximum file size: 10 MB</span>
                </div>
              )}
            </label>

            {file && (
              <div className="file-info">
                <span>Selected file</span>
                <strong>{file.name}</strong>
              </div>
            )}

            <button
              className="predict-button"
              onClick={handlePredict}
              disabled={!file || loading}
            >
              {loading ? 'Analyzing image...' : 'Detect Road Hazards →'}
            </button>

            {error && <div className="error-message">{error}</div>}
          </div>

          <div className="panel result-panel">
            <div className="section-heading">
              <div>
                <span className="step">STEP 02</span>
                <h2>Detection Results</h2>
              </div>
            </div>

            {!result && (
              <div className="empty-state">
                <div className="empty-icon">⌕</div>
                <h3>Waiting for analysis</h3>
                <p>Upload an image and run detection to see the AI results here.</p>
              </div>
            )}

            {result && (
              <>
                <div className="stats">
                  <div className="stat-card">
                    <span>Total hazards</span>
                    <strong>{result.total_hazards}</strong>
                  </div>
                  <div className="stat-card">
                    <span>Image size</span>
                    <strong>{result.image.width} × {result.image.height}</strong>
                  </div>
                </div>

                <h3 className="subheading">Detected hazards</h3>

                {result.hazards.length === 0 && (
                  <p className="no-hazards">No hazards detected in this image.</p>
                )}

                {result.hazards.map((hazard) => (
                  <article className="hazard-card" key={hazard.id}>
                    <div className="hazard-header">
                      <h3>{hazard.class.replaceAll('_', ' ')}</h3>
                      <span className={`risk-badge ${getRiskClass(hazard.risk.level)}`}>
                        {hazard.risk.level} Risk
                      </span>
                    </div>

                    <div className="metric-grid">
                      <div>
                        <span>Confidence</span>
                        <strong>{(hazard.confidence * 100).toFixed(1)}%</strong>
                      </div>
                      <div>
                        <span>Risk score</span>
                        <strong>{hazard.risk.score.toFixed(3)}</strong>
                      </div>
                      <div>
                        <span>Relative nearness</span>
                        <strong>
                          {hazard.relative_nearness == null
                            ? 'Unavailable'
                            : hazard.relative_nearness.toFixed(3)}
                        </strong>
                      </div>
                    </div>

                    <div className="reasons">
                      <strong>Risk explanation</strong>
                      <ul>
                        {hazard.risk.reasons.map((reason, index) => (
                          <li key={index}>{reason}</li>
                        ))}
                      </ul>
                    </div>

                    <details className="coordinates">
                      <summary>Bounding box coordinates</summary>
                      <p>
                        X1: {hazard.bounding_box.x1} | Y1: {hazard.bounding_box.y1}
                      </p>
                      <p>
                        X2: {hazard.bounding_box.x2} | Y2: {hazard.bounding_box.y2}
                      </p>
                    </details>
                  </article>
                ))}

                <h3 className="subheading">Annotated road image</h3>
                <img
                  className="annotated-image"
                  src={`${API_URL}${result.annotated_image}`}
                  alt="AI annotated road hazard detection"
                />

                <p className="notice">{result.notice}</p>
              </>
            )}
          </div>
        </section>

        <footer>
          <p>RoadGuard AI · YOLO11n + MiDaS + Explainable Risk Engine</p>
          <span>Research Prototype</span>
        </footer>
      </main>
    </div>
  )
}

export default App
