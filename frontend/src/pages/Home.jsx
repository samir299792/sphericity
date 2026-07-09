import { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'

const SAMPLE_QUERIES = [
  'What policies have been successful across multiple cities?',
  'Compare waste management infrastructure in two cities.',
  'What materials are most commonly used for food packaging?',
  'What are common stakeholder concerns across cities?',
  'What policy ideas emerge from the CAP reports?',
]

// Synthetic data resembling CAP report metrics (diversion rate by city)
const CAP_CHART_DATA = [
  { city: 'Amsterdam', rate: 62, fullLabel: 'Amsterdam' },
  { city: 'Barcelona', rate: 58, fullLabel: 'Barcelona' },
  { city: 'Copenhagen', rate: 71, fullLabel: 'Copenhagen' },
  { city: 'Singapore', rate: 61, fullLabel: 'Singapore' },
  { city: 'Toronto', rate: 53, fullLabel: 'Toronto' },
  { city: 'Melbourne', rate: 48, fullLabel: 'Melbourne' },
  { city: 'São Paulo', rate: 41, fullLabel: 'São Paulo' },
  { city: 'Cairo', rate: 35, fullLabel: 'Cairo' },
]

const CHART_COLORS = [
  '#44784f', /* green */
  '#4a7c9e', /* cool blue */
  '#8b4a5c', /* maroon */
  '#c9a227', /* golden yellow */
  '#5a8f63', /* lighter green */
  '#3d7a8a', /* teal */
  '#7a3d4a', /* deep maroon */
  '#b8922e', /* amber gold */
]

const TYPING_SPEED = 60
const PAUSE_AT_END = 2200
const DELETE_SPEED = 35

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="cap-chart-tooltip">
      <div className="cap-chart-tooltip-label">{d.fullLabel}</div>
      <div className="cap-chart-tooltip-value">{d.rate}% diversion</div>
    </div>
  )
}

export default function Home() {
  const [queryIndex, setQueryIndex] = useState(0)
  const [displayText, setDisplayText] = useState('')
  const [isDeleting, setIsDeleting] = useState(false)
  const [hoveredIndex, setHoveredIndex] = useState(null)

  useEffect(() => {
    const full = SAMPLE_QUERIES[queryIndex]
    let delay = isDeleting ? DELETE_SPEED : TYPING_SPEED
    if (!isDeleting && displayText.length === full.length) {
      delay = PAUSE_AT_END
    } else if (isDeleting && displayText.length === 0) {
      delay = PAUSE_AT_END
    }

    const timeout = setTimeout(
      () => {
        if (!isDeleting) {
          if (displayText.length < full.length) {
            setDisplayText(full.slice(0, displayText.length + 1))
          } else {
            setIsDeleting(true)
          }
        } else {
          if (displayText.length > 0) {
            setDisplayText(displayText.slice(0, -1))
          } else {
            setIsDeleting(false)
            setQueryIndex((queryIndex + 1) % SAMPLE_QUERIES.length)
          }
        }
      },
      delay
    )
    return () => clearTimeout(timeout)
  }, [queryIndex, displayText, isDeleting])

  return (
    <div className="page home">
      <header className="home-header">
        <nav className="home-nav">
          <Link to="/register" className="btn btn-secondary">Register</Link>
          <Link to="/login" className="btn btn-primary">Login</Link>
        </nav>
      </header>
      <main className="home-main">
        <div className="hero-left">
          <div className="hero-query-bar" aria-hidden>
            <span className="query-text">{displayText}</span>
            <span className="query-cursor" aria-hidden />
          </div>
          <section className="home-chart-section" aria-label="Sample CAP data">
            <div className="cap-chart-card">
              <h2 className="cap-chart-title">Diversion rate by city (sample)</h2>
              <div className="cap-chart-wrap">
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart
                    data={CAP_CHART_DATA}
                    margin={{ top: 12, right: 16, left: 8, bottom: 8 }}
                  >
                    <XAxis
                      dataKey="city"
                      tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
                      axisLine={{ stroke: 'var(--border)' }}
                      tickLine={{ stroke: 'var(--border)' }}
                    />
                    <YAxis
                      dataKey="rate"
                      domain={[0, 80]}
                      tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
                      tickFormatter={(v) => `${v}%`}
                      axisLine={{ stroke: 'var(--border)' }}
                      tickLine={{ stroke: 'var(--border)' }}
                    />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(68, 120, 79, 0.08)' }} />
                    <Bar
                      dataKey="rate"
                      radius={[6, 6, 0, 0]}
                      onMouseEnter={(_, index) => setHoveredIndex(index)}
                      onMouseLeave={() => setHoveredIndex(null)}
                    >
                      {CAP_CHART_DATA.map((_, index) => (
                        <Cell
                          key={index}
                          fill={CHART_COLORS[index % CHART_COLORS.length]}
                          opacity={hoveredIndex === null || hoveredIndex === index ? 1 : 0.55}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        </div>
        <div className="hero-right">
          <h1 className="hero-brand">SpheriCity</h1>
          <p className="hero-title">
            A project of the <span className="hero-noun">Circularity Informatics Lab</span> at the <span className="hero-noun">University of Georgia</span> (<span className="hero-noun">Jambeck Research Group</span>).
          </p>
          <p className="hero-sub">
            Explore insights from CAP reports on waste management and circular economy practices.
          </p>
        </div>
      </main>
    </div>
  )
}
