import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

export default function Login() {
  const navigate = useNavigate()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    const res = await fetch('/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
      credentials: 'include',
      redirect: 'manual',
    })
    if (res.type === 'opaqueredirect' || res.status === 302) {
      window.location.href = res.headers.get('Location') || '/chat'
      return
    }
    if (res.status === 401) {
      setError('Invalid email or password.')
      return
    }
    const loc = res.headers.get('Location')
    if (loc) {
      window.location.href = loc
      return
    }
    navigate('/chat')
  }

  return (
    <div className="page auth-page">
      <header className="auth-header">
        <Link to="/" className="logo logo-gradient">SpheriCity</Link>
        <nav>
          <Link to="/register" className="btn btn-secondary">Register</Link>
        </nav>
      </header>
      <main className="auth-main">
        <div className="auth-card">
          <h1>Log in</h1>
          <form onSubmit={handleSubmit}>
            <label>
              Email
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoComplete="email"
              />
            </label>
            <label>
              Password
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                autoComplete="current-password"
              />
            </label>
            {error && <p className="form-error">{error}</p>}
            <button type="submit" className="btn btn-primary btn-block">Sign in</button>
          </form>
          <p className="auth-divider">or</p>
          <a href="/login/google" className="btn btn-outline btn-block google-btn">
            <img
              className="google-icon"
              src="https://www.gstatic.com/firebasejs/ui/2.0.0/images/auth/google.svg"
              alt=""
            />
            <span>Sign in with Google</span>
          </a>
        </div>
      </main>
    </div>
  )
}
