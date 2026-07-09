import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'

export default function Register() {
  const navigate = useNavigate()
  const [firstName, setFirstName] = useState('')
  const [lastName, setLastName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [error, setError] = useState('')

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    if (password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }
    const res = await fetch('/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        first_name: firstName,
        last_name: lastName,
        email: email.trim().toLowerCase(),
        password,
      }),
      credentials: 'include',
      redirect: 'manual',
    })
    if (res.type === 'opaqueredirect' || res.status === 302) {
      window.location.href = res.headers.get('Location') || '/login'
      return
    }
    const data = await res.json().catch(() => ({}))
    if (!res.ok) {
      setError(data.error || 'Registration failed.')
      return
    }
    const loc = res.headers.get('Location')
    if (loc) {
      window.location.href = loc
      return
    }
    navigate('/login')
  }

  return (
    <div className="page auth-page">
      <header className="auth-header">
        <Link to="/" className="logo logo-gradient">SpheriCity</Link>
        <nav>
          <Link to="/login" className="btn btn-secondary">Login</Link>
        </nav>
      </header>
      <main className="auth-main">
        <div className="auth-card">
          <h1>Create an account</h1>
          <form onSubmit={handleSubmit}>
            <div className="form-row">
              <label>
                First name
                <input
                  type="text"
                  value={firstName}
                  onChange={(e) => setFirstName(e.target.value)}
                  autoComplete="given-name"
                />
              </label>
              <label>
                Last name
                <input
                  type="text"
                  value={lastName}
                  onChange={(e) => setLastName(e.target.value)}
                  autoComplete="family-name"
                />
              </label>
            </div>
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
                autoComplete="new-password"
              />
            </label>
            <label>
              Confirm password
              <input
                type="password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                required
                autoComplete="new-password"
              />
            </label>
            {error && <p className="form-error">{error}</p>}
            <button type="submit" className="btn btn-primary btn-block">Register</button>
          </form>
          <p className="auth-footer">
            Already have an account? <Link to="/login">Log in</Link>
          </p>
        </div>
      </main>
    </div>
  )
}
