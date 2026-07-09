import { useState, useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'

const TEMPLATE_QUESTIONS = {
  'Product design': [
    'What is the highest average weight of product packaging in cities studied?',
    'What materials are most commonly used for food packaging and containers?',
    'What alternatives to single-use plastic are available and what are their costs?',
  ],
  'Community themes': [
    'What are common stakeholder concerns across cities?',
    'What patterns emerge from interviews with officials?',
    'How do community members view waste management responsibilities?',
  ],
  'Cross-city insights': [
    'How can cities in India learn from one another?',
    'What policies have been successful across multiple cities?',
    'Compare waste management infrastructure in two cities.',
  ],
  'Policy recommendations': [
    'What policy ideas emerge from the CAP reports?',
    'Suggest policy for reducing packaging waste.',
    'How should outreach strategies be designed?',
  ],
}

function formatMessage(text) {
  if (!text) return ''
  let out = text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/g, '<em>$1</em>')
    .replace(/### (.*?)(?=\n|$)/g, '<h4>$1</h4>')
    .replace(/## (.*?)(?=\n|$)/g, '<h3>$1</h3>')
    .replace(/# (.*?)(?=\n|$)/g, '<h2>$1</h2>')
    .replace(/\(([A-Za-z\s]+),\s*p\.\s*(\d+)\)/g, (match, city, page) => {
      const safeCity = city.trim().replace(/"/g, '&quot;')
      const safePage = String(page).trim()
      return `<span class="citation" data-city="${safeCity}" data-page="${safePage}">${match}</span>`
    })
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>')
  if (!out.includes('<p>')) out = '<p>' + out + '</p>'
  return out
}

export default function Chat() {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)
  const [conversations, setConversations] = useState([])
  const [currentConversationId, setCurrentConversationId] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [streamingContent, setStreamingContent] = useState('')
  const [statusMessage, setStatusMessage] = useState('')
  const [isGenerating, setIsGenerating] = useState(false)
  const [templateOpen, setTemplateOpen] = useState(null)
  const [editingConversationId, setEditingConversationId] = useState(null)
  const [editingTitle, setEditingTitle] = useState('')
  const [citationSources, setCitationSources] = useState([])
  const [activeCitation, setActiveCitation] = useState(null)
  const chatEndRef = useRef(null)
  const abortRef = useRef(null)

  useEffect(() => {
    fetch('/me', { credentials: 'include' })
      .then((r) => r.json())
      .then((me) => {
        if (!me.authenticated) {
          window.location.href = '/login'
          return
        }
        setUser(me)
      })
      .catch(() => window.location.href = '/login')
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    if (!user) return
    fetch('/conversations', { credentials: 'include', cache: 'no-store' })
      .then((r) => r.json())
      .then((d) => setConversations(d.conversations || []))
      .catch(() => setConversations([]))
  }, [user])

  useEffect(() => {
    if (!currentConversationId || !user) return
    fetch(`/conversations/${currentConversationId}`, { credentials: 'include', cache: 'no-store' })
      .then((r) => r.json())
      .then((c) => setMessages(c.messages || []))
      .catch(() => setMessages([]))
  }, [currentConversationId, user])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streamingContent])

  function handleMessagesClick(event) {
    const target = event.target.closest('.citation')
    if (!target) return
    const city = target.getAttribute('data-city') || ''
    const page = target.getAttribute('data-page') || ''
    setActiveCitation({ city, page })
  }

  async function loadConversations() {
    if (!user) return
    const r = await fetch('/conversations', { credentials: 'include', cache: 'no-store' })
    const d = await r.json()
    setConversations(d.conversations || [])
  }

  function newChat() {
    setCurrentConversationId(null)
    setMessages([])
    setStreamingContent('')
    setStatusMessage('')
  }

  async function sendMessage() {
    const message = input.trim()
    if (!message || isGenerating) return

    let convId = currentConversationId
    if (!convId) {
      const res = await fetch('/conversations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: 'New Chat' }),
        credentials: 'include',
      })
      const data = await res.json()
      convId = data.conversation_id
      setCurrentConversationId(convId)
    }

    setMessages((prev) => [...prev, { role: 'user', content: message }])
    setInput('')
    setStreamingContent('')
    setStatusMessage('Thinking...')
    setIsGenerating(true)
    setCitationSources([])
    setActiveCitation(null)
    abortRef.current = new AbortController()

    let fullResponse = ''
    let modelUsed = ''

    try {
      const res = await fetch('/ask_stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          history: [],
          model: 'gpt',
          conversation_id: convId,
        }),
        signal: abortRef.current.signal,
        credentials: 'include',
      })

      const reader = res.body.getReader()
      const decoder = new TextDecoder()

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        const chunk = decoder.decode(value)
        const lines = chunk.split('\n')
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          try {
            const data = JSON.parse(line.slice(6))
            switch (data.type) {
              case 'status':
                setStatusMessage(data.message || '')
                break
              case 'response_start':
                setStatusMessage('')
                modelUsed = data.model_used || ''
                setCitationSources(data.sources || [])
                break
              case 'token':
                fullResponse += data.content || ''
                setStreamingContent(fullResponse)
                break
              case 'complete':
                setStreamingContent('')
                setIsGenerating(false)
                setMessages((prev) => [
                  ...prev,
                  { role: 'assistant', content: fullResponse, model: modelUsed, latency_s: data.latency_s, total_s: data.total_s },
                ])
                setTimeout(loadConversations, 300)
                return
              case 'error':
                setStatusMessage('')
                setStreamingContent('')
                setIsGenerating(false)
                setMessages((prev) => [...prev, { role: 'assistant', content: data.message || 'Error.', model: 'Error' }])
                return
              default:
                break
            }
          } catch (_) {}
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        setStreamingContent('')
        setStatusMessage('')
        setIsGenerating(false)
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: 'Generation stopped.', model: '' },
        ])
        return
      }
      setStatusMessage('')
      setStreamingContent('')
      setIsGenerating(false)
      setMessages((prev) => [...prev, { role: 'assistant', content: 'Sorry, something went wrong. Please try again.', model: 'Error' }])
    }
  }

  function stopGeneration() {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  async function deleteConversation(id, e) {
    e.stopPropagation()
    if (!window.confirm('Delete this conversation?')) return
    await fetch(`/conversations/${id}`, { method: 'DELETE', credentials: 'include' })
    if (currentConversationId === id) newChat()
    loadConversations()
  }

  function setSuggestion(text) {
    setInput(text)
    setTemplateOpen(null)
  }

  function startEditingConversation(conversation) {
    setEditingConversationId(conversation.id)
    setEditingTitle(conversation.title || 'New Chat')
  }

  async function saveConversationTitle(conversationId) {
    const title = (editingTitle || '').trim() || 'New Chat'
    setEditingConversationId(null)
    setEditingTitle('')
    try {
      await fetch(`/conversations/${conversationId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title }),
        credentials: 'include',
      })
      setConversations(prev =>
        prev.map(c => (c.id === conversationId ? { ...c, title } : c))
      )
    } catch (err) {
      console.error('Failed to update conversation title', err)
    }
  }

  function renderCitationPanel() {
    if (!activeCitation) return null
    let matching = null
    const city = (activeCitation.city || '').toLowerCase().trim()
    const page = (activeCitation.page || '').trim()

    if (citationSources && citationSources.length) {
      matching =
        citationSources.find((src) => {
          const name = (src.display_name || '').toLowerCase()
          const srcPage = src.page != null ? String(src.page) : ''
          const cityMatches = city && name.includes(city)
          const pageMatches = !page || page === srcPage
          return cityMatches && pageMatches
        }) || citationSources[0]
    }

    if (!matching) {
      return (
        <div className="citation-panel">
          <div className="citation-panel-header">
            <div>
              <div className="citation-panel-label">Source excerpt</div>
              <div className="citation-panel-source">Details not available</div>
            </div>
            <button
              type="button"
              className="citation-close-btn"
              onClick={() => setActiveCitation(null)}
            >
              Close
            </button>
          </div>
          <div className="citation-panel-body">
            Source details for this citation are not available for this response.
          </div>
        </div>
      )
    }
    return (
      <div className="citation-panel">
        <div className="citation-panel-header">
          <div>
            <div className="citation-panel-label">Source excerpt</div>
            <div className="citation-panel-source">
              {matching.display_name}
              {matching.page != null && ` · p. ${matching.page}`}
            </div>
          </div>
          <button
            type="button"
            className="citation-close-btn"
            onClick={() => setActiveCitation(null)}
          >
            Close
          </button>
        </div>
        <div className="citation-panel-body">
          {matching.text}
        </div>
      </div>
    )
  }

  if (loading) {
    return (
      <div className="page chat-page">
        <div className="chat-loading">Loading…</div>
      </div>
    )
  }

  if (!user) return null

  return (
    <div className="page chat-page">
      <aside className="chat-sidebar">
        <div className="sidebar-header">
          <span className="sidebar-title">Conversation Log</span>
          <button type="button" className="btn btn-icon" onClick={newChat} title="New Chat">
            +
          </button>
        </div>
        <ul className="conversations-list">
          {conversations.map((c) => (
            <li
              key={c.id}
              className={currentConversationId === c.id ? 'active' : ''}
              onClick={() => setCurrentConversationId(c.id)}
            >
              {editingConversationId === c.id ? (
                <input
                  className="conv-title-input"
                  value={editingTitle}
                  autoFocus
                  onChange={(e) => setEditingTitle(e.target.value)}
                  onBlur={() => saveConversationTitle(c.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      saveConversationTitle(c.id)
                    } else if (e.key === 'Escape') {
                      setEditingConversationId(null)
                      setEditingTitle('')
                    }
                  }}
                  onClick={(e) => e.stopPropagation()}
                />
              ) : (
                <span
                  className="conv-title"
                  onDoubleClick={(e) => {
                    e.stopPropagation()
                    startEditingConversation(c)
                  }}
                >
                  {c.title || 'New Chat'}
                </span>
              )}
              <button
                type="button"
                className="conv-delete"
                onClick={(e) => deleteConversation(c.id, e)}
                aria-label="Delete"
              >
                ×
              </button>
            </li>
          ))}
        </ul>
        <div className="sidebar-footer">
          <div className="sidebar-user">
            {user.picture ? (
              <img src={user.picture} alt="" className="user-avatar" />
            ) : (
              <div className="user-avatar-fallback" aria-hidden />
            )}
            <div className="user-info">
              <span className="user-name">{user.name || user.email}</span>
              <span className="user-email">{user.email}</span>
            </div>
          </div>
          <a href="/logout" className="btn btn-outline btn-block logout-btn">Logout</a>
        </div>
      </aside>

      <main className="chat-main">
        <header className="chat-top-bar">
          <Link to="/" className="logo">SpheriCity</Link>
        </header>
        <div className="chat-shell">
        <div className="chat-messages" onClick={handleMessagesClick}>
          {!currentConversationId && messages.length === 0 && !streamingContent && !statusMessage && (
            <div className="chat-empty">
              <h2 className="chat-empty-title logo-gradient">Welcome to SpheriCity</h2>
              <p className="chat-empty-sub">
                Ask me anything about the Circularity Assessment Protocol that has been conducted in 50+ cities
                and 15+ countries around the world. I&apos;m here to help!
              </p>
              <div className="chat-empty-query">
                <span className="chat-empty-placeholder">What would you like to know about...?</span>
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`message ${m.role === 'user' ? 'user-message' : 'bot-message'}`}>
              {m.role === 'user' ? (
                user.picture ? (
                  <img src={user.picture} alt="" className="message-avatar-img" />
                ) : (
                  <div className={`message-icon icon-user`}>
                    {(user.name || user.email || 'U').charAt(0).toUpperCase()}
                  </div>
                )
              ) : (
                <div className="message-icon icon-bot">S</div>
              )}
              <div className="message-content">
                {m.role === 'user' && user.name && <div className="message-user-label">{user.name}</div>}
                {m.role === 'user' ? (
                  <p>{m.content}</p>
                ) : (
                  <div dangerouslySetInnerHTML={{ __html: formatMessage(m.content) }} />
                )}
                {m.latency_s != null && m.total_s != null && (
                  <div className="message-meta">
                    Answer started in {m.latency_s} s, finished in {m.total_s} s
                  </div>
                )}
              </div>
            </div>
          ))}
          {statusMessage && (
            <div className="message bot-message streaming-status">
              <div className="message-icon icon-bot">S</div>
              <div className="message-content">{statusMessage}</div>
            </div>
          )}
          {streamingContent && (
            <div className="message bot-message streaming">
              <div className="message-icon icon-bot">S</div>
              <div
                className="message-content"
                dangerouslySetInnerHTML={{ __html: formatMessage(streamingContent) + '<span class="stream-cursor">▌</span>' }}
              />
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        {renderCitationPanel()}

        <div className="template-questions">
          {Object.entries(TEMPLATE_QUESTIONS).map(([category, questions]) => (
            <div key={category} className="template-wrap">
              <button
                type="button"
                className="btn btn-chip"
                onClick={() => setTemplateOpen(templateOpen === category ? null : category)}
              >
                {category}
              </button>
              {templateOpen === category && (
                <div className="template-dropdown">
                  {questions.map((q) => (
                    <button key={q} type="button" onClick={() => setSuggestion(q)}>
                      {q}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>

        <div className="chat-input-wrap">
          <textarea
            className="chat-input"
            placeholder="Ask about CAP reports…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isGenerating}
            rows={2}
          />
          <button
            type="button"
            className={`btn chat-send-btn ${isGenerating ? 'btn-danger' : 'btn-primary'}`}
            onClick={isGenerating ? stopGeneration : sendMessage}
            disabled={!input.trim() && !isGenerating}
          >
            <span className="send-icon" aria-hidden>
              {isGenerating ? '⏹' : '➤'}
            </span>
            <span className="sr-only">{isGenerating ? 'Stop' : 'Send'}</span>
          </button>
        </div>
        <p className="chat-disclaimer">
          This chatbot can make mistakes. Check important information against the source reports.
        </p>
        </div>
      </main>
    </div>
  )
}
