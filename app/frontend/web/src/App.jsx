import { useState, useEffect, useRef } from 'react'

import {
  LayoutDashboard,
  FileText,
  MessageSquare,
  History,
  Settings,
  Search,
  Bell,
  Plus,
  Upload,
  BookOpen,
  Sparkles,
  ChevronRight,
  Trash2,
  CheckCircle,
  AlertCircle,
  Loader2,
  Database,
  Send,
  RefreshCw
} from 'lucide-react'

import {
  getDocuments,
  uploadDocument,
  deleteDocument,
  checkHealth,
  askQuestion,
  getHistory
} from './api'

import './App.css'

function App() {
  const [activePage, setActivePage] = useState('Dashboard')

  const [documents, setDocuments] = useState([])
  const [loading, setLoading] = useState(true)

  const [backendStatus, setBackendStatus] = useState('checking')
  const [error, setError] = useState('')

  const [uploading, setUploading] = useState(false)
  const [uploadMessage, setUploadMessage] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [deletingId, setDeletingId] = useState(null)

  // Research Chat
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [chatLoading, setChatLoading] = useState(false)
  const [chatError, setChatError] = useState('')

  // History
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')

  const fileInputRef = useRef(null)
  const messagesEndRef = useRef(null)

  // Initialize application
  useEffect(() => {
    initializeApp()
  }, [])

  async function initializeApp() {
    try {
      const [docs, health] = await Promise.all([
        getDocuments(),
        checkHealth()
      ])

      setDocuments(Array.isArray(docs) ? docs : [])
      setBackendStatus(health.status)
      setError('')
    } catch (err) {
      setError(err.message)
      setBackendStatus('offline')
    } finally {
      setLoading(false)
    }
  }

  // Refresh documents
  async function refreshDocuments() {
    const data = await getDocuments()
    setDocuments(Array.isArray(data) ? data : [])
  }

  // Upload PDF
  async function handleUpload(event) {
    const file = event.target.files[0]

    if (!file) return

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Please select a PDF file.')
      event.target.value = ''
      return
    }

    setUploading(true)
    setUploadMessage('')
    setUploadError('')

    try {
      const result = await uploadDocument(file)

      await refreshDocuments()

      setUploadMessage(
        result.message || 'Document uploaded successfully!'
      )
    } catch (err) {
      setUploadError(err.message)
    } finally {
      setUploading(false)
      event.target.value = ''
    }
  }

  // Delete PDF
  async function handleDelete(id, filename) {
    const confirmed = window.confirm(
      `Are you sure you want to delete "${filename}"?`
    )

    if (!confirmed) return

    setDeletingId(id)
    setUploadMessage('')
    setUploadError('')

    try {
      await deleteDocument(id)

      setDocuments(prev =>
        prev.filter(doc => doc.id !== id)
      )

      setUploadMessage('Document deleted successfully!')
    } catch (err) {
      setUploadError(err.message)
    } finally {
      setDeletingId(null)
    }
  }

  // Ask a question using the RAG backend
  async function handleAskQuestion(event) {
    event.preventDefault()

    if (!question.trim() || chatLoading) return

    const userQuestion = question.trim()

    setMessages(prev => [
      ...prev,
      {
        role: 'user',
        content: userQuestion
      }
    ])

    setQuestion('')
    setChatLoading(true)
    setChatError('')

    try {
      const result = await askQuestion(userQuestion, 5)

      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: result.answer || 'No answer was returned.',
          sources: result.sources || []
        }
      ])
    } catch (err) {
      setChatError(err.message)
    } finally {
      setChatLoading(false)
    }
  }

  // Load conversation history
  async function loadHistory() {
    setHistoryLoading(true)
    setHistoryError('')

    try {
      const result = await getHistory()

      // Support either a direct array or an object containing history.
      const records = Array.isArray(result)
        ? result
        : result.history || result.conversations || result.items || []

      setHistory(records)
    } catch (err) {
      setHistoryError(err.message)
    } finally {
      setHistoryLoading(false)
    }
  }

  // Navigation
  function navigateTo(page) {
    setActivePage(page)

    setUploadMessage('')
    setUploadError('')
    setChatError('')

    if (page === 'History') {
      loadHistory()
    }
  }

  // Scroll to latest chat message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth'
    })
  }, [messages, chatLoading])

  // Statistics
  const totalChunks = documents.reduce(
    (total, doc) => total + (doc.chunk_count || 0),
    0
  )

  const readyDocuments = documents.filter(
    doc => doc.status === 'ready'
  ).length

  const recentDocuments = documents.slice(0, 3)

  return (
    <div className="app-container">

      {/* SIDEBAR */}

      <aside className="sidebar">

        <div className="brand">

          <div className="brand-icon">
            <BookOpen size={22} />
          </div>

          <div>
            <h2>PaperMind</h2>
            <span>RESEARCH WORKSPACE</span>
          </div>

        </div>

        <div className="workspace-label">
          WORKSPACE
        </div>

        <nav className="navigation">

          {[
            { name: 'Dashboard', icon: LayoutDashboard },
            { name: 'My Documents', icon: FileText },
            { name: 'Research Chat', icon: MessageSquare },
            { name: 'History', icon: History }
          ].map(item => {

            const Icon = item.icon

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? 'active' : ''
                }`}
                onClick={() => navigateTo(item.name)}
              >
                <Icon size={19} />
                <span>{item.name}</span>
              </button>
            )
          })}

        </nav>

        <div className="sidebar-bottom">

          <button
            className={`nav-item ${
              activePage === 'Settings' ? 'active' : ''
            }`}
            onClick={() => navigateTo('Settings')}
          >
            <Settings size={19} />
            <span>Settings</span>
          </button>

          <div className="profile">

            <div className="avatar">R</div>

            <div>
              <strong>Researcher</strong>
              <span>Personal workspace</span>
            </div>

          </div>

        </div>

      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">

        {/* TOPBAR */}

        <header className="topbar">

          <div className="breadcrumb">
            Workspace
            <ChevronRight size={15} />
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-actions">

            <div
              className={`backend-indicator ${
                backendStatus === 'healthy' ? 'online' : 'offline'
              }`}
              title={`Backend: ${backendStatus}`}
            >
              <span></span>
              {backendStatus === 'healthy' ? 'Connected' : backendStatus}
            </div>

            <div className="top-avatar">R</div>

          </div>

        </header>

        <section className="page-content">

          {/* DASHBOARD */}

          {activePage === 'Dashboard' && (

            <>

              <div className="welcome-section">

                <div>

                  <div className="eyebrow">
                    <Sparkles size={15} />
                    YOUR AI RESEARCH ASSISTANT
                  </div>

                  <h1>
                    Your research, <span>simplified.</span>
                  </h1>

                  <p>
                    Explore your research papers, discover insights,
                    and get answers grounded in your documents.
                  </p>

                </div>

                <button
                  className="primary-button"
                  onClick={() => navigateTo('Research Chat')}
                >
                  <Plus size={18} />
                  Start researching
                </button>

              </div>

              {/* STATISTICS */}

              <div className="stats-grid">

                <div className="stat-card">

                  <div className="stat-icon purple">
                    <FileText size={21} />
                  </div>

                  <span>Uploaded documents</span>

                  <h2>
                    {loading ? '...' : documents.length}
                  </h2>

                  <small>Your research library</small>

                </div>

                <div className="stat-card">

                  <div className="stat-icon blue">
                    <MessageSquare size={21} />
                  </div>

                  <span>Research conversations</span>

                  <h2>{history.length || '—'}</h2>

                  <small>Your research activity</small>

                </div>

                <div className="stat-card">

                  <div className="stat-icon green">
                    <Database size={21} />
                  </div>

                  <span>Knowledge base</span>

                  <h2>
                    {loading ? '...' : totalChunks}
                  </h2>

                  <small>Indexed research chunks</small>

                </div>

              </div>

              {/* GET STARTED */}

              <div className="section-heading">

                <div>
                  <h2>Get started</h2>
                  <p>
                    Choose how you want to continue your research.
                  </p>
                </div>

              </div>

              <div className="action-grid">

                <div className="action-card">

                  <div className="action-icon purple">
                    <Upload size={23} />
                  </div>

                  <h3>Upload research papers</h3>

                  <p>
                    Add PDF research papers to your knowledge base
                    and make them searchable.
                  </p>

                  <button
                    className="text-button"
                    onClick={() => navigateTo('My Documents')}
                  >
                    Explore documents
                    <ChevronRight size={16} />
                  </button>

                </div>

                <div className="action-card">

                  <div className="action-icon blue">
                    <Sparkles size={23} />
                  </div>

                  <h3>Ask your documents</h3>

                  <p>
                    Ask questions and receive answers supported
                    by relevant passages from your papers.
                  </p>

                  <button
                    className="text-button"
                    onClick={() => navigateTo('Research Chat')}
                  >
                    Open research chat
                    <ChevronRight size={16} />
                  </button>

                </div>

              </div>

              {/* RECENT DOCUMENTS */}

              <div className="recent-section">

                <div className="section-heading">

                  <div>
                    <h2>Recent documents</h2>
                    <p>Your recently uploaded research papers.</p>
                  </div>

                  <button
                    className="secondary-button"
                    onClick={() => navigateTo('My Documents')}
                  >
                    View library
                  </button>

                </div>

                {loading ? (

                  <div className="empty-state">
                    Loading documents...
                  </div>

                ) : error ? (

                  <div className="empty-state">
                    {error}
                  </div>

                ) : recentDocuments.length === 0 ? (

                  <div className="empty-state">
                    <FileText size={30} />
                    <h3>No documents yet</h3>
                    <p>Upload your first research paper.</p>
                  </div>

                ) : (

                  <div className="documents-list">

                    {recentDocuments.map(doc => (
                      <DocumentRow
                        key={doc.id}
                        doc={doc}
                      />
                    ))}

                  </div>

                )}

              </div>

            </>

          )}

          {/* MY DOCUMENTS */}

          {activePage === 'My Documents' && (

            <div className="documents-page">

              <div className="welcome-section">

                <div>

                  <div className="eyebrow">
                    <FileText size={15} />
                    YOUR RESEARCH LIBRARY
                  </div>

                  <h1>
                    My <span>Documents.</span>
                  </h1>

                  <p>
                    Manage and explore your uploaded research papers.
                  </p>

                </div>

                <button
                  className="primary-button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                >
                  {uploading ? (
                    <Loader2 size={18} className="spin" />
                  ) : (
                    <Upload size={18} />
                  )}

                  {uploading ? 'Uploading...' : 'Upload PDF'}
                </button>

              </div>

              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                onChange={handleUpload}
                style={{ display: 'none' }}
              />

              {uploadMessage && (
                <div className="upload-message success">
                  <CheckCircle size={18} />
                  {uploadMessage}
                </div>
              )}

              {uploadError && (
                <div className="upload-message error">
                  <AlertCircle size={18} />
                  {uploadError}
                </div>
              )}

              <div className="stats-grid">

                <div className="stat-card">
                  <div className="stat-icon purple">
                    <FileText size={21} />
                  </div>

                  <span>Total documents</span>
                  <h2>{loading ? '...' : documents.length}</h2>
                </div>

                <div className="stat-card">
                  <div className="stat-icon green">
                    <CheckCircle size={21} />
                  </div>

                  <span>Ready documents</span>
                  <h2>{loading ? '...' : readyDocuments}</h2>
                </div>

              </div>

              <div className="recent-section">

                <div className="section-heading">
                  <div>
                    <h2>All documents</h2>
                    <p>Your complete research paper collection.</p>
                  </div>
                </div>

                {loading ? (

                  <div className="empty-state">
                    Loading documents...
                  </div>

                ) : error ? (

                  <div className="empty-state">
                    {error}
                  </div>

                ) : documents.length === 0 ? (

                  <div className="empty-state">
                    <FileText size={30} />
                    <h3>No documents yet</h3>
                    <p>Upload your first research paper.</p>
                  </div>

                ) : (

                  <div className="documents-list">

                    {documents.map(doc => (

                      <div
                        className="document-row"
                        key={doc.id}
                      >

                        <div className="document-icon">
                          <FileText size={22} />
                        </div>

                        <div className="document-info">
                          <h3>{doc.original_name}</h3>

                          <p>
                            {doc.chunk_count} chunks · {doc.vector_count} vectors
                          </p>
                        </div>

                        <span className={`status-badge ${doc.status}`}>
                          {doc.status}
                        </span>

                        <button
                          className="delete-button"
                          disabled={deletingId === doc.id}
                          onClick={() =>
                            handleDelete(doc.id, doc.original_name)
                          }
                          title="Delete document"
                        >
                          {deletingId === doc.id ? (
                            <Loader2 size={17} className="spin" />
                          ) : (
                            <Trash2 size={17} />
                          )}
                        </button>

                      </div>

                    ))}

                  </div>

                )}

              </div>

            </div>

          )}

          {/* RESEARCH CHAT */}

          {activePage === 'Research Chat' && (

            <div className="chat-page">

              <div className="welcome-section">

                <div>

                  <div className="eyebrow">
                    <Sparkles size={15} />
                    AI-POWERED RESEARCH
                  </div>

                  <h1>
                    Research <span>Chat.</span>
                  </h1>

                  <p>
                    Ask questions about your uploaded research papers
                    and get answers grounded in their content.
                  </p>

                </div>

              </div>

              <div className="chat-container">

                <div className="chat-messages">

                  {messages.length === 0 && (

                    <div className="chat-welcome">

                      <div className="action-icon purple">
                        <MessageSquare size={25} />
                      </div>

                      <h2>What would you like to research?</h2>

                      <p>
                        Ask a question about your uploaded PDF documents.
                        PaperMind will retrieve relevant information
                        from your research papers.
                      </p>

                      {documents.length === 0 && (
                        <p className="chat-hint">
                          Upload a PDF before asking your first question.
                        </p>
                      )}

                    </div>

                  )}

                  {messages.map((message, index) => (

                    <div
                      key={index}
                      className={`chat-message ${message.role}`}
                    >

                      <div className="message-content">

                        <strong>
                          {message.role === 'user'
                            ? 'You'
                            : 'PaperMind AI'}
                        </strong>

                        <p>{message.content}</p>

                        {message.sources?.length > 0 && (

                          <div className="message-sources">

                            <strong>Sources</strong>

                            {message.sources.map((source, sourceIndex) => (

                              <div
                                key={sourceIndex}
                                className="source-item"
                              >

                                <FileText size={15} />

                                <span>
                                  {source.document_name || 'Research document'}

                                  {source.page_number != null
                                    ? ` · Page ${source.page_number}`
                                    : ''}
                                </span>

                              </div>

                            ))}

                          </div>

                        )}

                      </div>

                    </div>

                  ))}

                  {chatLoading && (

                    <div className="chat-message assistant">

                      <div className="message-content">

                        <strong>PaperMind AI</strong>

                        <p>
                          <Loader2 size={16} className="spin" />
                          {' '}Analyzing your research papers...
                        </p>

                      </div>

                    </div>

                  )}

                  {chatError && (
                    <div className="upload-message error">
                      <AlertCircle size={18} />
                      {chatError}
                    </div>
                  )}

                  <div ref={messagesEndRef} />

                </div>

                <form
                  className="chat-input-area"
                  onSubmit={handleAskQuestion}
                >

                  <input
                    type="text"
                    placeholder="Ask something about your research papers..."
                    value={question}
                    onChange={event => setQuestion(event.target.value)}
                    disabled={chatLoading}
                  />

                  <button
                    type="submit"
                    className="primary-button"
                    disabled={chatLoading || !question.trim()}
                  >
                    {chatLoading ? (
                      <Loader2 size={18} className="spin" />
                    ) : (
                      <Send size={18} />
                    )}

                    Send
                  </button>

                </form>

              </div>

            </div>

          )}

          {/* HISTORY */}

          {activePage === 'History' && (

            <div className="history-page">

              <div className="welcome-section">

                <div>

                  <div className="eyebrow">
                    <History size={15} />
                    YOUR RESEARCH ACTIVITY
                  </div>

                  <h1>
                    Conversation <span>History.</span>
                  </h1>

                  <p>
                    Review your previous research questions and answers.
                  </p>

                </div>

                <button
                  className="secondary-button"
                  onClick={loadHistory}
                  disabled={historyLoading}
                >
                  <RefreshCw
                    size={16}
                    className={historyLoading ? 'spin' : ''}
                  />
                  Refresh
                </button>

              </div>

              {historyError && (
                <div className="upload-message error">
                  <AlertCircle size={18} />
                  {historyError}
                </div>
              )}

              {historyLoading ? (

                <div className="empty-state">
                  <Loader2 size={24} className="spin" />
                  <p>Loading conversation history...</p>
                </div>

              ) : history.length === 0 ? (

                <div className="empty-state">
                  <History size={30} />
                  <h3>No conversations yet</h3>
                  <p>
                    Your previous conversations will appear here
                    if they are saved by the backend.
                  </p>

                  <button
                    className="primary-button"
                    onClick={() => navigateTo('Research Chat')}
                  >
                    Start researching
                  </button>
                </div>

              ) : (

                <div className="history-list">

                  {history.map((item, index) => (

                    <div className="history-card" key={item.id ?? index}>

                      <div className="history-card-heading">

                        <div className="action-icon blue">
                          <MessageSquare size={20} />
                        </div>

                        <span>
                          {item.timestamp
                            ? new Date(item.timestamp).toLocaleString()
                            : 'Previous conversation'}
                        </span>

                      </div>

                      <h3>{item.question}</h3>

                      <p>{item.answer || 'No answer available.'}</p>

                      {item.sources?.length > 0 && (

                        <div className="message-sources">

                          <strong>Sources</strong>

                          {item.sources.map((source, sourceIndex) => (

                            <div
                              className="source-item"
                              key={sourceIndex}
                            >
                              <FileText size={15} />

                              <span>
                                {source.document_name || 'Research document'}
                                {source.page_number != null
                                  ? ` · Page ${source.page_number}`
                                  : ''}
                              </span>

                            </div>

                          ))}

                        </div>

                      )}

                    </div>

                  ))}

                </div>

              )}

            </div>

          )}

          {/* SETTINGS */}

          {activePage === 'Settings' && (

            <div className="settings-page">

              <div className="welcome-section">

                <div>

                  <div className="eyebrow">
                    <Settings size={15} />
                    APPLICATION CONFIGURATION
                  </div>

                  <h1>
                    Workspace <span>Settings.</span>
                  </h1>

                  <p>
                    Check your PaperMind application and backend status.
                  </p>

                </div>

              </div>

              <div className="settings-card">

                <h3>Backend connection</h3>

                <p>
                  API endpoint: http://127.0.0.1:8000
                </p>

                <span
                  className={`status-badge ${
                    backendStatus === 'healthy' ? 'ready' : 'error'
                  }`}
                >
                  {backendStatus}
                </span>

              </div>

              <div className="settings-card">

                <h3>Document storage</h3>

                <p>
                  Total documents: {documents.length}
                </p>

                <p>
                  Indexed chunks: {totalChunks}
                </p>

              </div>

              <div className="settings-card">

                <h3>Application</h3>

                <p>PaperMind Research Assistant</p>
                <p>React · FastAPI · FAISS · SQLite</p>

              </div>

            </div>

          )}

        </section>

      </main>

    </div>
  )
}

// Reusable document row
function DocumentRow({ doc }) {

  return (

    <div className="document-row">

      <div className="document-icon">
        <FileText size={22} />
      </div>

      <div className="document-info">

        <h3>{doc.original_name}</h3>

        <p>
          {doc.chunk_count} chunks · {doc.status}
        </p>

      </div>

      <span className={`status-badge ${doc.status}`}>
        {doc.status}
      </span>

    </div>

  )
}

export default App