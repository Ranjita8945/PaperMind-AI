const API_BASE_URL = 'http://127.0.0.1:8000'

// Check backend health
export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`)

  if (!response.ok) {
    throw new Error('Backend connection failed')
  }

  return response.json()
}

// Get all documents
export async function getDocuments() {
  const response = await fetch(`${API_BASE_URL}/documents`)

  if (!response.ok) {
    throw new Error('Failed to fetch documents')
  }

  return response.json()
}

// Upload PDF
export async function uploadDocument(file) {
  const formData = new FormData()

  formData.append('file', file)

  const response = await fetch(`${API_BASE_URL}/upload`, {
    method: 'POST',
    body: formData
  })

  if (!response.ok) {
    const error = await response.json()
    throw new Error(error.detail || 'Upload failed')
  }

  return response.json()
}

// Delete document
export async function deleteDocument(id) {
  const response = await fetch(
    `${API_BASE_URL}/documents/${id}`,
    {
      method: 'DELETE'
    }
  )

  if (!response.ok) {
    throw new Error('Failed to delete document')
  }

  return response.json()
}

// Get conversation history
export async function getHistory() {
  const response = await fetch(
    `${API_BASE_URL}/history?limit=50`
  )

  if (!response.ok) {
    throw new Error('Failed to fetch conversation history')
  }

  return response.json()
}

// Ask a question using the RAG backend
export async function askQuestion(question, top_k = 5) {
  const response = await fetch(`${API_BASE_URL}/answer`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      question,
      top_k
    })
  })

  if (!response.ok) {
    const error = await response.json()
    throw new Error(error.detail || 'Failed to generate answer')
  }

  return response.json()
}