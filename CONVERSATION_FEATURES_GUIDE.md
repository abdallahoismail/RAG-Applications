# Conversation Features Guide

This guide demonstrates the new conversation memory, source attribution, and streaming features added to the RAG system.

## Features Overview

### 1. **Conversation Memory (Multi-Turn Dialogue)**
- Maintains conversation context across multiple queries
- Automatic session management with TTL (30 minutes)
- Context-aware query rewriting
- Perfect for chatbot interactions

### 2. **Source Attribution**
- Detailed source information for every answer
- Relevance scores and rankings
- Document metadata (filename, page, etc.)
- Verify answers against original sources

### 3. **Response Streaming**
- Real-time progress updates
- Token-by-token answer generation
- Better UX for long responses
- Server-Sent Events (SSE)

---

## API Endpoints

### New Endpoints Added:

```
POST   /query/with-sources      - Query with full source attribution
POST   /query/stream            - Streaming query with progress updates
POST   /sessions/create         - Create conversation session
GET    /sessions/{session_id}   - Get session info
DELETE /sessions/{session_id}   - Delete session
POST   /conversation/query      - Query with conversation context
```

---

## Usage Examples

### 1. Query with Source Attribution

**Request:**
```bash
curl -X POST http://localhost:8000/query/with-sources \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the attention mechanism?",
    "top_k": 5,
    "search_type": "hybrid"
  }'
```

**Response:**
```json
{
  "query": "What is the attention mechanism?",
  "answer": "The attention mechanism is a neural network technique...",
  "sources": [
    {
      "text": "Attention is a mechanism that allows neural networks...",
      "metadata": {
        "source": "attention_paper.pdf",
        "page": 3
      },
      "relevance_score": 0.95,
      "rank": 1
    },
    {
      "text": "In the context of transformers, attention computes...",
      "metadata": {
        "source": "transformer_paper.pdf",
        "page": 5
      },
      "relevance_score": 0.92,
      "rank": 2
    }
  ],
  "rewritten_query": null,
  "search_type": "hybrid",
  "total_sources": 5
}
```

**Benefits:**
- Verify answer accuracy against sources
- Show citations to users
- Track which documents contributed to the answer
- Transparency and trust

---

### 2. Streaming Queries

**JavaScript Client Example:**
```javascript
// Connect to streaming endpoint
const response = await fetch('http://localhost:8000/query/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What is attention mechanism?',
    top_k: 5,
    search_type: 'hybrid'
  })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const {done, value} = await reader.read();
  if (done) break;

  const chunk = decoder.decode(value);
  const lines = chunk.split('\n');

  for (const line of lines) {
    if (line.startsWith('data: ')) {
      const data = JSON.parse(line.slice(6));

      switch (data.stage) {
        case 'rewriting':
          console.log('Optimizing query...');
          break;

        case 'retrieving':
          console.log(`Searching ${data.count} documents...`);
          break;

        case 'reranking':
          console.log('Reranking results...');
          break;

        case 'streaming_token':
          // Append token to answer in real-time
          document.getElementById('answer').textContent += data.token;
          break;

        case 'complete':
          console.log('Complete!', data.response);
          break;

        case 'error':
          console.error('Error:', data.detail);
          break;
      }
    }
  }
}
```

**Python Client Example:**
```python
import requests
import json

url = "http://localhost:8000/query/stream"
payload = {
    "query": "What is attention mechanism?",
    "top_k": 5,
    "search_type": "hybrid"
}

response = requests.post(url, json=payload, stream=True)

for line in response.iter_lines():
    if line:
        line = line.decode('utf-8')
        if line.startswith('data: '):
            data = json.loads(line[6:])

            if data['stage'] == 'streaming_token':
                print(data['token'], end='', flush=True)
            elif data['stage'] == 'complete':
                print("\n\nSources:", len(data['response']['sources']))
```

**Progress Stages:**
1. `rewriting` - Query optimization in progress
2. `rewritten` - Query has been rewritten
3. `retrieving` - Searching documents
4. `retrieved` - Documents found
5. `reranking` - Reranking in progress
6. `reranked` - Reranking complete
7. `sources_ready` - Sources available
8. `generating` - Starting answer generation
9. `streaming_token` - Individual tokens being generated
10. `complete` - Final response with sources

---

### 3. Multi-Turn Conversations

**Step 1: Create a Session**
```bash
curl -X POST http://localhost:8000/sessions/create \
  -H "Content-Type: application/json" \
  -d '{
    "metadata": {
      "user_id": "user123",
      "topic": "machine_learning"
    }
  }'
```

**Response:**
```json
{
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "message": "Session created successfully"
}
```

**Step 2: First Query**
```bash
curl -X POST http://localhost:8000/conversation/query \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "query": "What is the attention mechanism?",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "query": "What is the attention mechanism?",
  "answer": "The attention mechanism is a neural network technique that allows models to focus on relevant parts of the input...",
  "sources": [...],
  "rewritten_query": null,
  "search_type": "hybrid",
  "total_sources": 5
}
```

**Step 3: Follow-up Query (Uses Context!)**
```bash
curl -X POST http://localhost:8000/conversation/query \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "query": "How is it used in transformers?",
    "top_k": 5
  }'
```

**What Happens:**
- System knows "it" refers to "attention mechanism" from previous turn
- Context-aware query might be rewritten to: "How is the attention mechanism used in transformers?"
- Better retrieval results because of clarified query

**Step 4: Get Session Info**
```bash
curl http://localhost:8000/sessions/a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

**Response:**
```json
{
  "session_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "total_turns": 2,
  "created_at": "2025-11-09T10:30:00",
  "last_accessed": "2025-11-09T10:35:00",
  "recent_queries": [
    "What is the attention mechanism?",
    "How is it used in transformers?"
  ],
  "metadata": {
    "user_id": "user123",
    "topic": "machine_learning"
  }
}
```

**Step 5: Delete Session (Optional)**
```bash
curl -X DELETE http://localhost:8000/sessions/a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

---

## Python SDK Example

```python
import requests
from typing import List, Dict, Any

class RAGClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session_id = None

    def create_session(self, metadata: Dict = None) -> str:
        """Create a new conversation session."""
        response = requests.post(
            f"{self.base_url}/sessions/create",
            json={"metadata": metadata or {}}
        )
        data = response.json()
        self.session_id = data["session_id"]
        return self.session_id

    def query(self, query: str, top_k: int = 5, search_type: str = "hybrid") -> Dict:
        """Query without conversation context."""
        response = requests.post(
            f"{self.base_url}/query/with-sources",
            json={
                "query": query,
                "top_k": top_k,
                "search_type": search_type
            }
        )
        return response.json()

    def conversation_query(self, query: str, top_k: int = 5) -> Dict:
        """Query with conversation context."""
        if not self.session_id:
            raise ValueError("No active session. Call create_session() first")

        response = requests.post(
            f"{self.base_url}/conversation/query",
            json={
                "session_id": self.session_id,
                "query": query,
                "top_k": top_k
            }
        )
        return response.json()

    def stream_query(self, query: str, top_k: int = 5):
        """Stream query with real-time updates."""
        response = requests.post(
            f"{self.base_url}/query/stream",
            json={"query": query, "top_k": top_k},
            stream=True
        )

        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    yield json.loads(line[6:])

    def get_session_info(self) -> Dict:
        """Get current session information."""
        if not self.session_id:
            raise ValueError("No active session")

        response = requests.get(
            f"{self.base_url}/sessions/{self.session_id}"
        )
        return response.json()


# Usage Example
if __name__ == "__main__":
    client = RAGClient()

    # Create session
    client.create_session(metadata={"user": "demo"})
    print(f"Session created: {client.session_id}")

    # First query
    response1 = client.conversation_query("What is attention mechanism?")
    print(f"\nQ1: {response1['query']}")
    print(f"A1: {response1['answer'][:200]}...")
    print(f"Sources: {response1['total_sources']}")

    # Follow-up query (uses context)
    response2 = client.conversation_query("How is it used in transformers?")
    print(f"\nQ2: {response2['query']}")
    print(f"A2: {response2['answer'][:200]}...")

    # Streaming example
    print("\n\nStreaming query:")
    for update in client.stream_query("Explain self-attention"):
        if update['stage'] == 'streaming_token':
            print(update['token'], end='', flush=True)
        elif update['stage'] == 'complete':
            print(f"\n\nComplete! Total sources: {update['response']['total_sources']}")
```

---

## Use Cases

### 1. **Chatbot Interface**
- User asks multiple related questions
- System maintains context across conversation
- Natural dialogue flow

**Example:**
```
User: "What is BERT?"
Bot: "BERT is a transformer-based model..."

User: "How does it differ from GPT?"
Bot: "Unlike BERT, GPT is unidirectional..."
(System knows "it" refers to BERT)

User: "Show me the paper"
Bot: "The original BERT paper is..."
(Still knows we're talking about BERT)
```

### 2. **Document Q&A with Citations**
- Users need to verify information
- Show exact sources for each answer
- Compliance and audit requirements

### 3. **Progressive Loading UI**
- Show search progress to users
- Stream answer as it's generated
- Better perceived performance

### 4. **Research Assistant**
- Multi-turn exploration of topics
- Track conversation history
- Reference previous answers

---

## Configuration

### Conversation Settings

Customize in `api/main.py`:
```python
conversation_manager = ConversationManager(
    max_history=5,              # Keep last 5 turns
    session_ttl_minutes=30,     # Session expires after 30min inactivity
    enable_context_rewriting=True,  # Enable context-aware query rewriting
    query_rewriter=query_rewriter   # Provide query rewriter instance
)
```

### Session Cleanup

Sessions automatically expire after 30 minutes of inactivity. For production, consider:

```python
# Add periodic cleanup task
import asyncio

async def cleanup_sessions():
    while True:
        await asyncio.sleep(300)  # Every 5 minutes
        conversation_manager.cleanup_expired_sessions()

# Add to lifespan startup
asyncio.create_task(cleanup_sessions())
```

---

## Best Practices

### 1. **Session Management**
- Create one session per user conversation
- Delete sessions when conversation ends
- Monitor active session count

### 2. **Source Attribution**
- Always show sources to users
- Include relevance scores when available
- Link to original documents

### 3. **Streaming**
- Use for queries that might take >2 seconds
- Show progress indicators to users
- Handle errors gracefully

### 4. **Error Handling**
- Check session exists before querying
- Handle expired sessions gracefully
- Provide fallback for failed context rewriting

---

## Troubleshooting

### "Session not found or expired"
- Session TTL is 30 minutes
- Create a new session
- Consider increasing TTL for your use case

### "Conversation manager not initialized"
- API startup failed
- Check logs for initialization errors
- Verify all dependencies installed

### Streaming not working
- Check CORS settings if calling from browser
- Verify client supports Server-Sent Events
- Check network/proxy settings

---

## Performance Considerations

### Memory Usage
- Each session stores last N conversation turns
- Default: 5 turns per session
- Adjust `max_history` based on your needs

### Session Storage
- Current implementation: In-memory (lost on restart)
- Production: Use Redis or database
- Consider implementing session persistence

### Streaming Overhead
- Minimal for text generation
- Network overhead for progress updates
- Consider disabling progress updates for simple queries

---

## Next Steps

1. **Add Authentication**
   - Tie sessions to authenticated users
   - Rate limiting per user

2. **Persistent Storage**
   - Save sessions to database
   - Survive API restarts

3. **Analytics**
   - Track conversation quality
   - Monitor session duration
   - Analyze common query patterns

4. **Frontend Integration**
   - Build React/Vue chat UI
   - Implement SSE client
   - Show source citations inline

---

## Interactive API Documentation

Visit http://localhost:8000/docs to try all endpoints interactively!

- Test streaming in browser
- Create and manage sessions
- See request/response schemas
- Try different search types
