/** Types used by the default App shell and chat API client */

export interface ChatRequest {
  message: string;
  session_id?: string;
  user_id: string;
  company?: string;
  include_context?: boolean;
  include_memory?: boolean;
  question_index?: number;
  previous_questions?: string[];
  resume_based?: boolean;
}

export interface DocumentSource {
  content: string;
  metadata: Record<string, unknown>;
  similarity_score: number;
  source: string;
  filename: string;
  chunk_id: string;
}

export interface ChatResponse {
  response: string;
  session_id: string;
  message_id: string;
  sources_used: DocumentSource[];
  tools_used: string[];
  metadata?: Record<string, unknown>;
}
