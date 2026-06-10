import axios from 'axios';
import type { ChatResponse } from '../types';

/** Human-readable message from axios / FastAPI validation errors */
export function formatApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data = error.response?.data as { detail?: string | Array<{ msg?: string }> } | undefined;
    if (data && typeof data === 'object' && data.detail !== undefined) {
      const d = data.detail;
      if (typeof d === 'string') return d;
      if (Array.isArray(d)) {
        return d.map((x) => (typeof x === 'object' && x && 'msg' in x ? (x as { msg: string }).msg : String(x))).join('; ');
      }
    }
    if (error.code === 'ERR_NETWORK') {
      return 'Cannot reach the API. Start the backend and check the URL (e.g. http://127.0.0.1:8000).';
    }
    return error.message || 'Request failed';
  }
  if (error instanceof Error) return error.message;
  return 'Something went wrong';
}

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://127.0.0.1:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const chatApi = {
  generateQuestion: async (
    category: string,
    userId: string,
    options?: {
      questionIndex?: number;
      previousQuestions?: string[];
      resumeBased?: boolean;
    }
  ): Promise<ChatResponse> => {
    const response = await api.post('/api/chat/generate-question', {
      message: category,
      user_id: userId,
      question_index: options?.questionIndex,
      previous_questions: options?.previousQuestions?.length ? options.previousQuestions : undefined,
      resume_based: options?.resumeBased === true,
    });
    return response.data;
  },

  evaluateAnswer: async (
    answer: string,
    userId: string,
    company?: string,
    question?: string,
    questionIndex?: number,
    signal?: AbortSignal
  ): Promise<ChatResponse> => {
    const response = await api.post(
      '/api/chat/evaluate-answer',
      {
        message: answer,
        user_id: userId,
        company: company,
        question: question,
        question_index: questionIndex,
      },
      { signal }
    );
    return response.data;
  },
};

export const resumeApi = {
  uploadResume: async (userId: string, file: File): Promise<unknown> => {
    const formData = new FormData();
    formData.append('file', file);
    const response = await api.post(
      `/api/resume/upload?user_id=${encodeURIComponent(userId)}`,
      formData,
      {
        headers: { 'Content-Type': 'multipart/form-data' },
      }
    );
    return response.data;
  },

  deleteResume: async (userId: string): Promise<unknown> => {
    const response = await api.delete(`/api/resume/delete/${encodeURIComponent(userId)}`);
    return response.data;
  },

  checkResume: async (
    userId: string
  ): Promise<{
    has_resume?: boolean;
    chunk_count?: number;
    upload_filename?: string | null;
    has_upload_file?: boolean;
  }> => {
    const response = await api.get(`/api/resume/check/${encodeURIComponent(userId)}`);
    return response.data;
  },

  listIndexedUsers: async (): Promise<{ user_ids?: string[] }> => {
    const response = await api.get('/api/resume/indexed-users');
    return response.data;
  },
};

export const systemApi = {
  healthCheck: async (): Promise<unknown> => {
    const response = await api.get('/health');
    return response.data;
  },
};

export default api;
