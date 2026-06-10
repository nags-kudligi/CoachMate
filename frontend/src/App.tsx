import React, { useState, useCallback, useEffect, useRef, memo } from 'react';
import { Mic, MicOff, Volume2, VolumeX } from 'lucide-react';
import { systemApi, chatApi, resumeApi, formatApiError } from './services/api';
import ttsService from './services/ttsService';
import { createSpeechRecognition, isSpeechRecognitionSupported } from './services/speechDictation';
import FeedbackPanel from './components/FeedbackPanel';
import {
  buildConsolidatedMarkdown,
  mergeUniquePoints,
  parseEvaluationResponse,
} from './utils/feedbackParser';
import './index.css';

const TOTAL_QUESTIONS = 5;

const resumeLabelStorageKey = (userId: string) => `resume_filename_${userId}`;

const getStoredResumeLabel = (userId: string): string | null =>
  localStorage.getItem(resumeLabelStorageKey(userId));

const persistResumeLabel = (userId: string, filename: string) => {
  localStorage.setItem(resumeLabelStorageKey(userId), filename);
};

const clearStoredResumeLabel = (userId: string) => {
  localStorage.removeItem(resumeLabelStorageKey(userId));
};

const companies = ['Google', 'Amazon', 'Microsoft', 'Apple', 'Meta', 'Netflix', 'Tesla'];

const CompanyChip = memo(
  ({
    company,
    isSelected,
    onClick,
    disabled,
  }: {
    company: string;
    isSelected: boolean;
    onClick: () => void;
    disabled?: boolean;
  }) => (
    <button
      type="button"
      className={`company-chip ${isSelected ? 'active' : ''}`}
      onClick={onClick}
      disabled={disabled}
      style={{
        opacity: disabled ? 0.5 : 1,
        cursor: disabled ? 'not-allowed' : 'pointer',
        border: 'none',
        background: 'transparent',
        font: 'inherit',
        padding: 0,
      }}
    >
      <span className="company-logo" /> {company}
    </button>
  )
);

type AnsweredSessionRow = {
  kind: 'answered';
  questionNumber: number;
  score: number;
  markdown: string;
  improvements: string[];
  strengths: string[];
};

type SkippedSessionRow = { kind: 'skipped'; questionNumber: number };

type SessionRow = AnsweredSessionRow | SkippedSessionRow;

const sortSessionRows = (rows: SessionRow[]): SessionRow[] =>
  [...rows].sort((a, b) => a.questionNumber - b.questionNumber);

const App: React.FC = () => {
  const [userId, setUserId] = useState(() => {
    const stored = localStorage.getItem('user_id');
    if (stored) return stored;
    const id = `user_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    localStorage.setItem('user_id', id);
    return id;
  });

  const [healthOk, setHealthOk] = useState<boolean | null>(null);
  const [selectedCompany, setSelectedCompany] = useState('Google');

  /** false until user clicks Start full session */
  const [sessionActive, setSessionActive] = useState(false);
  const [sessionComplete, setSessionComplete] = useState(false);

  const [questionIndex, setQuestionIndex] = useState(0);
  const [currentQuestion, setCurrentQuestion] = useState('');
  const [answerText, setAnswerText] = useState('');
  /** One entry per question in order (answered or skipped) */
  const [sessionRows, setSessionRows] = useState<SessionRow[]>([]);
  const sessionRowsRef = useRef<SessionRow[]>([]);

  const [loadingQuestion, setLoadingQuestion] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  /** Questions already shown this session — sent to API so the next one is not a repeat */
  const priorQuestionsRef = useRef<string[]>([]);
  /** True for this session if /resume/check had chunks at Start — keeps all questions resume-based even if UI state lags */
  const sessionResumeGroundingRef = useRef(false);
  /** Aborted only when the user skips — not on a new submit click */
  const evaluateAbortRef = useRef<AbortController | null>(null);
  const submittingRef = useRef(false);
  const skippingRef = useRef(false);

  const syncSessionRows = useCallback((rows: SessionRow[]) => {
    sessionRowsRef.current = rows;
    setSessionRows(rows);
  }, []);

  /** Record outcome for a question; returns false if that slot was already filled. */
  const recordSessionRow = useCallback(
    (row: SessionRow): boolean => {
      if (sessionRowsRef.current.some((r) => r.questionNumber === row.questionNumber)) {
        return false;
      }
      syncSessionRows([...sessionRowsRef.current, row]);
      return true;
    },
    [syncSessionRows]
  );

  const clearSessionProgress = useCallback(() => {
    evaluateAbortRef.current?.abort();
    evaluateAbortRef.current = null;
    submittingRef.current = false;
    skippingRef.current = false;
    syncSessionRows([]);
  }, [syncSessionRows]);

  /** Voice assist: TTS for questions/feedback + Web Speech dictation (same browser APIs as travel-agent-2025 TTS layer). */
  const [voiceAssist, setVoiceAssist] = useState(false);
  const [micListening, setMicListening] = useState(false);
  const [ttsMuted, setTtsMuted] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [speechSupported] = useState(() => isSpeechRecognitionSupported());

  const lastSpokenQuestionRef = useRef('');
  const userWantsMicRef = useRef(false);
  const haltingForTtsRef = useRef(false);
  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const dictationBaseRef = useRef('');
  const aggregatedSinceStartRef = useRef('');

  const [resumeUploaded, setResumeUploaded] = useState(false);
  const [resumeFileLabel, setResumeFileLabel] = useState<string | null>(null);
  const [resumeUploading, setResumeUploading] = useState(false);
  const [resumeError, setResumeError] = useState<string | null>(null);

  useEffect(() => {
    const check = async () => {
      try {
        await systemApi.healthCheck();
        setHealthOk(true);
      } catch {
        setHealthOk(false);
      }
    };
    check();
    const t = setInterval(check, 120000);
    return () => clearInterval(t);
  }, []);

  const applyResumeCheckResult = useCallback(
    (
      data: { has_resume?: boolean; chunk_count?: number; upload_filename?: string | null },
      forUserId: string = userId
    ) => {
      const hasResume = !!(data?.has_resume && (data.chunk_count ?? 0) > 0);
      setResumeUploaded(hasResume);
      if (hasResume) {
        setResumeFileLabel(
          getStoredResumeLabel(forUserId) || data.upload_filename || 'Saved resume on file'
        );
      } else {
        setResumeFileLabel(null);
      }
      return hasResume;
    },
    [userId]
  );

  useEffect(() => {
    if (healthOk !== true) return;

    let cancelled = false;
    (async () => {
      try {
        let activeUserId = userId;
        let data = await resumeApi.checkResume(activeUserId);
        if (
          !cancelled &&
          !(data?.has_resume && (data.chunk_count ?? 0) > 0)
        ) {
          const indexed = await resumeApi.listIndexedUsers();
          const candidates = indexed.user_ids ?? [];
          if (candidates.length === 1 && candidates[0] !== activeUserId) {
            activeUserId = candidates[0];
            localStorage.setItem('user_id', activeUserId);
            setUserId(activeUserId);
            data = await resumeApi.checkResume(activeUserId);
          }
        }
        if (!cancelled) {
          applyResumeCheckResult(data, activeUserId);
        }
      } catch {
        /* ignore */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [userId, healthOk, applyResumeCheckResult]);

  const beginRecognitionRef = useRef<() => void>(() => {});

  const beginRecognition = useCallback(() => {
    if (!isSpeechRecognitionSupported()) {
      setVoiceError('Speech recognition is not supported in this browser. Use Chrome or Edge.');
      return;
    }
    setVoiceError(null);
    userWantsMicRef.current = true;
    if (ttsService.isSpeaking()) {
      ttsService.cancel();
    }
    const prev = recognitionRef.current;
    if (prev) {
      try {
        prev.stop();
      } catch {
        /* ignore */
      }
      recognitionRef.current = null;
    }
    const rec = createSpeechRecognition();
    if (!rec) {
      setVoiceError('Could not start speech recognition.');
      return;
    }
    const base = answerText;
    dictationBaseRef.current = base.length === 0 || base.endsWith(' ') ? base : `${base} `;
    aggregatedSinceStartRef.current = '';

    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = 'en-US';

    rec.onresult = (event: SpeechRecognitionEvent) => {
      let interim = '';
      let line = aggregatedSinceStartRef.current;
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const row = event.results[i];
        const piece = row[0].transcript;
        if (row.isFinal) {
          line += piece;
        } else {
          interim += piece;
        }
      }
      aggregatedSinceStartRef.current = line;
      setAnswerText(dictationBaseRef.current + line + interim);
    };

    rec.onerror = (ev: SpeechRecognitionErrorEvent) => {
      if (ev.error === 'aborted' || ev.error === 'no-speech') return;
      setVoiceError(ev.message || ev.error || 'Speech error');
    };

    rec.onend = () => {
      if (haltingForTtsRef.current) {
        recognitionRef.current = null;
        setMicListening(false);
        return;
      }
      if (userWantsMicRef.current && !ttsService.isSpeaking()) {
        try {
          rec.start();
          setMicListening(true);
        } catch {
          recognitionRef.current = null;
          setMicListening(false);
        }
      } else {
        recognitionRef.current = null;
        setMicListening(false);
      }
    };

    recognitionRef.current = rec;
    try {
      rec.start();
      setMicListening(true);
    } catch {
      recognitionRef.current = null;
      setMicListening(false);
      setVoiceError('Microphone blocked or unavailable.');
    }
  }, [answerText]);

  useEffect(() => {
    beginRecognitionRef.current = beginRecognition;
  }, [beginRecognition]);

  useEffect(() => {
    ttsService.setOnSpeakStart(() => {
      haltingForTtsRef.current = true;
      const r = recognitionRef.current;
      if (r) {
        try {
          r.stop();
        } catch {
          /* ignore */
        }
      }
      setMicListening(false);
    });
    ttsService.setOnSpeakEnd(() => {
      haltingForTtsRef.current = false;
      if (userWantsMicRef.current) {
        window.setTimeout(() => beginRecognitionRef.current(), 0);
      }
    });
    return () => {
      userWantsMicRef.current = false;
      haltingForTtsRef.current = false;
      ttsService.setOnSpeakStart(null);
      ttsService.setOnSpeakEnd(null);
      ttsService.cancel();
      const r = recognitionRef.current;
      recognitionRef.current = null;
      if (r) {
        try {
          r.stop();
        } catch {
          /* ignore */
        }
      }
    };
  }, []);

  useEffect(() => {
    if (
      !voiceAssist ||
      !sessionActive ||
      sessionComplete ||
      loadingQuestion ||
      !currentQuestion.trim()
    ) {
      return;
    }
    if (lastSpokenQuestionRef.current === currentQuestion) return;
    lastSpokenQuestionRef.current = currentQuestion;
    ttsService.speak(currentQuestion);
  }, [voiceAssist, sessionActive, sessionComplete, loadingQuestion, currentQuestion]);

  const toggleMic = useCallback(() => {
    if (micListening) {
      userWantsMicRef.current = false;
      haltingForTtsRef.current = false;
      const r = recognitionRef.current;
      recognitionRef.current = null;
      if (r) {
        try {
          r.stop();
        } catch {
          /* ignore */
        }
      }
      setMicListening(false);
      return;
    }
    ttsService.cancel();
    beginRecognition();
  }, [micListening, beginRecognition]);

  const toggleTtsMute = useCallback(() => {
    setTtsMuted(ttsService.toggleMute());
  }, []);

  const toggleVoiceAssist = useCallback(() => {
    setVoiceAssist((v) => {
      const next = !v;
      if (!next) {
        haltingForTtsRef.current = false;
        ttsService.cancel();
        setVoiceError(null);
      }
      return next;
    });
  }, []);

  const repeatQuestionSpoken = useCallback(() => {
    if (!currentQuestion.trim()) return;
    ttsService.speak(currentQuestion);
  }, [currentQuestion]);

  const fetchQuestion = useCallback(
    async (
      company: string,
      questionNumber: number,
      opts?: { resumeBasedOverride?: boolean }
    ) => {
      setLoadingQuestion(true);
      setError(null);
      const previous =
        questionNumber <= 1 ? [] : [...priorQuestionsRef.current];
      const useResume =
        opts?.resumeBasedOverride !== undefined
          ? opts.resumeBasedOverride
          : resumeUploaded || sessionResumeGroundingRef.current;
      const resumeBased = useResume;
      try {
        const res = await chatApi.generateQuestion(company, userId, {
          questionIndex: questionNumber,
          previousQuestions: previous,
          resumeBased,
        });
        const text = (res.response || '').trim();
        setCurrentQuestion(text);
        if (text) {
          priorQuestionsRef.current = [...priorQuestionsRef.current, text];
        }
      } catch (e) {
        setError(formatApiError(e));
        setCurrentQuestion('');
      } finally {
        setLoadingQuestion(false);
      }
    },
    [userId, resumeUploaded]
  );

  const startSession = useCallback(async () => {
    setError(null);
    lastSpokenQuestionRef.current = '';
    clearSessionProgress();
    setSubmitting(false);
    setSessionComplete(false);
    setQuestionIndex(0);
    setAnswerText('');
    priorQuestionsRef.current = [];
    let serverHasResume = false;
    try {
      const data = await resumeApi.checkResume(userId);
      serverHasResume = !!(data?.has_resume && (data.chunk_count ?? 0) > 0);
      if (serverHasResume) {
        applyResumeCheckResult(data);
      }
    } catch {
      /* ignore */
    }
    const useResumeThisSession =
      serverHasResume || resumeUploaded || sessionResumeGroundingRef.current;
    if (!useResumeThisSession) {
      window.alert('Please attach Resume');
      return;
    }
    sessionResumeGroundingRef.current = useResumeThisSession;
    setSessionActive(true);
    await fetchQuestion(selectedCompany, 1, { resumeBasedOverride: true });
  }, [selectedCompany, fetchQuestion, userId, resumeUploaded, applyResumeCheckResult, clearSessionProgress]);

  const handleResumeFile = useCallback(
    async (fileList: FileList | null) => {
      const file = fileList?.[0];
      if (!file) return;
      setResumeError(null);
      setResumeUploading(true);
      try {
        await resumeApi.uploadResume(userId, file);
        persistResumeLabel(userId, file.name);
        setResumeUploaded(true);
        setResumeFileLabel(file.name);
        try {
          const data = await resumeApi.checkResume(userId);
          if (data?.has_resume && (data.chunk_count ?? 0) > 0) {
            sessionResumeGroundingRef.current = true;
          }
        } catch {
          /* ignore */
        }
      } catch (e) {
        setResumeError(formatApiError(e));
        setResumeUploaded(false);
        setResumeFileLabel(null);
      } finally {
        setResumeUploading(false);
      }
    },
    [userId]
  );

  const handleClearResume = useCallback(async () => {
    setResumeError(null);
    try {
      await resumeApi.deleteResume(userId);
      clearStoredResumeLabel(userId);
      setResumeUploaded(false);
      setResumeFileLabel(null);
      sessionResumeGroundingRef.current = false;
    } catch (e) {
      setResumeError(formatApiError(e));
    }
  }, [userId]);

  const resetSession = useCallback(() => {
    clearSessionProgress();
    setSubmitting(false);
    userWantsMicRef.current = false;
    haltingForTtsRef.current = false;
    ttsService.cancel();
    const r = recognitionRef.current;
    recognitionRef.current = null;
    if (r) {
      try {
        r.stop();
      } catch {
        /* ignore */
      }
    }
    setMicListening(false);
    lastSpokenQuestionRef.current = '';
    setSessionActive(false);
    setSessionComplete(false);
    setQuestionIndex(0);
    setCurrentQuestion('');
    setAnswerText('');
    setError(null);
    priorQuestionsRef.current = [];
    sessionResumeGroundingRef.current = false;
  }, [clearSessionProgress]);

  const advanceAfterQuestion = useCallback(
    async (fromIndex: number) => {
      const justFinished = fromIndex + 1 >= TOTAL_QUESTIONS;
      if (justFinished) {
        setSessionComplete(true);
      } else {
        const nextSlot = fromIndex + 2;
        setQuestionIndex((q) => q + 1);
        await fetchQuestion(selectedCompany, nextSlot);
      }
    },
    [selectedCompany, fetchQuestion]
  );

  const handleSubmitAnswer = useCallback(async () => {
    if (!answerText.trim() || submittingRef.current || loadingQuestion || sessionComplete) return;

    const forQuestion = questionIndex + 1;
    const atQuestionIndex = questionIndex;
    const answerSnapshot = answerText;
    const questionSnapshot = currentQuestion;

    const controller = new AbortController();
    evaluateAbortRef.current = controller;

    submittingRef.current = true;
    setSubmitting(true);
    setError(null);
    try {
      const res = await chatApi.evaluateAnswer(
        answerSnapshot,
        userId,
        selectedCompany,
        questionSnapshot,
        forQuestion,
        controller.signal
      );

      const parsed = parseEvaluationResponse(res);
      const answeredRow: AnsweredSessionRow = {
        kind: 'answered',
        questionNumber: forQuestion,
        score: parsed.overallScore,
        markdown: parsed.markdown,
        improvements: parsed.improvements,
        strengths: parsed.strengths,
      };

      recordSessionRow(answeredRow);
      setAnswerText('');

      if (voiceAssist) {
        const isLast = forQuestion >= TOTAL_QUESTIONS;
        ttsService.speak(
          isLast
            ? 'Session complete. Your full feedback is ready.'
            : `Answer recorded. Question ${forQuestion + 1} of ${TOTAL_QUESTIONS}.`
        );
      }

      await advanceAfterQuestion(atQuestionIndex);
    } catch (e) {
      if (controller.signal.aborted) return;
      setError(formatApiError(e));
    } finally {
      if (evaluateAbortRef.current === controller) {
        evaluateAbortRef.current = null;
      }
      submittingRef.current = false;
      setSubmitting(false);
    }
  }, [
    answerText,
    loadingQuestion,
    sessionComplete,
    userId,
    selectedCompany,
    currentQuestion,
    questionIndex,
    voiceAssist,
    advanceAfterQuestion,
    recordSessionRow,
  ]);

  const handleSkipQuestion = useCallback(async () => {
    if (sessionComplete || skippingRef.current) return;

    if (answerText.trim()) {
      const ok = window.confirm(
        'Skip this question? Anything in the answer box will not be scored or evaluated.'
      );
      if (!ok) return;
    }

    skippingRef.current = true;
    evaluateAbortRef.current?.abort();
    evaluateAbortRef.current = null;
    submittingRef.current = false;
    setSubmitting(false);

    const forQuestion = questionIndex + 1;
    const atQuestionIndex = questionIndex;

    setError(null);
    recordSessionRow({ kind: 'skipped', questionNumber: forQuestion });
    setAnswerText('');

    try {
      await advanceAfterQuestion(atQuestionIndex);
    } finally {
      skippingRef.current = false;
    }
  }, [
    sessionComplete,
    answerText,
    questionIndex,
    advanceAfterQuestion,
    recordSessionRow,
  ]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSubmitAnswer();
      }
    },
    [handleSubmitAnswer]
  );

  const orderedSessionRows = sortSessionRows(sessionRows);
  const answeredRows = orderedSessionRows.filter(
    (r): r is AnsweredSessionRow => r.kind === 'answered'
  );
  const skippedCount = orderedSessionRows.filter((r) => r.kind === 'skipped').length;
  const avgScore =
    answeredRows.length > 0
      ? answeredRows.reduce((a, r) => a + r.score, 0) / answeredRows.length
      : null;

  const consolidatedImprovements = mergeUniquePoints(
    answeredRows.map((r) => r.improvements)
  );
  const consolidatedStrengths = mergeUniquePoints(
    answeredRows.map((r) => r.strengths)
  );

  const consolidatedMarkdown =
    answeredRows.length > 0
      ? buildConsolidatedMarkdown(
          consolidatedStrengths,
          consolidatedImprovements,
          selectedCompany
        )
      : '';

  const companyLocked = sessionActive && !sessionComplete;

  return (
    <div className="app-shell">
      <div className="main" style={{ maxWidth: 720, margin: '0 auto', width: '100%' }}>
        <header className="topbar" style={{ borderBottom: '1px solid var(--border-subtle)' }}>
          <div className="brand">
            <img
              className="brand-logo"
              src={`${process.env.PUBLIC_URL || ''}/coachmate-logo.png`}
              alt=""
            />
            <span className="brand-name">
              Coach<span>Mate</span>
            </span>
          </div>
          <div className="topbar-right" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            {healthOk === false && <span>Backend offline</span>}
            {healthOk === true && <span style={{ color: 'var(--teal-bright)' }}>Connected</span>}
          </div>
        </header>

        <div className="content" style={{ paddingBottom: 48 }}>
          <div className="page-header fade-in" style={{ marginBottom: 28 }}>
            <h1 className="page-title">
              Behavioral interview <span className="highlight">practice</span>
            </h1>
            <p className="page-subtitle">
              Pick a company, start a session, answer five behavioral questions, then see your session
              score.
            </p>
          </div>

          {error && (
            <div
              className="card"
              style={{
                marginBottom: 20,
                padding: 14,
                borderColor: 'rgba(255,96,96,0.35)',
                color: 'var(--text-primary)',
              }}
            >
              {error}
            </div>
          )}

          {/* Company — always visible; locked during an active session */}
          <div className="card" style={{ marginBottom: 20 }}>
            <div className="card-header">
              <span className="card-title">Target company</span>
            </div>
            <p style={{ fontSize: 13, color: 'var(--text-secondary)', margin: '0 0 14px' }}>
              {companyLocked
                ? 'Company is fixed for this session.'
                : 'Select where you are interviewing.'}
            </p>
            <div className="company-selector">
              {companies.map((company) => (
                <CompanyChip
                  key={company}
                  company={company}
                  isSelected={selectedCompany === company}
                  disabled={companyLocked}
                  onClick={() => {
                    if (!companyLocked) setSelectedCompany(company);
                  }}
                />
              ))}
            </div>
          </div>

          {!sessionActive && !sessionComplete && (
            <div className="card" style={{ marginBottom: 20 }}>
              <div className="card-header">
                <span className="card-title">Resume </span>
              </div>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', margin: '0 0 12px', lineHeight: 1.5 }}>
                Upload your resume (PDF, DOCX, or TXT). All <strong>{TOTAL_QUESTIONS} questions</strong> in the
                session are behavioral prompts tailored to your background and {selectedCompany}.
              </p>
              {resumeError && (
                <p style={{ fontSize: 13, color: '#ff8a8a', marginBottom: 10 }}>{resumeError}</p>
              )}
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 12 }}>
                <label className="resume-upload-label">
                  <input
                    type="file"
                    accept=".pdf,.doc,.docx,.txt,application/pdf"
                    disabled={resumeUploading}
                    onChange={(e) => {
                      void handleResumeFile(e.target.files);
                      e.target.value = '';
                    }}
                  />
                  {resumeUploading ? 'Uploading…' : 'Choose file'}
                </label>
                {resumeUploaded && (
                  <>
                    <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                      {resumeFileLabel || 'Resume on file'}
                    </span>
                    <button type="button" className="skip-question-btn" onClick={() => void handleClearResume()}>
                      Remove resume
                    </button>
                  </>
                )}
              </div>
            </div>
          )}

          {!sessionActive && !sessionComplete && (
            <div className="card" style={{ textAlign: 'center', padding: '32px 24px' }}>
              <p style={{ color: 'var(--text-secondary)', marginBottom: 20, fontSize: 15 }}>
                When you are ready, start a full session. You will get{' '}
                <strong>{TOTAL_QUESTIONS} resume-based questions</strong> for{' '}
                <strong>{selectedCompany}</strong>, then a combined session score. Attach a resume before
                starting.
              </p>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 10,
                  marginBottom: 20,
                  fontSize: 14,
                  color: 'var(--text-secondary)',
                  lineHeight: 1.5,
                  textAlign: 'left',
                  maxWidth: 520,
                  marginLeft: 'auto',
                  marginRight: 'auto',
                }}
              >
                <input
                  id="voice-assist-presession"
                  type="checkbox"
                  checked={voiceAssist}
                  onChange={toggleVoiceAssist}
                  style={{ marginTop: 3, flexShrink: 0 }}
                />
                <div style={{ cursor: 'default' }}>
                  <label htmlFor="voice-assist-presession" style={{ cursor: 'pointer' }}>
                    <strong style={{ color: 'var(--text-primary)' }}>Voice assist</strong> — reads each
                    question aloud and announces when session feedback is ready. Use{' '}
                    <strong>Dictate answer</strong> anytime (Chrome/Edge) to speak into the text box.
                  </label>
                </div>
              </div>
              <button type="button" className="cta-btn" onClick={startSession}>
                Start full session
              </button>
            </div>
          )}

          {sessionActive && !sessionComplete && (
            <div className="card">
              <div className="card-header">
                <span className="card-title">
                  Question {questionIndex + 1} of {TOTAL_QUESTIONS}
                </span>
                <span style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                  {resumeUploaded && (
                    <span className="resume-question-pill">From your resume</span>
                  )}
                  <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{selectedCompany}</span>
                </span>
              </div>

              <div className="voice-toolbar">
                <label
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 8,
                    cursor: 'pointer',
                    fontSize: 13,
                    color: 'var(--text-secondary)',
                  }}
                >
                  <input type="checkbox" checked={voiceAssist} onChange={toggleVoiceAssist} />
                  Voice assist
                </label>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={repeatQuestionSpoken}
                  disabled={!voiceAssist || loadingQuestion || !currentQuestion.trim()}
                  style={{ fontSize: 13 }}
                >
                  Read question again
                </button>
                <button
                  type="button"
                  className={`btn-ghost ${micListening ? 'voice-mic-on' : ''}`}
                  onClick={toggleMic}
                  disabled={loadingQuestion || submitting || !speechSupported}
                  title={
                    !speechSupported
                      ? 'Speech recognition requires Chrome or Edge'
                      : micListening
                        ? 'Stop dictation'
                        : 'Speak your answer — text appears in the box below'
                  }
                  style={{ fontSize: 13, display: 'inline-flex', alignItems: 'center', gap: 6 }}
                >
                  {micListening ? <MicOff size={16} /> : <Mic size={16} />}
                  {micListening ? 'Stop mic' : 'Dictate answer'}
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={toggleTtsMute}
                  disabled={!voiceAssist}
                  style={{ fontSize: 13, display: 'inline-flex', alignItems: 'center', gap: 6 }}
                  title={ttsMuted ? 'Unmute read-aloud' : 'Mute read-aloud'}
                >
                  {ttsMuted ? <VolumeX size={16} /> : <Volume2 size={16} />}
                  {ttsMuted ? 'Unmute' : 'Mute'}
                </button>
              </div>
              {!speechSupported && (
                <p style={{ fontSize: 13, color: 'var(--text-muted)', marginBottom: 12 }}>
                  Dictation needs Chrome or Edge (Web Speech API). You can still type your answer below.
                </p>
              )}
              {voiceError && (
                <p style={{ fontSize: 13, color: '#ff8a8a', marginBottom: 12 }}>{voiceError}</p>
              )}
              {micListening && (
                <p style={{ fontSize: 13, color: 'var(--teal-bright)', marginBottom: 12 }}>
                  Listening… speak your answer. Click <strong>Stop mic</strong> when done.
                </p>
              )}

              <div className="question-area" style={{ marginBottom: 16 }}>
                {loadingQuestion ? (
                  <p style={{ color: 'var(--text-secondary)' }}>Loading question…</p>
                ) : (
                  <p className="question-text" style={{ margin: 0 }}>
                    {currentQuestion || 'No question loaded.'}
                  </p>
                )}
              </div>

              <p
                style={{
                  fontSize: 12,
                  textTransform: 'uppercase',
                  letterSpacing: '0.08em',
                  color: 'var(--text-muted)',
                  marginBottom: 8,
                  fontWeight: 600,
                }}
              >
                Your answer
              </p>
              <div className="answer-input-wrap">
                <textarea
                  className="answer-input"
                  placeholder="Type your answer. Enter to submit (Shift+Enter for new line)."
                  value={answerText}
                  onChange={(e) => setAnswerText(e.target.value)}
                  onKeyDown={handleKeyDown}
                  disabled={submitting || loadingQuestion}
                  rows={6}
                />
              </div>
              <div className="answer-actions-row">
                <button
                  type="button"
                  className="submit-answer-btn"
                  onClick={() => void handleSubmitAnswer()}
                  disabled={submitting || loadingQuestion || !answerText.trim()}
                >
                  {submitting ? 'Evaluating…' : 'Submit'}
                </button>
                <button
                  type="button"
                  className="skip-question-btn"
                  onClick={() => void handleSkipQuestion()}
                >
                  Skip
                </button>
              </div>
              <p
                style={{
                  fontSize: 12,
                  color: 'var(--text-muted)',
                  marginTop: 10,
                  lineHeight: 1.45,
                  maxWidth: 520,
                }}
              >
                Skips are not scored. Feedback and your session score appear after all{' '}
                {TOTAL_QUESTIONS} questions.
              </p>

            </div>
          )}

          {sessionComplete && (
            <div className="card" style={{ padding: '28px 24px' }}>
              <div className="card-header">
                <span className="card-title">Session complete</span>
              </div>
              <p style={{ color: 'var(--text-secondary)', marginBottom: 24 }}>
                {selectedCompany} · {TOTAL_QUESTIONS} questions
              </p>

              <div
                style={{
                  padding: '24px 20px',
                  marginBottom: 24,
                  background: 'var(--bg-glass)',
                  borderRadius: 14,
                  border: '1px solid var(--border-subtle)',
                  textAlign: 'center',
                }}
              >
                <p
                  style={{
                    fontSize: 12,
                    textTransform: 'uppercase',
                    letterSpacing: '0.1em',
                    color: 'var(--text-muted)',
                    margin: '0 0 8px',
                    fontWeight: 600,
                  }}
                >
                  Session score
                </p>
                <div
                  style={{
                    fontFamily: '"Syne",sans-serif',
                    fontSize: 52,
                    fontWeight: 700,
                    color: avgScore !== null ? 'var(--teal-bright)' : 'var(--text-muted)',
                    letterSpacing: -1,
                    lineHeight: 1.1,
                  }}
                >
                  {avgScore !== null ? (
                    <>
                      {avgScore.toFixed(1)}
                      <span style={{ fontSize: 24, color: 'var(--text-secondary)', fontWeight: 500 }}>
                        {' '}
                        / 10
                      </span>
                    </>
                  ) : (
                    <span style={{ fontSize: 28 }}>—</span>
                  )}
                </div>
                <p style={{ fontSize: 14, color: 'var(--text-secondary)', margin: '12px 0 0' }}>
                  {answeredRows.length > 0
                    ? `Average of ${answeredRows.length} answered question${
                        answeredRows.length === 1 ? '' : 's'
                      }${skippedCount > 0 ? ` (${skippedCount} skipped, not in average)` : ''}`
                    : skippedCount > 0
                      ? 'No scored answers — all questions were skipped'
                      : 'No scored answers'}
                </p>
              </div>

              {orderedSessionRows.length > 0 && (
                <ol style={{ paddingLeft: 20, margin: '0 0 28px', color: 'var(--text-primary)' }}>
                  {orderedSessionRows.map((row) => (
                    <li key={row.questionNumber} style={{ marginBottom: 8 }}>
                      Question {row.questionNumber}:{' '}
                      {row.kind === 'answered' ? (
                        <strong>{row.score.toFixed(1)}</strong>
                      ) : (
                        <span style={{ color: 'var(--text-muted)' }}>skipped (not scored)</span>
                      )}
                      {row.kind === 'answered' ? '/10' : ''}
                    </li>
                  ))}
                </ol>
              )}

              {answeredRows.length === 0 && skippedCount > 0 && (
                <p
                  style={{
                    fontSize: 14,
                    color: 'var(--text-secondary)',
                    marginBottom: 24,
                    lineHeight: 1.5,
                  }}
                >
                  You did not submit answers for scoring. Skipped questions do not receive AI feedback.
                </p>
              )}

              {consolidatedMarkdown && (
                <div style={{ marginBottom: 28 }}>
                  <h2
                    style={{
                      fontFamily: '"Syne",sans-serif',
                      fontSize: 18,
                      fontWeight: 700,
                      margin: '0 0 14px',
                      color: 'var(--text-primary)',
                    }}
                  >
                    Session summary
                  </h2>
                  <p style={{ fontSize: 13, color: 'var(--text-secondary)', margin: '0 0 14px' }}>
                    Consolidated themes from all answered questions.
                  </p>
                  <div className="feedback-card">
                    <FeedbackPanel markdown={consolidatedMarkdown} />
                  </div>
                </div>
              )}

              {answeredRows.length > 0 && (
                <div style={{ marginBottom: 28 }}>
                  <h2
                    style={{
                      fontFamily: '"Syne",sans-serif',
                      fontSize: 18,
                      fontWeight: 700,
                      margin: '0 0 16px',
                      color: 'var(--text-primary)',
                    }}
                  >
                    Feedback by question
                  </h2>
                  {orderedSessionRows.map((row) =>
                    row.kind === 'skipped' ? (
                      <p
                        key={row.questionNumber}
                        style={{ fontSize: 14, color: 'var(--text-muted)', marginBottom: 16 }}
                      >
                        Question {row.questionNumber}: skipped — not scored
                      </p>
                    ) : (
                      <div key={row.questionNumber} className="feedback-card" style={{ marginBottom: 16 }}>
                        <p className="feedback-card-title">Question {row.questionNumber}</p>
                        <FeedbackPanel markdown={row.markdown} />
                      </div>
                    )
                  )}
                </div>
              )}
              <button type="button" className="cta-btn" onClick={resetSession}>
                New session
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default App;
