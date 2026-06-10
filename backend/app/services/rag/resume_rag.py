"""
ResumeRAGPipeline — resume ingestion and resume-grounded interview questions.

Resume questions use only vector-retrieved resume chunks. Company knowledge is not
mixed into that prompt. General behavioral questions are generated in InterviewCoachAgent.
"""

import glob
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import PyPDF2
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from app.core.config import settings
from app.services.claude_service import ClaudeService
from app.services.gemini_embeddings import GeminiEmbeddings
from app.services.gemini_service import GeminiService

logger = logging.getLogger(__name__)

# For grounding checks — tokens this common are ignored (resume + question both use "experience", etc.)
_GROUNDING_STOPWORDS: Set[str] = frozenset({
    "about", "after", "also", "before", "been", "business", "could", "company", "describe",
    "during", "example", "experience", "from", "have", "help", "into", "just", "like", "made",
    "make", "many", "more", "most", "much", "only", "other", "project", "results", "result",
    "role", "situation", "some", "such", "team", "tell", "than", "that", "their", "there",
    "these", "they", "this", "those", "through", "time", "then", "them", "very", "were",
    "what", "when", "where", "which", "while", "will", "with", "within", "without", "work",
    "would", "your", "using", "used", "well",
})


def _meaningful_tokens(text: str) -> Set[str]:
    text = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return {w for w in text.split() if len(w) >= 5 and w not in _GROUNDING_STOPWORDS}


def _question_is_grounded_in_resume(question: str, resume_blob: str) -> bool:
    """True if the question clearly ties to resume text (overlap of substantive tokens or long span)."""
    if not (question and resume_blob):
        return False
    q_low = question.lower()
    rb = re.sub(r"\s+", " ", resume_blob.lower())
    # Long contiguous substring from resume appears in question (handles names, tools, quoted lines)
    for size in (12, 10, 8):
        if len(rb) < size:
            continue
        step = max(1, (len(rb) - size) // 24 + 1)
        for i in range(0, len(rb) - size + 1, step):
            sub = rb[i : i + size].strip()
            if len(sub) >= size - 1 and sub in q_low:
                return True
    rtoks = _meaningful_tokens(resume_blob)
    qtoks = _meaningful_tokens(question)
    if len(rtoks & qtoks) >= 1:
        return True
    for t in rtoks:
        if len(t) >= 8 and t in q_low:
            return True
    return False


def _friendly_resume_process_error(exc: Exception) -> str:
    """Map provider errors to short messages for API clients."""
    raw = str(exc)
    lower = raw.lower()
    if "insufficient_quota" in raw:
        return (
            "OpenAI API quota exceeded. If you still use OpenAI elsewhere, check "
            "https://platform.openai.com/account/billing"
        )
    if "resource exhausted" in lower or "resourceexhausted" in lower:
        return (
            "Gemini API quota or rate limit exceeded while embedding your resume. "
            "Retry later or check API usage limits in Google AI Studio."
        )
    if "429" in raw and "quota" in lower:
        return (
            "API quota or rate limit error while processing your resume. "
            "Check your Google AI / Gemini billing and usage limits."
        )
    if "quota" in lower and ("google" in lower or "generative" in lower):
        return (
            "Google Generative AI quota error while embedding your resume. "
            "Check https://aistudio.google.com/ and your API key limits."
        )
    return raw


try:
    import docx as python_docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


class ResumeRAGPipeline:
    """RAG pipeline combining company knowledge + user resume for personalised questions."""

    def __init__(self):
        self.claude = ClaudeService()
        self.gemini = GeminiService()
        self.embeddings = GeminiEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n\n", "\n\n", "\n•", "\n●", "\n", " ", ""],
        )

        # Two separate Chroma collections (no .persist() — PersistentClient handles this)
        self.company_store = Chroma(
            collection_name=settings.chroma_company_knowledge_collection,
            embedding_function=self.embeddings,
            persist_directory=settings.chroma_persist_directory,
        )
        self.resume_store = Chroma(
            collection_name=settings.chroma_user_resumes_collection,
            embedding_function=self.embeddings,
            persist_directory=settings.chroma_persist_directory,
        )

    # ──────────────────────────────────────────────────────────
    # Resume text pre-processing
    # ──────────────────────────────────────────────────────────
    @staticmethod
    def _segment_resume(text: str) -> List[str]:
        """Split resume text at section headers and company/role boundaries so chunks don't cross jobs."""
        lines = text.split('\n')
        segments: List[str] = []
        current: List[str] = []

        section_re = re.compile(
            r'^\s*(EXPERIENCE|EDUCATION|SKILLS|PROJECTS|ACADEMIC\s+PROJECTS|'
            r'PUBLICATIONS?|PAPER\s+PUBLICATIONS?|CERTIFICATIONS?|AWARDS?|'
            r'SUMMARY|OBJECTIVE|WORK\s+EXPERIENCE)\s*:?\s*$',
            re.IGNORECASE,
        )
        # Date-range pattern that signals a new company/role entry
        date_range_re = re.compile(
            r'\d{2}/\d{2,4}/\d{2,4}\s*[-–]\s*(?:\d{2}/\d{2,4}/\d{2,4}|[Pp]resent)'
        )

        for line in lines:
            stripped = line.strip()
            is_section = bool(section_re.match(stripped))
            is_entry = bool(date_range_re.search(stripped)) and len(stripped) > 20

            if (is_section or is_entry) and current:
                segments.append('\n'.join(current))
                current = []

            current.append(line)

        if current:
            segments.append('\n'.join(current))

        return [s for s in segments if s.strip()]

    @staticmethod
    def _clean_resume_snippet(text: str) -> str:
        """Strip addresses, date ranges, phone numbers, emails, and role titles from a snippet."""
        t = text
        # Date ranges: MM/DD/YYYY - MM/DD/YYYY  or  MM/YYYY - Present
        t = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}\s*[-–]\s*(?:\d{1,2}/\d{1,2}/\d{2,4}|[Pp]resent)', '', t)
        t = re.sub(r'\d{1,2}/\d{2,4}\s*[-–]\s*(?:\d{1,2}/\d{2,4}|[Pp]resent)', '', t)
        # Addresses: number + street-type words + city/country
        t = re.sub(
            r'\d+[,\s]+[\w\s]+?(?:Road|Layout|Street|Ave|Avenue|Dr|Drive|Lane|Loop|Blvd|Phase|Plot|Tasman)'
            r'[.,\s]+[\w\s,]*?(?:India|USA|UK|Canada|Germany|China|Japan)',
            '', t, flags=re.IGNORECASE,
        )
        # "Plot NNN-NNN, ..." style addresses
        t = re.sub(
            r'Plot\s+[\d\-]+[,\s]+[\w\s,]+?(?:India|USA|UK|Canada)',
            '', t, flags=re.IGNORECASE,
        )
        # Standalone city/state/country combos ("Bangalore, India" / "San Jose, USA")
        t = re.sub(
            r'\b\d+\s+\w+\s+\w+\.?,\s*[A-Z][a-z]+(?:,\s*[A-Z]{2})?\s*,?\s*(?:USA|India|UK|Canada)\b',
            '', t, flags=re.IGNORECASE,
        )
        # Phone numbers
        t = re.sub(r'\(?\+?\d{1,3}\)?\s*[-.]?\s*\d{3}[-.]?\s*\d{3}[-.]?\s*\d{4}', '', t)
        # Email addresses
        t = re.sub(r'\S+@\S+\.\S+', '', t)
        # Role title lines like "Associate Software Engineer - Project: ..." (keep project name but strip title boilerplate)
        t = re.sub(r'(?:Associate |Senior |Staff |Principal )?(?:Software |System )?Engineer\s*[-–]\s*Project:\s*', '', t, flags=re.IGNORECASE)
        # Clean up artefacts
        t = re.sub(r'\s{2,}', ' ', t).strip()
        t = re.sub(r'^[\s,;.•●-]+', '', t).strip()
        return t

    # ──────────────────────────────────────────────────────────
    # Resume ingestion
    # ──────────────────────────────────────────────────────────
    def clear_resume_vectors(self, user_id: str) -> int:
        """Remove this user's resume chunks from Chroma only (no disk file deletes). Returns chunk count removed."""
        uid = str(user_id).strip()
        results = self.resume_store.get(where={"user_id": uid}, include=["metadatas"])
        ids = results.get("ids", [])
        if ids:
            self.resume_store.delete(ids=ids)
        return len(ids)

    def _remove_prior_upload_files(self, user_id: str, keep_path: str) -> int:
        """Delete older uploads matching user_id_* but not the file we are ingesting now."""
        uid = str(user_id).strip()
        keep_abs = os.path.abspath(keep_path)
        removed = 0
        upload_dir = settings.upload_dir
        if not os.path.isdir(upload_dir):
            return 0
        pattern = os.path.join(upload_dir, f"{uid}_*")
        for path in glob.glob(pattern):
            if not os.path.isfile(path):
                continue
            if os.path.abspath(path) == keep_abs:
                continue
            try:
                os.remove(path)
                removed += 1
            except OSError as oe:
                logger.warning("Could not remove prior resume file %s: %s", path, oe)
        return removed

    async def process_resume(self, user_id: str, file_path: str) -> Dict[str, Any]:
        try:
            uid = str(user_id).strip()
            # Do not call delete_user_resume() here — it deletes all user_id_* files on disk, including the
            # file the upload handler just wrote before this runs.
            self.clear_resume_vectors(uid)
            self._remove_prior_upload_files(uid, keep_path=file_path)
            text = await self._extract_text(file_path)
            # Pre-segment at section/company boundaries so chunks don't cross job entries
            segments = self._segment_resume(text)
            meta = {"user_id": uid, "source": "resume",
                    "upload_date": datetime.now().isoformat(), "file_path": file_path}
            docs = [Document(page_content=seg, metadata=meta.copy()) for seg in segments]
            chunks = self.text_splitter.split_documents(docs)
            self.resume_store.add_documents(chunks)  # no .persist() needed

            extracted = await self._extract_resume_insights(text)
            return {"success": True, "chunks_processed": len(chunks), "extracted_info": extracted}
        except Exception as e:
            logger.error(f"process_resume failed: {e}")
            return {"success": False, "error": _friendly_resume_process_error(e)}

    async def _extract_text(self, file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join(p.extract_text() or "" for p in reader.pages)
        if ext in (".docx", ".doc") and HAS_DOCX:
            doc = python_docx.Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    async def _extract_resume_insights(self, text: str) -> Dict[str, Any]:
        system = "You are a resume analysis expert. Return ONLY valid JSON."
        user = f"""Analyse this resume and extract key interview-relevant information:

{text[:3000]}

Return ONLY:
{{
  "skills": ["skill1", "skill2"],
  "experiences": ["role at company", "role at company"],
  "achievements": ["achievement with metric"],
  "education": "degree and institution",
  "strengths": ["strength for interviews"]
}}"""
        try:
            raw = self.claude._chat(system, user, max_tokens=800, temperature=0.3)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except Exception:
            return {"skills": [], "experiences": [], "achievements": [], "education": "", "strengths": []}

    def _merged_resume_docs_for_user(self, user_id: str, resume_q: str, k: int = 6) -> List[Document]:
        """Combine vector similarity hits with a full scan so prompts always have rich resume text."""
        user_id = str(user_id).strip()
        filt = {"user_id": user_id}
        seen: Set[str] = set()
        out: List[Document] = []
        for d in self.resume_store.similarity_search(resume_q, k=k, filter=filt):
            body = (d.page_content or "").strip()
            if not body:
                continue
            key = body[:240]
            if key in seen:
                continue
            seen.add(key)
            out.append(d)
        got = self.resume_store.get(
            where=filt,
            limit=max(k * 6, 64),
            include=["documents", "metadatas"],
        )
        texts = got.get("documents") or []
        metas = got.get("metadatas") or []
        for i, t in enumerate(texts):
            body = (t or "").strip()
            if not body:
                continue
            key = body[:240]
            if key in seen:
                continue
            seen.add(key)
            meta = metas[i] if i < len(metas) and metas[i] else {}
            out.append(Document(page_content=body, metadata=meta))
            if len(out) >= k * 2:
                break
        return out[: max(k, 4)]

    @staticmethod
    def _resume_retrieval_query(resume_slot: int, question_type: str = "behavioral") -> str:
        """Vector search query tuned per session slot (Q1–Q5)."""
        slot = max(1, min(5, int(resume_slot or 1)))
        themes = {
            1: "leadership teamwork achievements impact metrics ownership",
            2: "challenges failure learning stakeholder communication ambiguity",
            3: "projects technical skills implementation tools technologies",
            4: "collaboration conflict resolution cross-functional influence",
            5: "growth goals impact scale results outcomes metrics",
        }
        return f"{themes[slot]} {question_type}"

    @staticmethod
    def _snippet_for_question(raw: str, max_chars: int = 520) -> str:
        """Short quote for extractive questions — word-aware trim so we don't end mid-word."""
        text = " ".join((raw or "").split())
        if len(text) <= max_chars:
            return text
        cut = text[: max_chars + 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        return cut.rstrip(".,;:") + "…"

    _EXTRACTIVE_TEMPLATES = (
        'Your resume states: "{snippet}" '
        'Walk me through one specific situation tied to that experience: what was the context, '
        'what did you personally do, and what was the outcome? Structure your answer using STAR.',

        'Based on your resume: "{snippet}" '
        'Describe a challenge or obstacle you faced in this area. How did you approach it, '
        'what actions did you take, and what were the measurable results? Use the STAR framework.',

        'Your background includes: "{snippet}" '
        'Tell me about a time you collaborated with others or influenced stakeholders '
        'related to this experience. What was the situation, your specific role, and the impact?',

        'From your resume: "{snippet}" '
        'Share an example where you took initiative or went beyond what was expected in this area. '
        'What motivated you, what steps did you take, and what did you achieve?',

        'Your experience shows: "{snippet}" '
        'Describe a time you had to learn something new or adapt quickly in this domain. '
        'What was the situation, how did you tackle the learning curve, and what was the result?',
    )

    @staticmethod
    def _extractive_resume_question(
        company: str,
        resume_docs: List[Document],
        resume_slot: int,
    ) -> str:
        """Deterministic question that varies template and chunk portion per slot — never generic."""
        slot_idx = max(0, min(int(resume_slot or 1) - 1, 4))
        # Cycle through available chunks so different slots use different chunks when possible
        chunk_idx = slot_idx % len(resume_docs)
        raw = (resume_docs[chunk_idx].page_content or "").replace("\n", " ").strip()
        # Clean addresses, dates, and noise from the raw chunk before building the question
        raw = ResumeRAGPipeline._clean_resume_snippet(raw)

        # Use different portions of the chunk for variety when the same chunk is reused across slots
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw) if len(s.strip()) > 10]
        if sentences and len(sentences) > 2:
            start = (slot_idx * max(1, len(sentences) // 5)) % len(sentences)
            portion = " ".join(sentences[start:start + max(2, len(sentences) // 3)])
            if len(portion) < 40:  # too short after slicing — use full text
                portion = raw
        else:
            portion = raw

        snippet = ResumeRAGPipeline._snippet_for_question(portion, max_chars=520)
        template = ResumeRAGPipeline._EXTRACTIVE_TEMPLATES[
            slot_idx % len(ResumeRAGPipeline._EXTRACTIVE_TEMPLATES)
        ]
        return (
            template.format(snippet=snippet)
            + f" (This is for a {company} behavioral interview; {company} is the interview target only, "
            "not your prior employer unless your resume says so.)"
        )

    # ──────────────────────────────────────────────────────────
    # Step 1: resume-only questions (vector-retrieved chunks; separate from general flow)
    # ──────────────────────────────────────────────────────────
    async def generate_resume_grounded_question(
        self,
        user_id: str,
        company: str,
        question_type: str = "behavioral",
        previous_questions: Optional[List[str]] = None,
        resume_slot: int = 1,
    ) -> Dict[str, Any]:
        """
        Exactly one behavioral question using ONLY embedding-retrieved resume chunks (Chroma vector
        index — same retrieval pattern as FAISS-style RAG). No company knowledge base, no combined
        multi-question prompts. If the model drifts generic, we fall back to an extractive question
        that quotes the resume (never a generic company-only question).
        """
        try:
            user_id = str(user_id).strip()
            prev = [p.strip() for p in (previous_questions or []) if p and p.strip()]
            resume_q = self._resume_retrieval_query(resume_slot, question_type)
            resume_docs = self._merged_resume_docs_for_user(user_id, resume_q, k=6)

            if not resume_docs:
                return {
                    "success": False,
                    "error": "no_resume_chunks",
                    "question": None,
                    "context_sources": {"resume": 0},
                }

            resume_blob = "\n".join((d.page_content or "").strip() for d in resume_docs)

            chunk_lines: List[str] = []
            for i, d in enumerate(resume_docs, start=1):
                body = (d.page_content or "").strip()
                if not body:
                    continue
                # Clean noise (addresses, dates) before sending to the LLM
                body = self._clean_resume_snippet(body)
                if not body:
                    continue
                chunk_lines.append(f"--- Resume chunk {i} (vector-retrieved) ---\n{body[:1200]}")
            resume_ctx = "\n\n".join(chunk_lines)

            avoid_block = ""
            if prev:
                avoid_block = (
                    "\n\nQuestions already used in this session (do NOT repeat or paraphrase closely):\n"
                    + "\n".join(f"- {p[:400]}" for p in prev)
                )

            system = (
                f"You write exactly ONE behavioral interview question for a candidate preparing for a {company} interview. "
                f"Treat {company} as the interview target only; do not imply the candidate previously worked at {company} "
                "unless the resume excerpts explicitly say so. You MUST use ONLY the resume excerpts in the user message. Do not invent facts."
            )
            user = f"""Use ONLY the resume context below. Generic behavioral questions are INVALID.

Your question MUST incorporate at least two substantive words or a short phrase that appear VERBATIM in the resume excerpts (e.g. a technology, employer, degree, product, or metric as written).

Resume context (sole source; vector-retrieved from their resume):
{resume_ctx}
{avoid_block}

MANDATORY:
- Tie the question to concrete details from the excerpts (roles, tools, companies, schools, outcomes).
- Do NOT ask a question that could apply equally to any candidate without reading this resume.
- Do NOT use only vague words like "leadership" or "teamwork" unless you also anchor to a specific detail from the text above.
- Treat the company name as the interview context only. Avoid phrasing that sounds like the candidate's prior example happened at that company unless the resume explicitly says so.

Return only the question text — no numbering, no title, no preamble."""

            retry_user = user + (
                "\n\nREMEDIATION: Your previous attempt would be rejected for being too generic. "
                "Rewrite: include a specific phrase copied from the excerpts above (put it in quotes in your question if needed)."
            )

            async def _run_llm(u: str) -> str:
                try:
                    q = await self.gemini.generate_personalized_resume_question(
                        system, u, max_output_tokens=448, temperature=0.7
                    )
                    t = (q or "").strip().strip('"').strip()
                except Exception as ge:
                    logger.warning("Gemini resume question failed: %s", ge)
                    t = ""
                if not t:
                    try:
                        t = self.claude._chat(system, u, max_tokens=512, temperature=0.65).strip().strip('"').strip()
                    except Exception as ce:
                        logger.warning("Claude fallback for resume question failed: %s", ce)
                return t

            text = await _run_llm(user)
            if text and not _question_is_grounded_in_resume(text, resume_blob):
                logger.info("Resume question failed grounding check; retrying with stricter prompt")
                text2 = await _run_llm(retry_user)
                text = text2 if text2 else text

            if not text or not _question_is_grounded_in_resume(text, resume_blob):
                text = self._extractive_resume_question(company, resume_docs, resume_slot)
                logger.info("Using extractive resume-grounded question (LLM output not grounded or empty)")

            return {
                "success": True,
                "question": text,
                "personalization_level": "high",
                "context_sources": {"resume": len(resume_docs)},
            }
        except Exception as e:
            logger.error(f"generate_resume_grounded_question failed: {e}")
            return {"success": False, "error": str(e), "question": None}

    def generate_resume_extractive_fallback(
        self,
        user_id: str,
        company: str,
        resume_slot: int = 1,
        question_type: str = "behavioral",
    ) -> Dict[str, Any]:
        """Last resort when the main pipeline errors but chunks may still exist."""
        uid = str(user_id).strip()
        resume_q = self._resume_retrieval_query(resume_slot, question_type)
        docs = self._merged_resume_docs_for_user(uid, resume_q, k=6)
        if not docs:
            return {"success": False, "question": None, "context_sources": {"resume": 0}}
        return {
            "success": True,
            "question": self._extractive_resume_question(company, docs, resume_slot),
            "context_sources": {"resume": len(docs)},
        }

    async def generate_personalized_question(
        self,
        user_id: str,
        company: str,
        question_type: str = "behavioral",
        previous_questions: Optional[List[str]] = None,
        resume_slot: int = 1,
    ) -> Dict[str, Any]:
        """Backward-compatible alias for `/api/resume/generate-personalized-question`."""
        return await self.generate_resume_grounded_question(
            user_id=user_id,
            company=company,
            question_type=question_type,
            previous_questions=previous_questions,
            resume_slot=resume_slot,
        )

    # ──────────────────────────────────────────────────────────
    # Stats / delete
    # ──────────────────────────────────────────────────────────
    _UPLOAD_NAME_RE = re.compile(
        r"^(.+)_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(pdf|docx|doc|txt)$",
        re.IGNORECASE,
    )

    def _latest_upload_path(self, user_id: str) -> Optional[str]:
        """Most recent resume file on disk for this user (upload naming: {user_id}_{uuid}.ext)."""
        uid = str(user_id).strip()
        upload_dir = settings.upload_dir
        if not os.path.isdir(upload_dir):
            return None
        pattern = os.path.join(upload_dir, f"{uid}_*")
        matches = [p for p in glob.glob(pattern) if os.path.isfile(p)]
        if not matches:
            return None
        return max(matches, key=os.path.getmtime)

    def list_indexed_user_ids(self) -> List[str]:
        """Distinct user_ids that have at least one resume chunk in Chroma."""
        try:
            results = self.resume_store.get(include=["metadatas"])
            seen: Set[str] = set()
            for meta in results.get("metadatas") or []:
                if not meta:
                    continue
                uid = str(meta.get("user_id") or "").strip()
                if uid:
                    seen.add(uid)
            return sorted(seen)
        except Exception as e:
            logger.warning("list_indexed_user_ids failed: %s", e)
            return []

    async def ensure_user_resume_indexed(self, user_id: str) -> Dict[str, Any]:
        """If a file exists on disk but Chroma has no chunks, re-process the upload."""
        uid = str(user_id).strip()
        stats = await self.get_user_resume_stats(uid)
        if stats.get("success") and (stats.get("chunk_count") or 0) > 0:
            return stats
        upload_path = self._latest_upload_path(uid)
        if not upload_path:
            return stats
        logger.info("Re-indexing resume from disk for user_id=%s path=%s", uid, upload_path)
        result = await self.process_resume(uid, upload_path)
        if result.get("success"):
            return await self.get_user_resume_stats(uid)
        return stats

    async def get_user_resume_stats(self, user_id: str) -> Dict[str, Any]:
        try:
            uid = str(user_id).strip()
            results = self.resume_store.get(where={"user_id": uid}, include=["documents"])
            docs = [d for d in (results.get("documents") or []) if d and str(d).strip()]
            upload_path = self._latest_upload_path(uid)
            upload_filename = os.path.basename(upload_path) if upload_path else None
            return {
                "success": True,
                "chunk_count": len(docs),
                "total_chars": sum(len(d) for d in docs),
                "upload_filename": upload_filename,
                "has_upload_file": bool(upload_path),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def delete_user_resume(self, user_id: str) -> Dict[str, Any]:
        """API 'Remove resume': clear Chroma vectors and all uploaded files for this user."""
        try:
            uid = str(user_id).strip()
            deleted_count = self.clear_resume_vectors(uid)
            files_removed = 0
            upload_dir = settings.upload_dir
            if os.path.isdir(upload_dir):
                pattern = os.path.join(upload_dir, f"{uid}_*")
                for path in glob.glob(pattern):
                    try:
                        if os.path.isfile(path):
                            os.remove(path)
                            files_removed += 1
                    except OSError as oe:
                        logger.warning("Could not remove resume file %s: %s", path, oe)
            return {
                "success": True,
                "deleted_count": deleted_count,
                "files_removed": files_removed,
                "message": f"Removed {deleted_count} resume chunk(s) for user."
                + (f" Deleted {files_removed} uploaded file(s)." if files_removed else ""),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


_pipeline: Optional["ResumeRAGPipeline"] = None


def get_resume_pipeline() -> "ResumeRAGPipeline":
    """Single shared pipeline so upload and /api/chat use the same Chroma client and index."""
    global _pipeline
    if _pipeline is None:
        _pipeline = ResumeRAGPipeline()
    return _pipeline
