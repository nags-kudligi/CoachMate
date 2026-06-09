import React, { memo } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

type FeedbackPanelProps = {
  markdown: string;
  score?: number;
  className?: string;
};

const FeedbackPanel: React.FC<FeedbackPanelProps> = ({ markdown, score, className = '' }) => {
  if (!markdown.trim()) return null;

  return (
    <article className={`coach-feedback ${className}`.trim()} aria-label="Answer feedback">
      {score !== undefined && score > 0 && (
        <div className="coach-feedback-score-pill" aria-label={`Overall score ${score.toFixed(1)} out of 10`}>
          {score.toFixed(1)}
          <span>/10</span>
        </div>
      )}
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{markdown}</ReactMarkdown>
    </article>
  );
};

export default memo(FeedbackPanel);
