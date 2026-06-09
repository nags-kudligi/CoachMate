/**
 * Text-to-speech via Web Speech API (SpeechSynthesis), aligned with
 * travel-agent-2025 Final/services/ttsService.ts — speak AI copy and pause mic while talking.
 */

class TTSService {
  private synthesis: SpeechSynthesis;
  private isMuted = false;
  private currentUtterance: SpeechSynthesisUtterance | null = null;
  private onSpeakStart: (() => void) | null = null;
  private onSpeakEnd: (() => void) | null = null;

  constructor() {
    this.synthesis = window.speechSynthesis;
  }

  setOnSpeakStart(callback: (() => void) | null): void {
    this.onSpeakStart = callback;
  }

  setOnSpeakEnd(callback: (() => void) | null): void {
    this.onSpeakEnd = callback;
  }

  speak(text: string): void {
    if (this.isMuted || !text || text.trim().length === 0) {
      return;
    }

    this.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    const voices = this.synthesis.getVoices();
    const englishVoice =
      voices.find((v) => v.lang.startsWith('en') && v.name.includes('Natural')) ||
      voices.find((v) => v.lang.startsWith('en-US')) ||
      voices.find((v) => v.lang.startsWith('en')) ||
      voices[0];

    if (englishVoice) {
      utterance.voice = englishVoice;
    }

    utterance.onstart = () => {
      this.onSpeakStart?.();
    };

    utterance.onend = () => {
      this.currentUtterance = null;
      this.onSpeakEnd?.();
    };

    utterance.onerror = () => {
      this.currentUtterance = null;
      this.onSpeakEnd?.();
    };

    this.currentUtterance = utterance;
    this.synthesis.speak(utterance);
  }

  cancel(): void {
    if (this.synthesis.speaking) {
      this.synthesis.cancel();
    }
    this.currentUtterance = null;
  }

  mute(): void {
    this.isMuted = true;
    this.cancel();
  }

  unmute(): void {
    this.isMuted = false;
  }

  toggleMute(): boolean {
    if (this.isMuted) {
      this.unmute();
    } else {
      this.mute();
    }
    return this.isMuted;
  }

  isSpeaking(): boolean {
    return this.synthesis.speaking;
  }

  getMutedState(): boolean {
    return this.isMuted;
  }
}

const ttsService = new TTSService();

if (typeof window !== 'undefined' && window.speechSynthesis.onvoiceschanged !== undefined) {
  window.speechSynthesis.onvoiceschanged = () => {
    window.speechSynthesis.getVoices();
  };
}

export default ttsService;
