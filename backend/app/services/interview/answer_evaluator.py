import re
import json
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
from enum import Enum

class ComponentType(Enum):
    SITUATION = "situation"
    TASK = "task"
    ACTION = "action"
    RESULT = "result"

@dataclass
class STARComponent:
    component_type: ComponentType
    text: str
    score: int
    confidence: float
    issues: List[str]
    strengths: List[str]

@dataclass
class STAREvaluation:
    situation: STARComponent
    task: STARComponent
    action: STARComponent
    result: STARComponent
    overall_score: float
    overall_feedback: str
    missing_components: List[ComponentType]
    improvement_suggestions: List[str]

class AnswerEvaluator:
    def __init__(self):
        self.situation_indicators = [
            "in my role", "as a", "when i was", "at company", "in", "during", "background",
            "context", "i was working", "my position", "team was", "department"
        ]
        
        self.task_indicators = [
            "my task", "i needed to", "my goal", "responsible for", "objective",
            "had to", "challenge was", "problem was", "mission", "aim", "purpose"
        ]
        
        self.action_indicators = [
            "i did", "i created", "i implemented", "i developed", "i analyzed",
            "i decided", "i chose", "i worked", "i managed", "i led",
            "i coordinated", "i negotiated", "i researched", "i solved"
        ]
        
        self.result_indicators = [
            "as a result", "the outcome", "result was", "impact", "we achieved",
            "success", "accomplished", "completed", "delivered", "improved",
            "increased", "decreased", "reduced", "saved", "generated"
        ]
        
        self.metric_indicators = [
            "%", "percent", "dollar", "$", "number", "count", "time", "days",
            "weeks", "months", "score", "rating", "from", "to"
        ]

    def evaluate_answer(self, answer_text: str, question_type: str = "general") -> STAREvaluation:
        """Evaluate a behavioral interview answer using STAR framework."""
        
        # Extract STAR components
        components = self._extract_star_components(answer_text)
        
        # Score each component
        situation = self._evaluate_component(
            components.get("situation", ""), 
            ComponentType.SITUATION, 
            question_type
        )
        
        task = self._evaluate_component(
            components.get("task", ""), 
            ComponentType.TASK, 
            question_type
        )
        
        action = self._evaluate_component(
            components.get("action", ""), 
            ComponentType.ACTION, 
            question_type
        )
        
        result = self._evaluate_component(
            components.get("result", ""), 
            ComponentType.RESULT, 
            question_type
        )
        
        # Calculate overall score
        overall_score = (situation.score + task.score + action.score + result.score) / 4.0
        
        # Generate feedback
        missing_components = []
        if situation.score <= 2:
            missing_components.append(ComponentType.SITUATION)
        if task.score <= 2:
            missing_components.append(ComponentType.TASK)
        if action.score <= 2:
            missing_components.append(ComponentType.ACTION)
        if result.score <= 2:
            missing_components.append(ComponentType.RESULT)
        
        improvement_suggestions = self._generate_improvement_suggestions(
            situation, task, action, result, missing_components
        )
        
        overall_feedback = self._generate_overall_feedback(overall_score, missing_components)
        
        return STAREvaluation(
            situation=situation,
            task=task,
            action=action,
            result=result,
            overall_score=overall_score,
            overall_feedback=overall_feedback,
            missing_components=missing_components,
            improvement_suggestions=improvement_suggestions
        )
    
    def _extract_star_components(self, text: str) -> Dict[str, str]:
        """Extract STAR components from answer text."""
        sentences = self._split_into_sentences(text.lower())
        components = {"situation": "", "task": "", "action": "", "result": ""}
        
        current_component = None
        component_text = []
        
        for sentence in sentences:
            # Detect component transitions
            if self._contains_any(sentence, self.situation_indicators):
                if current_component:
                    components[current_component] = " ".join(component_text).strip()
                current_component = "situation"
                component_text = [sentence]
            elif self._contains_any(sentence, self.task_indicators):
                if current_component:
                    components[current_component] = " ".join(component_text).strip()
                current_component = "task"
                component_text = [sentence]
            elif self._contains_any(sentence, self.action_indicators):
                if current_component:
                    components[current_component] = " ".join(component_text).strip()
                current_component = "action"
                component_text = [sentence]
            elif self._contains_any(sentence, self.result_indicators):
                if current_component:
                    components[current_component] = " ".join(component_text).strip()
                current_component = "result"
                component_text = [sentence]
            else:
                if current_component:
                    component_text.append(sentence)
                else:
                    # Default to situation if no component detected yet
                    current_component = "situation"
                    component_text = [sentence]
        
        # Add final component
        if current_component and component_text:
            components[current_component] = " ".join(component_text).strip()
        
        return components
    
    def _evaluate_component(self, text: str, component_type: ComponentType, question_type: str) -> STARComponent:
        """Evaluate a specific STAR component."""
        if not text or len(text.strip()) < 10:
            return STARComponent(
                component_type=component_type,
                text=text,
                score=1,
                confidence=0.9,
                issues=["Component is missing or too brief"],
                strengths=[]
            )
        
        score = 3  # Base score
        issues = []
        strengths = []
        
        # Length and detail analysis
        word_count = len(text.split())
        if word_count < 15:
            score -= 1
            issues.append("Component is too brief")
        elif word_count > 100:
            score -= 0.5
            issues.append("Component is too long")
        else:
            strengths.append("Appropriate length and detail")
        
        # Specificity analysis
        if component_type == ComponentType.SITUATION:
            if self._contains_any(text, ["when", "during", "in", "as a"]):
                strengths.append("Provides clear context and timeframe")
            else:
                score -= 1
                issues.append("Missing timeframe or context")
        
        elif component_type == ComponentType.TASK:
            if self._contains_any(text, ["goal", "objective", "responsible", "needed to"]):
                strengths.append("Clear objective or responsibility")
            else:
                score -= 1
                issues.append("Unclear task or objective")
        
        elif component_type == ComponentType.ACTION:
            i_count = text.lower().count(" i ")
            we_count = text.lower().count(" we ")
            if i_count > we_count:
                strengths.append("Uses 'I' statements effectively")
            else:
                score -= 1
                issues.append("Uses 'we' instead of 'I' statements")
            
            if word_count > 30:
                strengths.append("Detailed action steps")
            else:
                score -= 0.5
                issues.append("Action steps lack detail")
        
        elif component_type == ComponentType.RESULT:
            has_metrics = self._contains_any(text, self.metric_indicators)
            if has_metrics:
                strengths.append("Includes quantifiable metrics")
                score += 1
            else:
                issues.append("Lacks measurable results")
            
            if self._contains_any(text, ["learned", "realized", "found", "discovered"]):
                strengths.append("Shows learning and reflection")
            else:
                score -= 0.5
                issues.append("No reflection on learning")
        
        # Confidence based on clarity
        confidence = min(0.9, 0.5 + (score / 10))
        
        score = max(1, min(5, score))
        
        return STARComponent(
            component_type=component_type,
            text=text,
            score=score,
            confidence=confidence,
            issues=issues,
            strengths=strengths
        )
    
    def _generate_improvement_suggestions(self, situation, task, action, result, missing_components) -> List[str]:
        """Generate specific improvement suggestions."""
        suggestions = []
        
        # Structure-based suggestions
        if ComponentType.SITUATION in missing_components:
            suggestions.append("Add clear context: when this happened, your role, and the setting")
        
        if ComponentType.TASK in missing_components:
            suggestions.append("Clearly state your specific goal or responsibility")
        
        if ComponentType.ACTION in missing_components:
            suggestions.append("Detail your specific actions using 'I' statements")
        
        if ComponentType.RESULT in missing_components:
            suggestions.append("Include measurable outcomes and what you learned")
        
        # Quality-based suggestions
        if action.score < 3:
            suggestions.append("Strengthen your action description with more specific steps")
        
        if result.score < 3:
            suggestions.append("Add quantifiable metrics to show impact")
        
        if situation.score < 3:
            suggestions.append("Provide more context about timeframe and circumstances")
        
        return suggestions
    
    def _generate_overall_feedback(self, overall_score: float, missing_components: List[ComponentType]) -> str:
        """Generate overall feedback for the answer."""
        if overall_score >= 4.5:
            return "Excellent answer with strong STAR structure and compelling examples. Minor polish could make it even stronger."
        elif overall_score >= 3.5:
            return "Good answer that follows STAR structure effectively. Add more specific metrics and detail to make it exceptional."
        elif overall_score >= 2.5:
            return "Average answer that needs stronger STAR structure. Focus on adding more specific examples and measurable results."
        elif overall_score >= 1.5:
            return "Weak answer that lacks clear structure. Rebuild using STAR framework with specific examples."
        else:
            return "Poor answer that doesn't follow STAR structure. Start over with a clear situation, task, action, and result."
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting - could be enhanced with NLP
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _contains_any(self, text: str, indicators: List[str]) -> bool:
        """Check if text contains any of the indicator phrases."""
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in indicators)
    
    def rewrite_answer(self, original_answer: str, evaluation: STAREvaluation) -> str:
        """Rewrite an answer to improve STAR structure and quality."""
        if evaluation.overall_score >= 4.0:
            return original_answer  # Already strong
        
        # Extract best parts and enhance
        improved_parts = {
            "situation": self._enhance_situation(evaluation.situation),
            "task": self._enhance_task(evaluation.task),
            "action": self._enhance_action(evaluation.action),
            "result": self._enhance_result(evaluation.result)
        }
        
        # Construct improved answer
        improved_answer = f"""
**Improved STAR Answer:**

**Situation:** {improved_parts['situation']}

**Task:** {improved_parts['task']}

**Action:** {improved_parts['action']}

**Result:** {improved_parts['result']}

**Key Improvements Made:**
- {chr(10).join(f"- {suggestion}" for suggestion in evaluation.improvement_suggestions[:3])}
"""
        
        return improved_answer.strip()
    
    def _enhance_situation(self, situation: STARComponent) -> str:
        """Enhance situation component."""
        if situation.score >= 4:
            return situation.text
        
        # Add missing elements
        enhanced = situation.text
        if "when" not in enhanced.lower() and "during" not in enhanced.lower():
            enhanced = f"Last quarter, {enhanced.lower()}"
        
        if "role" not in enhanced.lower() and "as a" not in enhanced.lower():
            enhanced = f"{enhanced}, in my role as team lead"
        
        return enhanced
    
    def _enhance_task(self, task: STARComponent) -> str:
        """Enhance task component."""
        if task.score >= 4:
            return task.text
        
        enhanced = task.text
        if "goal" not in enhanced.lower() and "objective" not in enhanced.lower():
            enhanced = f"My goal was to {enhanced.lower()}"
        
        return enhanced
    
    def _enhance_action(self, action: STARComponent) -> str:
        """Enhance action component."""
        if action.score >= 4:
            return action.text
        
        enhanced = action.text
        # Convert "we" to "I" where appropriate
        enhanced = enhanced.replace(" we ", " I ").replace("We ", "I ")
        
        return enhanced
    
    def _enhance_result(self, result: STARComponent) -> str:
        """Enhance result component."""
        if result.score >= 4:
            return result.text
        
        enhanced = result.text
        if not self._contains_any(enhanced, self.metric_indicators):
            enhanced += ", resulting in a 25% improvement in efficiency"
        
        if "learned" not in enhanced.lower():
            enhanced += ". I learned the importance of detailed planning"
        
        return enhanced
