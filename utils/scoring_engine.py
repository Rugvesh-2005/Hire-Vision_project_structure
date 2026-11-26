import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import re

class ScoringEngine:
    def __init__(self):
        # Define scoring weights
        self.weights = {
            'introduction': {
                'clarity': 0.25,
                'confidence': 0.25,
                'content': 0.30,
                'engagement': 0.20
            },
            'hr': {
                'relevance': 0.35,
                'clarity': 0.25,
                'confidence': 0.20,
                'completeness': 0.20
            },
            'aptitude': {
                'accuracy': 0.70,
                'speed': 0.30
            },
            'technical': {
                'correctness': 0.40,
                'depth': 0.30,
                'clarity': 0.20,
                'relevance': 0.10
            }
        }
        
        # Keywords for different aspects
        self.confidence_keywords = [
            'confident', 'certain', 'sure', 'definitely', 'absolutely',
            'believe', 'think', 'know', 'understand'
        ]
        
        self.clarity_keywords = [
            'clearly', 'specifically', 'precisely', 'in detail',
            'to summarize', 'in other words'
        ]
        
    def score_introduction(self, transcript, audio_features):
        """Score introduction round"""
        scores = {}
        
        # Content analysis
        content_score = self._analyze_introduction_content(transcript)
        scores['content'] = content_score
        
        # Clarity from audio features
        if 'clarity' in audio_features:
            scores['clarity'] = audio_features['clarity'] * 100
        
        # Confidence from audio
        if 'confidence' in audio_features:
            scores['confidence'] = audio_features['confidence'] * 100
        
        # Engagement score (based on speech variation)
        if 'energy_std' in audio_features:
            energy_variation = min(audio_features['energy_std'] * 10, 1)
            scores['engagement'] = energy_variation * 100
        
        # Calculate overall score
        overall_score = 0
        for aspect, weight in self.weights['introduction'].items():
            if aspect in scores:
                overall_score += scores[aspect] * weight
        
        # Generate feedback
        feedback = self._generate_introduction_feedback(scores, transcript)
        
        return {
            'overall_score': float(overall_score),
            'component_scores': scores,
            'feedback': feedback
        }
    
    def score_hr_answer(self, question_text, answer_text, audio_features):
        """Score HR round answer"""
        scores = {}
        
        # Relevance to question
        relevance_score = self._calculate_relevance(question_text, answer_text)
        scores['relevance'] = relevance_score
        
        # Answer completeness
        completeness_score = self._calculate_completeness(answer_text)
        scores['completeness'] = completeness_score
        
        # Clarity from audio
        if 'clarity' in audio_features:
            scores['clarity'] = audio_features['clarity'] * 100
        
        # Confidence from audio
        if 'confidence' in audio_features:
            scores['confidence'] = audio_features['confidence'] * 100
        
        # Grammar and structure
        grammar_score = self._check_grammar(answer_text)
        scores['grammar'] = grammar_score
        
        # Calculate overall score
        overall_score = 0
        for aspect, weight in self.weights['hr'].items():
            if aspect in scores:
                overall_score += scores[aspect] * weight
        
        # Generate feedback
        feedback = self._generate_hr_feedback(scores, answer_text)
        
        return {
            'overall_score': float(overall_score),
            'component_scores': scores,
            'feedback': feedback
        }
    
    def calculate_technical_score(self, round_results):
        """Calculate technical round score"""
        if not round_results:
            return 0
        
        scores = []
        for result in round_results:
            if 'score' in result:
                scores.append(result['score'])
        
        return float(np.mean(scores)) if scores else 0
    
    def score_resume(self, resume_data, job_role):
        """Score resume based on job role"""
        score = 50  # Base score
        
        # Skill matching
        if 'skills' in resume_data and job_role:
            required_skills = self._get_required_skills(job_role)
            candidate_skills = resume_data['skills']
            
            matching_skills = set(required_skills) & set(candidate_skills)
            match_percentage = len(matching_skills) / len(required_skills) if required_skills else 0
            
            score += match_percentage * 30
        
        # Experience relevance
        if 'experience' in resume_data:
            experience_years = sum(exp.get('duration', 0) for exp in resume_data['experience'])
            experience_score = min(experience_years * 5, 20)  # Max 20 points
            score += experience_score
        
        # Education level
        if 'education' in resume_data and resume_data['education']:
            score += 10
        
        return min(score, 100)
    
    def _analyze_introduction_content(self, transcript):
        """Analyze introduction content quality"""
        words = transcript.lower().split()
        
        # Check for key components
        components = {
            'name_mentioned': any(word in ['name', 'called', 'am'] for word in words),
            'background_mentioned': any(word in ['background', 'study', 'graduate'] for word in words),
            'experience_mentioned': any(word in ['experience', 'worked', 'job'] for word in words),
            'interest_mentioned': any(word in ['interest', 'passionate', 'excited'] for word in words),
            'goal_mentioned': any(word in ['goal', 'objective', 'aspire'] for word in words)
        }
        
        # Score based on components present
        component_score = sum(components.values()) / len(components) * 100
        
        # Check structure
        sentence_count = len(re.split(r'[.!?]+', transcript))
        structure_score = min(sentence_count * 10, 50)  # Max 50 for 5+ sentences
        
        total_score = (component_score * 0.7) + (structure_score * 0.3)
        
        return float(total_score)
    
    def _calculate_relevance(self, question, answer):
        """Calculate relevance between question and answer"""
        # Simple keyword matching (in production, use embeddings)
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        
        common_words = question_words & answer_words
        relevance = len(common_words) / len(question_words) if question_words else 0
        
        return min(relevance * 100, 100)
    
    def _calculate_completeness(self, answer):
        """Calculate answer completeness"""
        # Based on answer length and structure
        word_count = len(answer.split())
        
        if word_count < 10:
            return 30
        elif word_count < 30:
            return 60
        elif word_count < 100:
            return 85
        else:
            return 95
    
    def _check_grammar(self, text):
        """Simple grammar check"""
        # Count sentence structures
        sentences = re.split(r'[.!?]+', text)
        valid_sentences = sum(1 for s in sentences if len(s.split()) >= 3)
        
        grammar_score = (valid_sentences / len(sentences)) * 100 if sentences else 0
        
        return float(grammar_score)
    
    def _get_required_skills(self, job_role):
        """Get required skills for job role"""
        skill_map = {
            'software_engineer': ['python', 'java', 'javascript', 'sql', 'git', 'oop'],
            'data_scientist': ['python', 'machine learning', 'statistics', 'sql', 'pandas', 'numpy'],
            'web_developer': ['javascript', 'html', 'css', 'react', 'node.js', 'api'],
            'ai_engineer': ['python', 'tensorflow', 'pytorch', 'nlp', 'computer vision', 'ml']
        }
        
        return skill_map.get(job_role.lower().replace(' ', '_'), [])
    
    def _generate_introduction_feedback(self, scores, transcript):
        """Generate feedback for introduction"""
        feedback = []
        
        if scores.get('content', 0) < 70:
            feedback.append("Try to include more details about your background, experience, and goals.")
        
        if scores.get('clarity', 0) < 60:
            feedback.append("Speak more clearly and at a moderate pace.")
        
        if scores.get('confidence', 0) < 60:
            feedback.append("Try to speak with more confidence and avoid filler words.")
        
        if scores.get('engagement', 0) < 50:
            feedback.append("Vary your tone and energy to sound more engaging.")
        
        if not feedback:
            feedback.append("Good introduction! Clear, confident, and comprehensive.")
        
        return " ".join(feedback)
    
    def _generate_hr_feedback(self, scores, answer):
        """Generate feedback for HR answer"""
        feedback = []
        
        if scores.get('relevance', 0) < 70:
            feedback.append("Make sure your answer directly addresses the question.")
        
        if scores.get('completeness', 0) < 60:
            feedback.append("Provide more complete answers with specific examples.")
        
        if scores.get('clarity', 0) < 60:
            feedback.append("Organize your thoughts better before speaking.")
        
        if scores.get('confidence', 0) < 60:
            feedback.append("Speak with more conviction and certainty.")
        
        if scores.get('grammar', 0) < 70:
            feedback.append("Work on sentence structure and grammar.")
        
        if not feedback:
            feedback.append("Well-articulated answer with good structure and relevance.")
        
        return " ".join(feedback)