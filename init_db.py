from pymongo import MongoClient
import json

client = MongoClient('mongodb://localhost:27017/')
db = client['ai_interview_db']

# Sample HR questions
hr_questions = [
    {
        "type": "hr",
        "job_role": "general",
        "text": "Tell me about yourself and your career journey.",
        "difficulty": "easy"
    },
    {
        "type": "hr",
        "job_role": "general",
        "text": "What are your greatest strengths and weaknesses?",
        "difficulty": "medium"
    },
    {
        "type": "hr",
        "job_role": "general",
        "text": "Why do you want to work for our company?",
        "difficulty": "medium"
    },
    {
        "type": "hr",
        "job_role": "general",
        "text": "Describe a challenging situation at work and how you handled it.",
        "difficulty": "hard"
    }
]

# Sample aptitude questions
aptitude_questions = [
    {
        "type": "aptitude",
        "text": "If a train travels at 60 km/h for 2 hours, how far does it travel?",
        "options": ["100 km", "120 km", "140 km", "160 km"],
        "correct_answer": "120 km",
        "difficulty": "easy"
    },
    {
        "type": "aptitude",
        "text": "What is 25% of 200?",
        "options": ["25", "50", "75", "100"],
        "correct_answer": "50",
        "difficulty": "easy"
    }
]

# Sample technical questions
technical_questions = [
    {
        "type": "technical",
        "domain": "software_engineer",
        "text": "Explain the difference between abstract class and interface in OOP.",
        "difficulty": "medium"
    },
    {
        "type": "technical",
        "domain": "data_scientist",
        "text": "What is the difference between supervised and unsupervised learning?",
        "difficulty": "easy"
    }
]

# Insert questions
db.questions.insert_many(hr_questions + aptitude_questions + technical_questions)

print("Database initialized with sample questions!")