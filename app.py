import os
import json
import time
import threading
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_socketio import SocketIO, emit, join_room, leave_room
from flask_cors import CORS
from pymongo import MongoClient
from bson import ObjectId
import numpy as np
import base64

# Try to import Flask-Login components
try:
    from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
    flask_login_available = True
except ImportError as e:
    print(f"Warning: Flask-Login import error: {e}")
    print("Creating dummy login system for testing...")
    flask_login_available = False
    
    # Create dummy login system
    class LoginManager:
        def __init__(self):
            self.login_view = None
        def init_app(self, app):
            pass
        def user_loader(self, func):
            pass
    
    class UserMixin:
        pass
    
    def login_user(user):
        pass
    
    def login_required(func):
        return func
    
    def logout_user():
        pass
    
    class current_user:
        id = "test_user"
        email = "test@example.com"
        role = "candidate"
        name = "Test User"

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'ai-interview-system-secret-key-2024'
app.config['SESSION_TYPE'] = 'filesystem'
CORS(app)

# Initialize SocketIO without eventlet
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# MongoDB setup or in-memory storage
try:
    client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=5000)
    client.server_info()
    db = client['ai_interview_db']
    users_collection = db['users']
    interviews_collection = db['interviews']
    questions_collection = db['questions']
    results_collection = db['results']
    reports_collection = db['reports']
    notifications_collection = db['notifications']
    print("✓ MongoDB connected successfully")
except Exception as e:
    print(f"✗ MongoDB connection failed: {e}")
    print("Using in-memory storage for testing...")
    
    # Create in-memory collections
    class InMemoryCollection:
        def __init__(self):
            self.data = []
            self._id_counter = 1
        
        def find_one(self, query=None):
            if query is None:
                return self.data[0] if self.data else None
            
            for item in self.data:
                match = True
                for key, value in query.items():
                    if key == '_id':
                        if str(item.get(key)) != str(value):
                            match = False
                            break
                    elif item.get(key) != value:
                        match = False
                        break
                if match:
                    return item
            return None
        
        def find(self, query=None):
            if query is None:
                return self.data
            result = []
            for item in self.data:
                match = True
                for key, value in query.items():
                    if key == '_id' and isinstance(value, ObjectId):
                        if str(item.get(key)) != str(value):
                            match = False
                            break
                    elif item.get(key) != value:
                        match = False
                        break
                if match:
                    result.append(item)
            return result
        
        def insert_one(self, document):
            document['_id'] = self._id_counter
            self._id_counter += 1
            document['created_at'] = datetime.utcnow()
            self.data.append(document)
            return type('obj', (object,), {'inserted_id': document['_id']})()
        
        def update_one(self, query, update):
            item = self.find_one(query)
            if item:
                if '$set' in update:
                    for key, value in update['$set'].items():
                        item[key] = value
                elif '$push' in update:
                    for key, value in update['$push'].items():
                        if key not in item:
                            item[key] = []
                        item[key].append(value)
            return type('obj', (object,), {'matched_count': 1 if item else 0})()
        
        def count_documents(self, query=None):
            return len(self.find(query))
    
    users_collection = InMemoryCollection()
    interviews_collection = InMemoryCollection()
    questions_collection = InMemoryCollection()
    results_collection = InMemoryCollection()
    reports_collection = InMemoryCollection()
    notifications_collection = InMemoryCollection()

# Flask-Login setup
if flask_login_available:
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = 'login'
else:
    login_manager = LoginManager()

# Dummy ML Models
class DummyProcessor:
    def extract_features(self, *args, **kwargs): 
        return {'confidence': 0.75, 'clarity': 0.8, 'pace': 150}
    def predict_confidence(self, *args, **kwargs): 
        return 0.75
    def extract_features_from_file(self, *args, **kwargs): 
        return {'confidence': 0.75, 'clarity': 0.8, 'pace': 150, 'filler_words': 2}
    def analyze_frame(self, frame):
        return {
            'face_visible': True,
            'eye_contact': 0.7,
            'head_movement': 0.3,
            'posture': 0.8,
            'emotion': 'neutral',
            'emotion_confidence': 0.85
        }
    def parse_resume(self, filepath):
        return {
            'skills': ['Python', 'Java', 'SQL', 'Machine Learning'],
            'experience': [
                {'company': 'Tech Corp', 'duration': 2, 'text': 'Software Engineer'},
                {'company': 'Data Inc', 'duration': 1, 'text': 'Data Analyst'}
            ],
            'education': [
                {'degree': 'B.Tech Computer Science', 'institution': 'University of Tech'},
                {'degree': 'M.Tech AI', 'institution': 'Institute of Science'}
            ],
            'projects': [
                {'description': 'AI Interview System - Full stack development'},
                {'description': 'E-commerce Platform - Backend development'}
            ],
            'contact': {'email': 'candidate@example.com'},
            'summary': 'Experienced software developer with AI background'
        }
    def parse_resume_text(self, text):
        return {
            'skills': ['Python', 'JavaScript', 'React'],
            'experience': [{'company': 'Sample Corp', 'text': 'Developer'}],
            'education': [{'degree': 'B.Sc', 'institution': 'Sample University'}]
        }
    def score_introduction(self, transcript, audio_features):
        return {
            'overall_score': 85.5,
            'component_scores': {'content': 80, 'clarity': 90, 'confidence': 85, 'engagement': 87},
            'feedback': 'Good introduction with clear speech and confident delivery.'
        }
    def score_hr_answer(self, question_text, answer_text, audio_features):
        return {
            'overall_score': 82.0,
            'component_scores': {'relevance': 85, 'clarity': 80, 'confidence': 78, 'completeness': 85},
            'feedback': 'Relevant answer with good structure.'
        }
    def calculate_technical_score(self, round_results):
        scores = [r.get('score', 0) for r in round_results if 'score' in r]
        return np.mean(scores) if scores else 75
    def score_resume(self, resume_data, job_role):
        return 80.0

audio_processor = video_processor = resume_parser = scoring_engine = DummyProcessor()

# Dummy Whisper model
class DummyWhisper:
    def transcribe(self, audio_path, *args, **kwargs):
        if "introduction" in audio_path:
            return {'text': 'Hello, my name is John Doe. I am a software engineer with 5 years of experience.'}
        elif "hr" in audio_path:
            return {'text': 'I believe I am a good fit for this position because of my strong technical skills.'}
        else:
            return {'text': 'This is a sample transcription of the audio answer.'}

whisper_model = DummyWhisper()

# User class
class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data.get('_id', '1'))
        self.email = user_data.get('email', '')
        self.role = user_data.get('role', 'candidate')
        self.name = user_data.get('name', '')

if flask_login_available:
    @login_manager.user_loader
    def load_user(user_id):
        try:
            user_data = users_collection.find_one({'_id': ObjectId(user_id)})
        except:
            user_data = users_collection.find_one({'_id': user_id})
        
        if user_data:
            return User(user_data)
        return None
else:
    def load_user(user_id):
        user_data = users_collection.find_one({'_id': user_id})
        if user_data:
            return User(user_data)
        default_user = {
            '_id': '1',
            'email': 'test@example.com',
            'role': 'candidate',
            'name': 'Test User'
        }
        return User(default_user)

# ==================== ROUTES ====================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        try:
            data = request.json if request.is_json else request.form

            email = data.get('email')
            password = data.get('password')
            role = data.get('role')
            name = data.get('name')

            if not all([email, password, role, name]):
                return jsonify({'error': 'All fields are required'}), 400

            if users_collection.find_one({'email': email}):
                return jsonify({'error': 'User already exists'}), 400

            user_data = {
                'email': email,
                'password': password,
                'role': role,
                'name': name,
                'created_at': datetime.utcnow(),
                'last_interview_check': datetime.utcnow()
            }

            users_collection.insert_one(user_data)

            # ❌ REMOVE AUTO LOGIN
            # login_user(user)  <-- DELETE THIS

            # ✅ ALWAYS GO TO LOGIN PAGE
            return jsonify({
                'success': True,
                'message': 'Registration successful. Please login.',
                'redirect': '/login'
            }), 201

        except Exception as e:
            return jsonify({'error': f'Registration failed: {str(e)}'}), 500

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.json if request.is_json else request.form

        email = data.get('email')
        password = data.get('password')

        user_data = users_collection.find_one({
            'email': email,
            'password': password
        })

        if not user_data:
            return jsonify({'error': 'Invalid email or password'}), 401

        user = User(user_data)

        # ✅ LOGIN USER
        login_user(user)

        # ✅ ROLE-BASED REDIRECT (THIS IS THE KEY)
        if user.role == 'hr':
            redirect_url = '/hr_dashboard'
        else:
            redirect_url = '/candidate_dashboard'

        return jsonify({
            'success': True,
            'redirect': redirect_url
        })

    return render_template('login.html')

# ==================== HR ROUTES ====================

@app.route('/hr_dashboard')
@login_required
def hr_dashboard():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Get HR's info from database
    hr_id = user.id
    
    # Get scheduled interviews
    scheduled_interviews = list(interviews_collection.find({
        'hr_id': hr_id,
        'status': 'scheduled'
    }))
    
    # Get completed interviews
    completed_interviews = list(interviews_collection.find({
        'hr_id': hr_id,
        'status': 'completed'
    }))
    
    # Get pending interviews
    pending_interviews = list(interviews_collection.find({
        'hr_id': hr_id,
        'status': 'pending'
    }))
    
    # Get upcoming interviews (scheduled for next 7 days)
    next_week = datetime.utcnow() + timedelta(days=7)
    upcoming_interviews = list(interviews_collection.find({
        'hr_id': hr_id,
        'status': 'scheduled',
        'scheduled_time': {'$gte': datetime.utcnow(), '$lte': next_week}
    }))
    
    # Calculate statistics
    total_interviews = len(scheduled_interviews) + len(completed_interviews) + len(pending_interviews)
    active_candidates = len(set([i.get('candidate_id') for i in interviews_collection.find({'hr_id': hr_id})]))
    
    return render_template('hr_dashboard.html',
                         user=user,
                         scheduled_interviews=scheduled_interviews,
                         completed_interviews=completed_interviews,
                         pending_interviews=pending_interviews,
                         upcoming_interviews=upcoming_interviews,
                         total_interviews=total_interviews,
                         active_candidates=active_candidates)

@app.route('/hr/interviews')
@login_required
def hr_interviews():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    interviews = list(interviews_collection.find({'hr_id': user.id}))
    return render_template('hr_interviews.html', interviews=interviews, user=user)

@app.route('/hr/questions')
@login_required
def hr_questions():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    questions = list(questions_collection.find({}))
    return render_template('hr_questions.html', questions=questions, user=user)

@app.route('/hr/candidates')
@login_required
def hr_candidates():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Get all candidates
    candidates = list(users_collection.find({'role': 'candidate'}))
    
    return render_template('hr_candidates.html', candidates=candidates, user=user)

@app.route('/hr/analytics')
@login_required
def hr_analytics():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    interviews = list(interviews_collection.find({'hr_id': user.id}))
    
    # Calculate analytics
    status_counts = {}
    job_role_counts = {}
    score_distribution = []
    
    for interview in interviews:
        status = interview.get('status', 'pending')
        status_counts[status] = status_counts.get(status, 0) + 1
        
        job_role = interview.get('job_role', 'Unknown')
        job_role_counts[job_role] = job_role_counts.get(job_role, 0) + 1
        
        if 'final_score' in interview:
            score_distribution.append(interview['final_score'])
    
    return render_template('hr_analytics.html', 
                         user=user,
                         status_counts=status_counts,
                         job_role_counts=job_role_counts,
                         score_distribution=score_distribution)

@app.route('/hr/schedule', methods=['GET', 'POST'])
@login_required
def hr_schedule():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'hr':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    if request.method == 'POST':
        try:
            data = request.form
            candidate_email = data.get('candidate_email')
            candidate_name = data.get('candidate_name')
            job_role = data.get('job_role')
            interview_date = data.get('interview_date')
            interview_time = data.get('interview_time')
            interview_type = data.get('interview_type', 'live')
            duration = int(data.get('duration', '30'))
            interview_title = data.get('interview_title', f'{job_role} Interview')
            
            # Check if candidate exists
            candidate = users_collection.find_one({
                'email': candidate_email,
                'role': 'candidate'
            })
            
            if not candidate:
                # Candidate doesn't exist, create a notification
                candidate_id = None
            else:
                candidate_id = candidate['_id']
                candidate_name = candidate.get('name', candidate_name)
            
            # Create scheduled datetime
            scheduled_datetime_str = f"{interview_date} {interview_time}:00"
            scheduled_time = datetime.strptime(scheduled_datetime_str, '%Y-%m-%d %H:%M:%S')
            
            # Create interview
            interview_data = {
                'title': interview_title,
                'job_role': job_role,
                'description': f'Scheduled interview for {candidate_name}',
                'hr_id': user.id,
                'hr_name': user.name,
                'hr_email': user.email,
                'candidate_id': candidate_id,
                'candidate_name': candidate_name,
                'candidate_email': candidate_email,
                'scheduled_date': interview_date,
                'scheduled_time': scheduled_time,
                'status': 'scheduled',
                'created_at': datetime.utcnow(),
                'updated_at': datetime.utcnow(),
                'duration_minutes': duration,
                'interview_type': interview_type,
                'rounds': ['introduction', 'hr', 'aptitude', 'technical'],
                'scheduled_by': 'hr'
            }
            
            result = interviews_collection.insert_one(interview_data)
            interview_id = str(result.inserted_id)
            
            # Create notification for candidate if exists
            if candidate_id:
                notification_data = {
                    'candidate_id': candidate_id,
                    'candidate_email': candidate_email,
                    'interview_id': interview_id,
                    'interview_title': interview_title,
                    'type': 'interview_scheduled',
                    'message': f'New interview scheduled: {interview_title} on {interview_date} at {interview_time}',
                    'read': False,
                    'created_at': datetime.utcnow()
                }
                notifications_collection.insert_one(notification_data)
                
                # Send real-time notification via SocketIO
                socketio.emit('new_interview_notification', {
                    'candidate_id': candidate_id,
                    'interview_id': interview_id,
                    'interview_title': interview_title,
                    'scheduled_time': scheduled_datetime_str,
                    'message': f'New interview scheduled: {interview_title}'
                })
            
            return jsonify({
                'success': True,
                'message': 'Interview scheduled successfully',
                'interview_id': interview_id,
                'candidate_notified': candidate_id is not None
            })
            
        except Exception as e:
            return jsonify({'error': f'Error scheduling interview: {str(e)}'}), 500
    
    # GET request - show schedule form
    candidates = list(users_collection.find({'role': 'candidate'}))
    
    # Default values
    next_week = datetime.utcnow() + timedelta(days=1)
    default_date = next_week.strftime('%Y-%m-%d')
    default_time = '10:00'
    
    return render_template('hr_schedule.html',
                         user=user,
                         candidates=candidates,
                         default_date=default_date,
                         default_time=default_time)

# ==================== CANDIDATE ROUTES ====================

@app.route('/candidate_dashboard')
@login_required
def candidate_dashboard():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'candidate':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Get all interviews for this candidate
    interviews = list(interviews_collection.find({
        'candidate_email': user.email
    }))
    
    # Categorize interviews
    upcoming_interviews = []
    completed_interviews = []
    all_interviews = []
    
    for interview in interviews:
        interview_id = str(interview.get('_id', ''))
        
        # Safely handle scheduled_time
        scheduled_time = interview.get('scheduled_time')
        scheduled_time_str = 'Not set'
        scheduled_time_dt = None
        
        if scheduled_time:
            try:
                # Check if it's already a datetime object
                if isinstance(scheduled_time, datetime):
                    scheduled_time_dt = scheduled_time
                    scheduled_time_str = scheduled_time.strftime('%Y-%m-%d %H:%M')
                else:
                    # Try to parse string
                    scheduled_time_dt = datetime.fromisoformat(str(scheduled_time).replace('Z', '+00:00'))
                    scheduled_time_str = scheduled_time_dt.strftime('%Y-%m-%d %H:%M')
            except (ValueError, AttributeError):
                # If parsing fails, use as-is or default
                scheduled_time_str = str(scheduled_time)
        
        # Safely handle completed_at
        completed_at = interview.get('completed_at')
        completed_at_str = None
        
        if completed_at:
            try:
                if isinstance(completed_at, datetime):
                    completed_at_str = completed_at.strftime('%Y-%m-%d %H:%M')
                else:
                    completed_at_dt = datetime.fromisoformat(str(completed_at).replace('Z', '+00:00'))
                    completed_at_str = completed_at_dt.strftime('%Y-%m-%d %H:%M')
            except (ValueError, AttributeError):
                completed_at_str = str(completed_at)
        
        # Safely handle created_at
        created_at = interview.get('created_at', datetime.utcnow())
        created_at_str = None
        
        if created_at:
            try:
                if isinstance(created_at, datetime):
                    created_at_str = created_at.strftime('%Y-%m-%d %H:%M')
                else:
                    created_at_dt = datetime.fromisoformat(str(created_at).replace('Z', '+00:00'))
                    created_at_str = created_at_dt.strftime('%Y-%m-%d %H:%M')
            except (ValueError, AttributeError):
                created_at_str = str(created_at)
        
        # Format the interview data
        interview_display = {
            'id': interview_id,
            'title': interview.get('title', 'Untitled Interview'),
            'job_role': interview.get('job_role', 'Not specified'),
            'status': interview.get('status', 'pending'),
            'scheduled_time': scheduled_time_dt,  # Keep datetime for sorting
            'scheduled_time_str': scheduled_time_str,  # Formatted string for display
            'duration': interview.get('duration_minutes', 30),
            'scheduled_by': interview.get('scheduled_by', 'system'),
            'hr_name': interview.get('hr_name', 'HR Manager'),
            'completed_at': completed_at_str,
            'created_at': created_at_str,
            '_raw': interview  # Keep raw data for debugging
        }
        
        all_interviews.append(interview_display)
        
        # Categorize by status
        status = interview.get('status', 'pending').lower()
        if status in ['pending', 'scheduled']:
            upcoming_interviews.append(interview_display)
        elif status == 'completed':
            completed_interviews.append(interview_display)
    
    # Sort upcoming interviews by scheduled time (earliest first)
    upcoming_interviews.sort(key=lambda x: x.get('scheduled_time') or datetime.max)
    
    # Sort all interviews by created date (newest first)
    all_interviews.sort(key=lambda x: x.get('_raw', {}).get('created_at') or datetime.min, reverse=True)
    
    # Calculate statistics
    total_interviews = len(interviews)
    completed_count = len(completed_interviews)
    
    # Calculate average score
    avg_score = 0
    if completed_interviews:
        # Get all results for completed interviews
        scores = []
        for interview in completed_interviews:
            results = list(results_collection.find({'interview_id': interview['id']}))
            if results:
                round_scores = [r.get('score', 0) for r in results if 'score' in r]
                if round_scores:
                    scores.append(np.mean(round_scores))
        
        if scores:
            avg_score = np.mean(scores)
    
    # Calculate readiness score (simplified)
    readiness_score = 50  # Base score
    
    # Add points for having a resume
    user_data = users_collection.find_one({'_id': user.id})
    if user_data and 'resume' in user_data:
        readiness_score += 20
    
    # Add points for completed interviews
    readiness_score += min(30, completed_count * 10)
    
    # Add points for recent activity
    recent_activity = reports_collection.count_documents({
        'candidate_id': user.id,
        'created_at': {'$gte': datetime.utcnow() - timedelta(days=7)}
    })
    readiness_score += min(10, recent_activity * 2)
    
    # Ensure readiness score is within bounds
    readiness_score = min(100, max(0, readiness_score))
    
    # Get recent practice reports
    recent_reports = list(reports_collection.find({
        'candidate_id': user.id,
        'type': 'practice'
    }).sort('created_at', -1).limit(3))
    
    for report in recent_reports:
        report['id'] = str(report.get('_id', ''))
        # Format report date
        report_date = report.get('created_at')
        if report_date:
            try:
                if isinstance(report_date, datetime):
                    report['date_str'] = report_date.strftime('%Y-%m-%d')
                else:
                    report_date_dt = datetime.fromisoformat(str(report_date).replace('Z', '+00:00'))
                    report['date_str'] = report_date_dt.strftime('%Y-%m-%d')
            except (ValueError, AttributeError):
                report['date_str'] = str(report_date)
    
    # Get all reports for analytics
    all_reports = list(reports_collection.find({
        'candidate_id': user.id
    }).sort('created_at', -1).limit(10))
    
    for report in all_reports:
        report['id'] = str(report.get('_id', ''))
        report['type'] = report.get('type', 'practice')
        report['category'] = report.get('category', 'general')
        report['title'] = report.get('title', 'Practice Session')
        report['score'] = report.get('score', 0)
        
        # Format date
        report_date = report.get('created_at')
        if report_date:
            try:
                if isinstance(report_date, datetime):
                    report['date'] = report_date
                    report['date_str'] = report_date.strftime('%Y-%m-%d')
                else:
                    report_date_dt = datetime.fromisoformat(str(report_date).replace('Z', '+00:00'))
                    report['date'] = report_date_dt
                    report['date_str'] = report_date_dt.strftime('%Y-%m-%d')
            except (ValueError, AttributeError):
                report['date'] = datetime.utcnow()
                report['date_str'] = 'Recent'
    
    # Calculate best performance and improvement areas
    category_scores = {}
    for report in all_reports:
        category = report.get('category', 'general')
        if category not in category_scores:
            category_scores[category] = []
        category_scores[category].append(report.get('score', 0))
    
    # Find best performance
    best_performance = None
    if category_scores:
        # Filter categories with at least one score
        valid_categories = {k: v for k, v in category_scores.items() if v}
        if valid_categories:
            best_category = max(valid_categories.items(), key=lambda x: np.mean(x[1]) if x[1] else 0)
            best_performance = {
                'category': best_category[0],
                'score': round(np.mean(best_category[1]), 1) if best_category[1] else 0
            }
    
    # Find areas to improve (lowest scores)
    improvement_areas = []
    if len(category_scores) > 1:
        # Filter categories with scores
        valid_categories = {k: v for k, v in category_scores.items() if v}
        if valid_categories:
            sorted_categories = sorted(valid_categories.items(), 
                                      key=lambda x: np.mean(x[1]) if x[1] else 100)
            for category, scores in sorted_categories[:2]:
                improvement_areas.append({
                    'category': category,
                    'score': round(np.mean(scores), 1) if scores else 0
                })
    
    # Get unread notifications
    unread_notifications = list(notifications_collection.find({
        'candidate_email': user.email,
        'read': False
    }))
    
    # Mark notifications as read when viewing dashboard
    if unread_notifications:
        notifications_collection.update_many(
            {'candidate_email': user.email, 'read': False},
            {'$set': {'read': True, 'read_at': datetime.utcnow()}}
        )
    
    # Format current time for display
    current_time_display = datetime.now().strftime('%H:%M:%S')
    
    return render_template('candidate_dashboard.html', 
                         user=user,
                         upcoming_interviews=upcoming_interviews,
                         all_interviews=all_interviews,
                         total_interviews=total_interviews,
                         completed_interviews=completed_count,
                         avg_score=round(avg_score, 1),
                         readiness_score=min(round(readiness_score), 100),
                         recent_reports=recent_reports,
                         all_reports=all_reports,
                         best_performance=best_performance,
                         improvement_areas=improvement_areas,
                         unread_notifications=len(unread_notifications),
                         current_time=current_time_display)


@app.route('/candidate/interviews')
@login_required
def candidate_interviews():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'candidate':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    interviews = list(interviews_collection.find({
        'candidate_email': user.email
    }))
    
    # Format interviews for display
    formatted_interviews = []
    for interview in interviews:
        formatted_interviews.append({
            'id': str(interview.get('_id', '')),
            'title': interview.get('title', 'Untitled Interview'),
            'job_role': interview.get('job_role', 'Not specified'),
            'status': interview.get('status', 'pending'),
            'scheduled_time': interview.get('scheduled_time'),
            'duration': interview.get('duration_minutes', 30),
            'scheduled_by': interview.get('scheduled_by', 'system'),
            'hr_name': interview.get('hr_name', 'HR Manager'),
            'created_at': interview.get('created_at')
        })
    
    # Sort by scheduled time (upcoming first) then by created date
    formatted_interviews.sort(key=lambda x: (
        x.get('scheduled_time') or datetime.max,
        x.get('created_at') or datetime.max
    ), reverse=True)
    
    return render_template('candidate_interviews.html', 
                         interviews=formatted_interviews, 
                         user=user)

@app.route('/candidate/stats')
@login_required
def candidate_stats():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'candidate':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Get all reports for the candidate
    reports = list(reports_collection.find({
        'candidate_id': user.id
    }).sort('created_at', -1))
    
    for report in reports:
        report['id'] = str(report.get('_id', ''))
    
    return render_template('candidate_stats.html', 
                         reports=reports, 
                         user=user)

@app.route('/candidate/profile')
@login_required
def candidate_profile():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'candidate':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Get user data with resume
    user_data = users_collection.find_one({'_id': user.id})
    resume_data = user_data.get('resume', {}) if user_data else {}
    
    return render_template('candidate_profile.html', user=user, resume=resume_data)

@app.route('/candidate/practice')
@login_required
def candidate_practice():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    elif hasattr(current_user, 'role') and current_user.role != 'candidate':
        return redirect(url_for('login'))
    else:
        user = current_user
    
    # Sample HR Questions
    hr_questions = [
        {
            '_id': 'hr1',
            'text': 'Tell me about yourself and your background.'
        },
        {
            '_id': 'hr2',
            'text': 'What are your greatest strengths and weaknesses?'
        },
        {
            '_id': 'hr3',
            'text': 'Why do you want to work for our company?'
        },
        {
            '_id': 'hr4',
            'text': 'Describe a challenging situation you faced at work and how you handled it.'
        },
        {
            '_id': 'hr5',
            'text': 'Where do you see yourself in 5 years?'
        }
    ]
    
    # Sample Aptitude Questions
    aptitude_questions = [
        {
            '_id': 'apt1',
            'text': 'If a train travels at 60 km/h, how far will it travel in 2.5 hours?',
            'options': ['120 km', '150 km', '180 km', '200 km'],
            'correct_answer': '150 km',
            'explanation': 'Distance = Speed × Time = 60 × 2.5 = 150 km'
        },
        {
            '_id': 'apt2',
            'text': 'Complete the series: 2, 4, 8, 16, ?',
            'options': ['24', '32', '28', '36'],
            'correct_answer': '32',
            'explanation': 'Each number is multiplied by 2: 2×2=4, 4×2=8, 8×2=16, 16×2=32'
        },
        {
            '_id': 'apt3',
            'text': 'If 3 workers can complete a task in 12 days, how many days will 4 workers take?',
            'options': ['8 days', '9 days', '10 days', '16 days'],
            'correct_answer': '9 days',
            'explanation': 'Work = Workers × Days. 3×12 = 36 worker-days. 36 ÷ 4 = 9 days'
        },
        {
            '_id': 'apt4',
            'text': 'What is 25% of 200?',
            'options': ['25', '50', '75', '100'],
            'correct_answer': '50',
            'explanation': '25% of 200 = 0.25 × 200 = 50'
        }
    ]
    
    # Sample Technical Questions
    technical_questions = [
        {
            '_id': 'tech1',
            'domain': 'Programming',
            'text': 'What is the difference between an array and a linked list?'
        },
        {
            '_id': 'tech2',
            'domain': 'Database',
            'text': 'Explain the difference between SQL and NoSQL databases.'
        },
        {
            '_id': 'tech3',
            'domain': 'Web Development',
            'text': 'What is the purpose of CORS in web applications?'
        },
        {
            '_id': 'tech4',
            'domain': 'Data Structures',
            'text': 'What is the time complexity of binary search?'
        }
    ]
    
    return render_template('candidate_practice.html',
                         user=user,
                         hr_questions=hr_questions,
                         aptitude_questions=aptitude_questions,
                         technical_questions=technical_questions)

# ==================== COMMON ROUTES ====================

@app.route('/create_interview', methods=['POST'])
@login_required
def create_interview():
    try:
        data = request.json
        
        if not flask_login_available:
            user = User({
                '_id': '1',
                'email': 'hr@example.com',
                'role': 'hr',
                'name': 'HR Manager'
            })
        else:
            user = current_user
        
        if user.role != 'hr':
            return jsonify({'error': 'Unauthorized'}), 403
        
        interview_data = {
            'title': data.get('title', 'New Interview'),
            'job_role': data.get('job_role', 'Software Engineer'),
            'description': data.get('description', ''),
            'hr_id': user.id,
            'hr_name': user.name,
            'created_at': datetime.utcnow(),
            'status': 'pending',
            'candidate_id': None,
            'candidate_email': data.get('candidate_email', ''),
            'scheduled_by': 'system'
        }
        
        result = interviews_collection.insert_one(interview_data)
        return jsonify({
            'success': True,
            'message': 'Interview created successfully',
            'interview_id': str(result.inserted_id)
        })
    
    except Exception as e:
        return jsonify({'error': f'Failed to create interview: {str(e)}'}), 500

@app.route('/interview/<interview_id>')
@login_required
def interview_room(interview_id):
    try:
        interview = interviews_collection.find_one({'_id': ObjectId(interview_id)})
        
        if not interview:
            # Try string ID if ObjectId fails
            interview = interviews_collection.find_one({'_id': interview_id})
        
        if not interview:
            return "Interview not found", 404
        
        if not flask_login_available:
            user = User({
                '_id': '1',
                'email': 'candidate@example.com',
                'role': 'candidate',
                'name': 'Test Candidate'
            })
        else:
            user = current_user
        
        # Check if user has access to this interview
        if user.role == 'candidate' and interview.get('candidate_email') != user.email:
            return "Unauthorized access to interview", 403
        
        if user.role == 'hr' and interview.get('hr_id') != user.id:
            return "Unauthorized access to interview", 403
        
        # Update interview status
        interviews_collection.update_one(
            {'_id': interview.get('_id')},
            {'$set': {'status': 'in-progress', 'started_at': datetime.utcnow()}}
        )
        
        return render_template('interview_room.html', interview=interview, user=user)
    
    except Exception as e:
        return f"Error loading interview: {str(e)}", 500

@app.route('/upload_resume', methods=['GET', 'POST'])
@login_required
def upload_resume():
    if request.method == 'GET':
        if not flask_login_available:
            user = User({
                '_id': '1',
                'email': 'candidate@example.com',
                'role': 'candidate',
                'name': 'Test Candidate'
            })
        else:
            user = current_user
        
        return render_template('resume_upload.html', user=user)
    
    if 'resume' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['resume']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are allowed'}), 400
    
    os.makedirs('uploads', exist_ok=True)
    
    filename = f"resume_{user.id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
    filepath = os.path.join('uploads', filename)
    file.save(filepath)
    
    try:
        resume_data = resume_parser.parse_resume(filepath)
        
        if not flask_login_available:
            user_id = '1'
        else:
            user_id = current_user.id
        
        users_collection.update_one(
            {'_id': user_id},
            {'$set': {
                'resume': resume_data,
                'resume_file': filename,
                'resume_uploaded_at': datetime.utcnow()
            }}
        )
        
        return jsonify({
            'success': True,
            'message': 'Resume uploaded successfully',
            'data': resume_data
        })
    except Exception as e:
        return jsonify({'error': f'Failed to parse resume: {str(e)}'}), 500

@app.route('/get_results/<interview_id>')
@login_required
def get_results(interview_id):
    try:
        results = list(results_collection.find({
            'interview_id': interview_id
        }))
        
        if not results:
            # Create sample results for testing
            results = [
                {
                    'interview_id': interview_id,
                    'round': 1,
                    'type': 'introduction',
                    'transcript': 'Hello, my name is Test Candidate and I am a software developer.',
                    'score': 85.5,
                    'timestamp': datetime.utcnow()
                },
                {
                    'interview_id': interview_id,
                    'round': 2,
                    'type': 'hr',
                    'transcript': 'I want to work here because I am passionate about AI technology.',
                    'score': 82.0,
                    'timestamp': datetime.utcnow()
                }
            ]
        
        for result in results:
            if '_id' in result:
                result['_id'] = str(result['_id'])
        
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/results/<interview_id>')
@login_required
def view_results(interview_id):
    try:
        interview = interviews_collection.find_one({'_id': ObjectId(interview_id)})
        
        if not interview:
            interview = interviews_collection.find_one({'_id': interview_id})
        
        if not interview:
            interview = {
                '_id': interview_id,
                'title': 'Sample Interview Results',
                'job_role': 'Software Engineer',
                'status': 'completed',
                'final_score': 82.5,
                'created_at': datetime.utcnow()
            }
        
        if not flask_login_available:
            user = User({
                '_id': '1',
                'email': 'candidate@example.com',
                'role': 'candidate',
                'name': 'Test Candidate'
            })
        else:
            user = current_user
        
        return render_template('results.html', interview=interview, user=user)
    except Exception as e:
        return f"Error loading results: {str(e)}", 500

@app.route('/logout')
@login_required
def logout():
    if flask_login_available:
        logout_user()
    session.clear()
    return redirect(url_for('login'))

# ==================== API ENDPOINTS ====================

@app.route('/api/dashboard_stats')
@login_required
def dashboard_stats():
    try:
        if not flask_login_available:
            user_id = '1'
            user_role = 'hr'
            user_email = 'hr@example.com'
        else:
            user_id = current_user.id
            user_role = current_user.role
            user_email = current_user.email
        
        if user_role == 'hr':
            total = interviews_collection.count_documents({'hr_id': user_id})
            scheduled = interviews_collection.count_documents({
                'hr_id': user_id,
                'status': 'scheduled'
            })
            completed = interviews_collection.count_documents({
                'hr_id': user_id,
                'status': 'completed'
            })
            pending = interviews_collection.count_documents({
                'hr_id': user_id,
                'status': 'pending'
            })
            
            # Get unique candidates
            interviews = list(interviews_collection.find({'hr_id': user_id}))
            candidate_emails = set([i.get('candidate_email') for i in interviews if i.get('candidate_email')])
            active_candidates = len(candidate_emails)
            
        else:
            total = interviews_collection.count_documents({'candidate_email': user_email})
            scheduled = interviews_collection.count_documents({
                'candidate_email': user_email,
                'status': 'scheduled'
            })
            completed = interviews_collection.count_documents({
                'candidate_email': user_email,
                'status': 'completed'
            })
            pending = interviews_collection.count_documents({
                'candidate_email': user_email,
                'status': 'pending'
            })
            active_candidates = 1
        
        return jsonify({
            'total_interviews': total,
            'scheduled_interviews': scheduled,
            'completed_interviews': completed,
            'pending_interviews': pending,
            'active_candidates': active_candidates
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/candidate_stats')
@login_required
def candidate_stats_api():
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    else:
        user = current_user
    
    if user.role != 'candidate':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        # Get completed interviews
        completed_interviews = list(interviews_collection.find({
            'candidate_email': user.email,
            'status': 'completed'
        }))
        
        total = len(completed_interviews)
        
        # Calculate average score
        total_score = 0
        for interview in completed_interviews:
            if 'final_score' in interview:
                total_score += interview['final_score']
            else:
                # Calculate from results
                results = list(results_collection.find({'interview_id': str(interview.get('_id', ''))}))
                if results:
                    scores = [r.get('score', 0) for r in results if 'score' in r]
                    if scores:
                        total_score += np.mean(scores)
        
        avg_score = total_score / total if total > 0 else 0
        
        # Calculate readiness score
        readiness = 50  # Base
        
        # Check resume
        user_data = users_collection.find_one({'_id': user.id})
        if user_data and 'resume' in user_data:
            readiness += 25
        
        # Add points for completed interviews
        readiness += min(25, total * 5)
        
        # Get recent reports count
        recent_reports = reports_collection.count_documents({
            'candidate_id': user.id,
            'created_at': {'$gte': datetime.utcnow() - timedelta(days=7)}
        })
        
        readiness += min(10, recent_reports * 2)
        
        return jsonify({
            'total': total,
            'completed': total,
            'avg_score': round(avg_score, 1),
            'readiness': min(round(readiness), 100),
            'recent_practice_sessions': recent_reports
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/check_new_interviews')
@login_required
def check_new_interviews():
    """Check for new interviews scheduled by HR"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    else:
        user = current_user
    
    if user.role != 'candidate':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        # Get user's last check time
        user_data = users_collection.find_one({'_id': user.id})
        last_check = user_data.get('last_interview_check', datetime.utcnow() - timedelta(days=1))
        
        # Find interviews scheduled since last check
        new_interviews = list(interviews_collection.find({
            'candidate_email': user.email,
            'status': 'scheduled',
            'created_at': {'$gte': last_check},
            'scheduled_by': 'hr'
        }).sort('created_at', -1))
        
        # Update last check time
        users_collection.update_one(
            {'_id': user.id},
            {'$set': {'last_interview_check': datetime.utcnow()}}
        )
        
        # Format interviews for response
        interviews_data = []
        for interview in new_interviews:
            interviews_data.append({
                'id': str(interview.get('_id', '')),
                'title': interview.get('title', 'HR Interview'),
                'job_role': interview.get('job_role', ''),
                'duration': interview.get('duration_minutes', 30),
                'scheduled_time': interview.get('scheduled_time', ''),
                'hr_name': interview.get('hr_name', 'HR Manager'),
                'created_at': interview.get('created_at', datetime.utcnow()).isoformat() if interview.get('created_at') else ''
            })
        
        # Also check for unread notifications
        unread_notifications = notifications_collection.count_documents({
            'candidate_email': user.email,
            'read': False
        })
        
        return jsonify({
            'new_interviews': interviews_data,
            'count': len(interviews_data),
            'unread_notifications': unread_notifications,
            'last_check': last_check.isoformat(),
            'current_check': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/refresh_interviews')
@login_required
def refresh_interviews():
    """Force refresh of interviews list"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    else:
        user = current_user
    
    if user.role != 'candidate':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        # Update last check time to force refresh
        users_collection.update_one(
            {'_id': user.id},
            {'$set': {'last_interview_check': datetime.utcnow() - timedelta(minutes=5)}}
        )
        
        return jsonify({
            'success': True, 
            'message': 'Interviews refreshed successfully',
            'timestamp': datetime.utcnow().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sync_interview', methods=['POST'])
@login_required
def sync_interview():
    """Sync interview from HR to candidate dashboard"""
    try:
        data = request.json
        interview_id = data.get('interview_id')
        candidate_email = data.get('candidate_email')
        
        if not interview_id or not candidate_email:
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Find the interview
        interview = interviews_collection.find_one({'_id': ObjectId(interview_id)})
        if not interview:
            return jsonify({'error': 'Interview not found'}), 404
        
        # Update interview with candidate information
        interviews_collection.update_one(
            {'_id': ObjectId(interview_id)},
            {'$set': {
                'candidate_email': candidate_email,
                'status': 'scheduled',
                'updated_at': datetime.utcnow(),
                'scheduled_by': 'hr'
            }}
        )
        
        # Find candidate by email
        candidate = users_collection.find_one({
            'email': candidate_email,
            'role': 'candidate'
        })
        
        if candidate:
            # Create notification for candidate
            notification_data = {
                'candidate_id': candidate['_id'],
                'candidate_email': candidate_email,
                'interview_id': interview_id,
                'type': 'interview_scheduled',
                'title': interview.get('title', 'New Interview'),
                'message': f"HR has scheduled an interview: {interview.get('title')}",
                'read': False,
                'created_at': datetime.utcnow()
            }
            notifications_collection.insert_one(notification_data)
        
        return jsonify({
            'success': True, 
            'message': 'Interview synced successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/candidates')
@login_required
def get_candidates():
    """Get all candidates for HR search"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    else:
        user = current_user
    
    if user.role != 'hr':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        candidates = list(users_collection.find({'role': 'candidate'}, {
            '_id': 1,
            'email': 1,
            'name': 1,
            'created_at': 1
        }))
        
        candidates_data = []
        for candidate in candidates:
            candidates_data.append({
                'id': str(candidate.get('_id', '')),
                'email': candidate.get('email', ''),
                'name': candidate.get('name', ''),
                'created_at': candidate.get('created_at', datetime.utcnow()).isoformat()
            })
        
        return jsonify(candidates_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/schedule_interview', methods=['POST'])
@login_required
def api_schedule_interview():
    """API endpoint for scheduling interviews"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    else:
        user = current_user
    
    if user.role != 'hr':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        data = request.json
        
        # Create interview
        interview_data = {
            'title': data.get('interview_title', 'New Interview'),
            'job_role': data.get('job_role', 'Software Engineer'),
            'description': f'Scheduled interview for {data.get("candidate_name", "Candidate")}',
            'hr_id': user.id,
            'hr_name': user.name,
            'hr_email': user.email,
            'candidate_email': data.get('candidate_email'),
            'candidate_name': data.get('candidate_name'),
            'scheduled_date': data.get('interview_date'),
            'scheduled_time': data.get('interview_time'),
            'status': 'scheduled',
            'created_at': datetime.utcnow(),
            'updated_at': datetime.utcnow(),
            'duration_minutes': int(data.get('duration', 30)),
            'interview_type': data.get('interview_type', 'live'),
            'rounds': ['introduction', 'hr', 'aptitude', 'technical'],
            'scheduled_by': 'hr'
        }
        
        # Parse scheduled time
        try:
            scheduled_datetime_str = f"{data.get('interview_date')} {data.get('interview_time')}:00"
            interview_data['scheduled_time'] = datetime.strptime(scheduled_datetime_str, '%Y-%m-%d %H:%M:%S')
        except:
            pass
        
        result = interviews_collection.insert_one(interview_data)
        interview_id = str(result.inserted_id)
        
        # Find candidate and create notification
        candidate = users_collection.find_one({
            'email': data.get('candidate_email'),
            'role': 'candidate'
        })
        
        if candidate:
            interview_data['candidate_id'] = candidate['_id']
            interviews_collection.update_one(
                {'_id': result.inserted_id},
                {'$set': {'candidate_id': candidate['_id']}}
            )
            
            # Create notification
            notification_data = {
                'candidate_id': candidate['_id'],
                'candidate_email': data.get('candidate_email'),
                'interview_id': interview_id,
                'type': 'interview_scheduled',
                'title': interview_data['title'],
                'message': f'New interview scheduled: {interview_data["title"]} on {data.get("interview_date")} at {data.get("interview_time")}',
                'read': False,
                'created_at': datetime.utcnow()
            }
            notifications_collection.insert_one(notification_data)
        
        return jsonify({
            'success': True,
            'message': 'Interview scheduled successfully',
            'interview_id': interview_id,
            'candidate_notified': candidate is not None
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to schedule interview: {str(e)}'}), 500

@app.route('/api/notify_candidate', methods=['POST'])
@login_required
def notify_candidate():
    """Send notification to candidate"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'hr@example.com',
            'role': 'hr',
            'name': 'HR Manager'
        })
    else:
        user = current_user
    
    if user.role != 'hr':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        data = request.json
        candidate_email = data.get('candidate_email')
        interview_id = data.get('interview_id')
        notification_type = data.get('type', 'interview_scheduled')
        
        candidate = users_collection.find_one({
            'email': candidate_email,
            'role': 'candidate'
        })
        
        if not candidate:
            return jsonify({'error': 'Candidate not found'}), 404
        
        interview = interviews_collection.find_one({'_id': ObjectId(interview_id)})
        if not interview:
            return jsonify({'error': 'Interview not found'}), 404
        
        # Create notification
        notification_data = {
            'candidate_id': candidate['_id'],
            'candidate_email': candidate_email,
            'interview_id': interview_id,
            'type': notification_type,
            'title': interview.get('title', 'Interview Update'),
            'message': data.get('message', f'Update for interview: {interview.get("title")}'),
            'read': False,
            'created_at': datetime.utcnow()
        }
        
        notifications_collection.insert_one(notification_data)
        
        # Send real-time notification via SocketIO
        socketio.emit('candidate_notification', {
            'candidate_id': candidate['_id'],
            'type': notification_type,
            'title': notification_data['title'],
            'message': notification_data['message'],
            'interview_id': interview_id
        })
        
        return jsonify({
            'success': True,
            'message': 'Notification sent successfully'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/practice_report', methods=['POST'])
@login_required
def save_practice_report():
    """Save practice report"""
    if not flask_login_available:
        user = User({
            '_id': '1',
            'email': 'candidate@example.com',
            'role': 'candidate',
            'name': 'Test Candidate'
        })
    else:
        user = current_user
    
    if user.role != 'candidate':
        return jsonify({'error': 'Unauthorized'}), 403
    
    try:
        data = request.json
        
        report_data = {
            'candidate_id': user.id,
            'candidate_email': user.email,
            'type': 'practice',
            'category': data.get('category', 'general'),
            'title': data.get('title', 'Practice Session'),
            'score': data.get('score', 0),
            'total_questions': data.get('total_questions', 0),
            'correct_answers': data.get('correct_answers', 0),
            'time_spent': data.get('time_spent', 0),
            'details': data.get('details', {}),
            'created_at': datetime.utcnow()
        }
        
        result = reports_collection.insert_one(report_data)
        
        return jsonify({
            'success': True,
            'message': 'Practice report saved successfully',
            'report_id': str(result.inserted_id)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/questions/<question_type>')
@login_required
def get_questions(question_type):
    try:
        questions = list(questions_collection.find({'type': question_type}).limit(50))
        
        for q in questions:
            q['_id'] = str(q['_id'])
        
        return jsonify(questions)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/add_question', methods=['POST'])
@login_required
def add_question():
    try:
        data = request.json
        
        if not flask_login_available:
            user = User({
                '_id': '1',
                'email': 'hr@example.com',
                'role': 'hr',
                'name': 'HR Manager'
            })
        else:
            user = current_user
        
        if user.role != 'hr':
            return jsonify({'error': 'Unauthorized'}), 403
        
        question_data = {
            'type': data['type'],
            'text': data['text'],
            'job_role': data.get('job_role', 'general'),
            'domain': data.get('domain', 'general'),
            'options': data.get('options', []),
            'correct_answer': data.get('correct_answer', ''),
            'difficulty': data.get('difficulty', 'medium'),
            'created_by': user.id,
            'created_at': datetime.utcnow()
        }
        
        result = questions_collection.insert_one(question_data)
        return jsonify({'message': 'Question added successfully', 'id': str(result.inserted_id)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat()})

# ==================== SOCKETIO EVENTS ====================

@socketio.on('connect')
def handle_connect():
    print(f"✓ Client connected: {request.sid}")
    emit('connected', {'message': 'Connected to interview server', 'sid': request.sid})

@socketio.on('disconnect')
def handle_disconnect():
    print(f"✗ Client disconnected: {request.sid}")

@socketio.on('join_room')
def handle_join_room(data):
    room = data.get('room', 'default')
    user = data.get('user', {})
    join_room(room)
    print(f"✓ User {user.get('name', 'Unknown')} joined room {room}")
    emit('user_joined', {
        'user': user,
        'message': f"{user.get('name', 'User')} joined the interview",
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('leave_room')
def handle_leave_room(data):
    room = data.get('room', 'default')
    user = data.get('user', {})
    leave_room(room)
    emit('user_left', {
        'user': user,
        'message': f"{user.get('name', 'User')} left the interview",
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('start_interview')
def handle_start_interview(data):
    room = data.get('room', 'default')
    interview_id = data.get('interview_id', '1')
    
    interviews_collection.update_one(
        {'_id': ObjectId(interview_id) if hasattr(ObjectId, '__call__') else interview_id},
        {'$set': {'status': 'in-progress', 'started_at': datetime.utcnow()}}
    )
    
    print(f"✓ Interview {interview_id} started in room {room}")
    
    # Emit countdown before starting
    for i in range(3, 0, -1):
        socketio.emit('countdown', {'count': i}, room=room)
        time.sleep(1)
    
    socketio.emit('interview_started', {
        'round': 1,
        'duration': 15,
        'type': 'introduction',
        'message': 'Introduction Round - You have 15 seconds to introduce yourself',
        'question': 'Please introduce yourself clearly. Speak about your background, experience, and career goals.',
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    room = data.get('room', 'default')
    chunk = data.get('chunk', '')
    
    # Process audio chunk (simulated)
    audio_features = audio_processor.extract_features(chunk)
    
    emit('audio_feedback', {
        'confidence': audio_features.get('confidence', 0.75),
        'clarity': audio_features.get('clarity', 0.8),
        'pace': audio_features.get('pace', 150),
        'filler_words': audio_features.get('filler_words', 0),
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('video_frame')
def handle_video_frame(data):
    room = data.get('room', 'default')
    frame_data = data.get('frame_data', '')
    
    # Process video frame (simulated)
    if frame_data:
        analysis = video_processor.analyze_frame(frame_data)
        
        emit('video_feedback', {
            'face_visible': analysis.get('face_visible', True),
            'eye_contact': analysis.get('eye_contact', 0.7),
            'head_movement': analysis.get('head_movement', 0.3),
            'posture': analysis.get('posture', 0.8),
            'emotion': analysis.get('emotion', 'neutral'),
            'emotion_confidence': analysis.get('emotion_confidence', 0.85),
            'timestamp': datetime.utcnow().isoformat()
        }, room=room)

@socketio.on('process_audio_answer')
def handle_process_audio_answer(data):
    room = data.get('room', 'default')
    round_number = data.get('round', 1)
    audio_data = data.get('audio_data', '')
    question = data.get('question', '')
    
    print(f"✓ Processing audio answer for round {round_number}")
    
    # Simulate processing delay
    time.sleep(2)
    
    # Score the answer based on round type
    if round_number == 1:
        # Introduction round
        score_data = scoring_engine.score_introduction(
            "Sample transcript from audio",
            {'confidence': 0.8, 'clarity': 0.85}
        )
    elif round_number == 2:
        # HR round
        score_data = scoring_engine.score_hr_answer(
            question,
            "Sample transcript from audio",
            {'confidence': 0.75, 'clarity': 0.8}
        )
    else:
        # Technical round
        score_data = {
            'overall_score': 78.5,
            'component_scores': {'technical_accuracy': 80, 'clarity': 75, 'confidence': 70},
            'feedback': 'Good technical knowledge demonstrated.'
        }
    
    # Save result to database
    result_data = {
        'interview_id': data.get('interview_id', '1'),
        'round': round_number,
        'type': ['introduction', 'hr', 'aptitude', 'technical'][round_number - 1],
        'score': score_data['overall_score'],
        'component_scores': score_data['component_scores'],
        'feedback': score_data['feedback'],
        'transcript': 'Sample transcript from audio processing',
        'timestamp': datetime.utcnow()
    }
    
    results_collection.insert_one(result_data)
    
    # Determine next round
    next_round = round_number + 1 if round_number < 4 else None
    
    emit('round_completed', {
        'round': round_number,
        'score': score_data['overall_score'],
        'feedback': score_data['feedback'],
        'next_round': next_round,
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)
    
    # If there's a next round, start it after delay
    if next_round:
        time.sleep(3)
        
        round_questions = {
            2: {
                'question': 'Why are you interested in this position and what makes you a good fit for our company?',
                'duration': 180,
                'type': 'hr'
            },
            3: {
                'question': 'If a train travels at 60 km/h for 2.5 hours, how far does it travel?',
                'duration': 60,
                'type': 'aptitude',
                'options': ['120 km', '150 km', '180 km', '200 km']
            },
            4: {
                'question': 'What is the difference between SQL and NoSQL databases? Explain with examples.',
                'duration': 120,
                'type': 'technical'
            }
        }
        
        round_info = round_questions.get(next_round, {
            'question': 'Next question',
            'duration': 60,
            'type': 'general'
        })
        
        socketio.emit('round_started', {
            'round': next_round,
            'duration': round_info['duration'],
            'type': round_info['type'],
            'question': round_info['question'],
            'options': round_info.get('options', []),
            'timestamp': datetime.utcnow().isoformat()
        }, room=room)

@socketio.on('submit_aptitude_answer')
def handle_aptitude_answer(data):
    room = data.get('room', 'default')
    answer = data.get('answer', '')
    question_id = data.get('question_id', '')
    time_taken = data.get('time_taken', 0)
    
    # Simulate answer checking
    correct_answers = {
        'apt1': '150 km',
        'apt2': '32',
        'apt3': '9 days',
        'apt4': '50'
    }
    
    is_correct = answer == correct_answers.get(question_id, '')
    score = 100 if is_correct else 0
    
    # Save result
    result_data = {
        'interview_id': data.get('interview_id', '1'),
        'round': 3,  # Aptitude round
        'type': 'aptitude',
        'score': score,
        'user_answer': answer,
        'correct_answer': correct_answers.get(question_id, ''),
        'is_correct': is_correct,
        'time_taken': time_taken,
        'timestamp': datetime.utcnow()
    }
    
    results_collection.insert_one(result_data)
    
    emit('aptitude_answer_result', {
        'is_correct': is_correct,
        'score': score,
        'user_answer': answer,
        'correct_answer': correct_answers.get(question_id, ''),
        'feedback': 'Correct!' if is_correct else 'Incorrect. Please review the solution.',
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('complete_interview')
def handle_complete_interview(data):
    room = data.get('room', 'default')
    interview_id = data.get('interview_id', '1')
    
    # Calculate final score
    results = list(results_collection.find({'interview_id': interview_id}))
    scores = [r.get('score', 0) for r in results if 'score' in r]
    final_score = np.mean(scores) if scores else 75.0
    
    # Update interview status
    interviews_collection.update_one(
        {'_id': ObjectId(interview_id) if hasattr(ObjectId, '__call__') else interview_id},
        {'$set': {
            'status': 'completed',
            'completed_at': datetime.utcnow(),
            'final_score': final_score
        }}
    )
    
    emit('final_score', {
        'score': final_score,
        'total_rounds': 4,
        'completed_rounds': len(results),
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

@socketio.on('chat_message')
def handle_chat_message(data):
    room = data.get('room', 'default')
    message = data.get('message', '')
    sender = data.get('sender', 'Unknown')
    
    emit('chat_message', {
        'message': message,
        'sender': sender,
        'timestamp': datetime.utcnow().isoformat()
    }, room=room)

# ==================== NEW SOCKETIO EVENTS ====================

@socketio.on('subscribe_to_candidate')
def handle_subscribe_to_candidate(data):
    """HR subscribes to candidate notifications"""
    candidate_id = data.get('candidate_id')
    if candidate_id:
        join_room(f'candidate_{candidate_id}')
        print(f"✓ HR subscribed to candidate {candidate_id}")

@socketio.on('new_interview_notification')
def handle_new_interview_notification(data):
    """Send real-time notification to candidate about new interview"""
    candidate_id = data.get('candidate_id')
    if candidate_id:
        emit('new_interview', {
            'interview_id': data.get('interview_id'),
            'title': data.get('title'),
            'scheduled_time': data.get('scheduled_time'),
            'message': data.get('message')
        }, room=f'candidate_{candidate_id}')

@socketio.on('candidate_notification')
def handle_candidate_notification(data):
    """Send notification to specific candidate"""
    candidate_id = data.get('candidate_id')
    if candidate_id:
        emit('notification', {
            'type': data.get('type'),
            'title': data.get('title'),
            'message': data.get('message'),
            'interview_id': data.get('interview_id'),
            'timestamp': datetime.utcnow().isoformat()
        }, room=f'candidate_{candidate_id}')

# ==================== MAIN ====================

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print("\n" + "="*50)
    print("🤖 AI Interview System - Starting Server")
    print("="*50)
    print(f"Flask-Login available: {flask_login_available}")
    print(f"Server URL: http://localhost:5000")
    print("="*50 + "\n")
    
    # Create sample data
    if users_collection.count_documents({}) == 0:
        print("Creating sample user data...")
        users_collection.insert_one({
            '_id': '1',
            'email': 'hr@example.com',
            'password': 'password123',
            'role': 'hr',
            'name': 'HR Manager',
            'created_at': datetime.utcnow(),
            'last_interview_check': datetime.utcnow()
        })
        
        users_collection.insert_one({
            '_id': '2',
            'email': 'candidate@example.com',
            'password': 'password123',
            'role': 'candidate',
            'name': 'Test Candidate',
            'created_at': datetime.utcnow(),
            'last_interview_check': datetime.utcnow()
        })
        print("✓ Sample users created")
    
    if interviews_collection.count_documents({}) == 0:
        print("Creating sample interview data...")
        interviews_collection.insert_one({
            '_id': '1',
            'title': 'Software Engineer Interview',
            'job_role': 'Software Engineer',
            'description': 'Interview for software engineering position',
            'hr_id': '1',
            'hr_name': 'HR Manager',
            'hr_email': 'hr@example.com',
            'candidate_id': '2',
            'candidate_name': 'Test Candidate',
            'candidate_email': 'candidate@example.com',
            'scheduled_date': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d'),
            'scheduled_time': datetime.now() + timedelta(days=1),
            'status': 'scheduled',
            'created_at': datetime.utcnow(),
            'updated_at': datetime.utcnow(),
            'duration_minutes': 30,
            'interview_type': 'live',
            'rounds': ['introduction', 'hr', 'aptitude', 'technical'],
            'scheduled_by': 'hr'
        })
        print("✓ Sample interview created")
    
    if questions_collection.count_documents({}) == 0:
        print("Creating sample questions...")
        questions_collection.insert_one({
            '_id': '1',
            'type': 'hr',
            'text': 'Tell me about yourself and your background.',
            'difficulty': 'easy',
            'job_role': 'general'
        })
        questions_collection.insert_one({
            '_id': '2',
            'type': 'aptitude',
            'text': 'If a train travels at 60 km/h for 2 hours, how far does it travel?',
            'options': ['100 km', '120 km', '140 km', '160 km'],
            'correct_answer': '120 km',
            'difficulty': 'easy'
        })
        questions_collection.insert_one({
            '_id': '3',
            'type': 'technical',
            'text': 'What is the difference between SQL and NoSQL databases?',
            'difficulty': 'medium',
            'domain': 'Database'
        })
        print("✓ Sample questions created")
    
    if reports_collection.count_documents({}) == 0:
        print("Creating sample reports...")
        reports_collection.insert_one({
            'candidate_id': '2',
            'candidate_email': 'candidate@example.com',
            'type': 'practice',
            'category': 'aptitude',
            'title': 'Aptitude Practice Test',
            'score': 85.5,
            'total_questions': 10,
            'correct_answers': 8,
            'time_spent': 1200,
            'details': {'questions': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
            'created_at': datetime.utcnow() - timedelta(days=1)
        })
        reports_collection.insert_one({
            'candidate_id': '2',
            'candidate_email': 'candidate@example.com',
            'type': 'practice',
            'category': 'hr',
            'title': 'HR Practice Interview',
            'score': 78.0,
            'total_questions': 5,
            'correct_answers': 4,
            'time_spent': 900,
            'details': {'questions': ['hr1', 'hr2', 'hr3', 'hr4', 'hr5']},
            'created_at': datetime.utcnow() - timedelta(days=2)
        })
        print("✓ Sample reports created")

    print("\n" + "="*50)
    print("🌐 AVAILABLE ROUTES:")
    print("="*50)
    print("1. Home: http://localhost:5000/")
    print("2. Register: http://localhost:5000/register")
    print("3. Login: http://localhost:5000/login")
    print("\n👔 HR Routes:")
    print("4. HR Dashboard: http://localhost:5000/hr_dashboard")
    print("5. Schedule Interview: http://localhost:5000/hr/schedule")
    print("6. HR Interviews: http://localhost:5000/hr/interviews")
    print("7. HR Questions: http://localhost:5000/hr/questions")
    print("8. HR Candidates: http://localhost:5000/hr/candidates")
    print("9. HR Analytics: http://localhost:5000/hr/analytics")
    print("\n👤 Candidate Routes:")
    print("10. Candidate Dashboard: http://localhost:5000/candidate_dashboard")
    print("11. Candidate Interviews: http://localhost:5000/candidate/interviews")
    print("12. Candidate Stats: http://localhost:5000/candidate/stats")
    print("13. Candidate Profile: http://localhost:5000/candidate/profile")
    print("14. Candidate Practice: http://localhost:5000/candidate/practice")
    print("15. Upload Resume: http://localhost:5000/upload_resume")
    print("\n🎥 Interview Room:")
    print("16. Interview Room: http://localhost:5000/interview/1")
    print("\n📊 Results:")
    print("17. View Results: http://localhost:5000/results/1")
    print("\n🔧 API Endpoints:")
    print("18. Check new interviews: http://localhost:5000/api/check_new_interviews")
    print("19. Candidate stats: http://localhost:5000/api/candidate_stats")
    print("20. Schedule interview API: POST http://localhost:5000/api/schedule_interview")
    print("21. Get candidates: http://localhost:5000/api/candidates")
    print("\n🔧 Health Check:")
    print("22. Health: http://localhost:5000/health")
    print("="*50)
    print("\n🔑 TEST CREDENTIALS:")
    print("HR Login: hr@example.com / password123")
    print("Candidate Login: candidate@example.com / password123")
    print("="*50 + "\n")
    
    print("🚀 Starting server with WebSocket support...")
    print("📹 Video recording and analysis is ENABLED")
    print("🤖 AI analysis is simulated with dummy models")
    print("💾 Data is stored in MongoDB" if hasattr(client, 'server_info') else "💾 Data is stored in memory")
    print("\n✅ Server is ready! Open http://localhost:5000 in your browser")
    print("="*50 + "\n")
    
    socketio.run(app, debug=True, port=5000, host='0.0.0.0')