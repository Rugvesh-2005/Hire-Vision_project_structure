import cv2
import mediapipe as mp
import numpy as np
from keras.models import load_model
from collections import deque

class VideoProcessor:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Load emotion model
        self.emotion_model = load_model('models/emotion_model.h5')
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        # Initialize tracking variables
        self.eye_contact_history = deque(maxlen=30)
        self.head_movement_history = deque(maxlen=30)
        self.emotion_history = deque(maxlen=30)
        
        # Eye region landmarks (MediaPipe indices)
        self.LEFT_EYE_INDICES = [33, 133, 157, 158, 159, 160, 161, 173]
        self.RIGHT_EYE_INDICES = [362, 263, 249, 390, 373, 374, 380, 381]
        self.LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]
    
    def analyze_frame(self, frame):
        """Analyze single video frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = self.face_mesh.process(frame_rgb)
        pose_results = self.pose.process(frame_rgb)
        
        analysis = {
            'face_visible': False,
            'eye_contact': 0,
            'head_movement': 0,
            'posture': 0,
            'emotion': 'neutral',
            'emotion_confidence': 0
        }
        
        if results.multi_face_landmarks:
            analysis['face_visible'] = True
            
            face_landmarks = results.multi_face_landmarks[0]
            
            # Calculate eye contact
            eye_contact = self._calculate_eye_contact(face_landmarks, frame.shape)
            analysis['eye_contact'] = eye_contact
            self.eye_contact_history.append(eye_contact)
            
            # Calculate head movement
            head_movement = self._calculate_head_movement(face_landmarks)
            analysis['head_movement'] = head_movement
            self.head_movement_history.append(head_movement)
            
            # Detect emotion from facial expression
            emotion, confidence = self._detect_emotion(frame)
            analysis['emotion'] = emotion
            analysis['emotion_confidence'] = confidence
            self.emotion_history.append(emotion)
        
        if pose_results.pose_landmarks:
            # Calculate posture score
            posture_score = self._calculate_posture(pose_results.pose_landmarks)
            analysis['posture'] = posture_score
        
        return analysis
    
    def _calculate_eye_contact(self, face_landmarks, frame_shape):
        """Calculate eye contact score"""
        h, w, _ = frame_shape
        
        # Get eye landmarks
        left_eye_landmarks = np.array([
            (face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h)
            for i in self.LEFT_EYE_INDICES
        ])
        
        right_eye_landmarks = np.array([
            (face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h)
            for i in self.RIGHT_EYE_INDICES
        ])
        
        # Get iris landmarks
        left_iris = np.array([
            (face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h)
            for i in self.LEFT_IRIS_INDICES
        ])
        
        right_iris = np.array([
            (face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h)
            for i in self.RIGHT_IRIS_INDICES
        ])
        
        # Calculate eye centers
        left_eye_center = left_eye_landmarks.mean(axis=0)
        right_eye_center = right_eye_landmarks.mean(axis=0)
        
        # Calculate iris centers
        left_iris_center = left_iris.mean(axis=0)
        right_iris_center = right_iris.mean(axis=0)
        
        # Calculate gaze direction
        left_gaze_vector = left_iris_center - left_eye_center
        right_gaze_vector = right_iris_center - right_eye_center
        
        # Calculate if looking at camera
        # Assuming camera is at center of frame
        camera_center = np.array([w/2, h/2])
        
        # Calculate gaze angle
        left_gaze_angle = np.arctan2(left_gaze_vector[1], left_gaze_vector[0])
        right_gaze_angle = np.arctan2(right_gaze_vector[1], right_gaze_vector[0])
        
        # Normalize angle to 0-100 score
        # Direct eye contact would have small angles
        avg_angle = (abs(left_gaze_angle) + abs(right_gaze_angle)) / 2
        eye_contact_score = max(0, 100 - (avg_angle * 100))
        
        return float(eye_contact_score)
    
    def _calculate_head_movement(self, face_landmarks):
        """Calculate head movement score"""
        # Get nose tip and forehead points for orientation
        nose_tip = np.array([
            face_landmarks.landmark[1].x,
            face_landmarks.landmark[1].y,
            face_landmarks.landmark[1].z
        ])
        
        forehead = np.array([
            face_landmarks.landmark[10].x,
            face_landmarks.landmark[10].y,
            face_landmarks.landmark[10].z
        ])
        
        # Calculate head vector
        head_vector = forehead - nose_tip
        
        # Calculate movement from neutral position
        # Neutral head vector would be approximately [0, -0.1, 0]
        neutral_vector = np.array([0, -0.1, 0])
        
        # Calculate angle between vectors
        cos_angle = np.dot(head_vector, neutral_vector) / (
            np.linalg.norm(head_vector) * np.linalg.norm(neutral_vector)
        )
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        # Convert to score (smaller angle = better posture)
        head_movement_score = max(0, 100 - (angle * 100))
        
        return float(head_movement_score)
    
    def _calculate_posture(self, pose_landmarks):
        """Calculate posture score"""
        # Get key points
        left_shoulder = np.array([
            pose_landmarks.landmark[11].x,
            pose_landmarks.landmark[11].y
        ])
        
        right_shoulder = np.array([
            pose_landmarks.landmark[12].x,
            pose_landmarks.landmark[12].y
        ])
        
        left_hip = np.array([
            pose_landmarks.landmark[23].x,
            pose_landmarks.landmark[23].y
        ])
        
        right_hip = np.array([
            pose_landmarks.landmark[24].x,
            pose_landmarks.landmark[24].y
        ])
        
        # Calculate shoulder alignment
        shoulder_slope = abs(right_shoulder[1] - left_shoulder[1])
        
        # Calculate hip alignment
        hip_slope = abs(right_hip[1] - left_hip[1])
        
        # Calculate spine alignment (shoulder to hip)
        left_spine_alignment = abs(left_hip[0] - left_shoulder[0])
        right_spine_alignment = abs(right_hip[0] - right_shoulder[0])
        
        # Calculate posture score
        alignment_score = 100 - (shoulder_slope * 1000 + hip_slope * 1000)
        spine_score = 100 - ((left_spine_alignment + right_spine_alignment) * 500)
        
        posture_score = (alignment_score + spine_score) / 2
        
        return float(max(0, min(100, posture_score)))
    
    def _detect_emotion(self, frame):
        """Detect emotion from facial expression"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Resize for emotion model
        face_roi = cv2.resize(gray, (48, 48))
        face_roi = face_roi / 255.0
        face_roi = face_roi.reshape(1, 48, 48, 1)
        
        # Predict emotion
        predictions = self.emotion_model.predict(face_roi, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        emotion = self.emotion_labels[emotion_idx]
        confidence = float(predictions[0][emotion_idx])
        
        return emotion, confidence
    
    def get_summary_metrics(self):
        """Get summary metrics from history"""
        if not self.eye_contact_history:
            return {}
        
        return {
            'avg_eye_contact': np.mean(list(self.eye_contact_history)),
            'avg_head_movement': np.mean(list(self.head_movement_history)),
            'dominant_emotion': max(set(self.emotion_history), key=list(self.emotion_history).count),
            'eye_contact_consistency': np.std(list(self.eye_contact_history))
        }