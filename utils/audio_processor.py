import numpy as np
import librosa
import tensorflow as tf
from keras.models import load_model
import noisereduce as nr
import soundfile as sf

class AudioProcessor:
    def __init__(self):
        # Load pre-trained models
        self.confidence_model = load_model('models/audio_confidence_model.h5')
        self.audio_model = load_model('models/audio_model.h5')
        self.sample_rate = 16000
        
    def extract_features(self, audio_data):
        """Extract audio features in real-time"""
        # Convert bytes to numpy array
        audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        
        # Normalize
        audio_array = audio_array / np.max(np.abs(audio_array))
        
        # Extract features
        mfccs = librosa.feature.mfcc(y=audio_array, sr=self.sample_rate, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=audio_array, sr=self.sample_rate)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio_array, sr=self.sample_rate)
        
        # Pad or truncate to fixed size
        target_frames = 100
        mfccs = self._pad_or_truncate(mfccs, target_frames)
        chroma = self._pad_or_truncate(chroma, target_frames)
        spectral_contrast = self._pad_or_truncate(spectral_contrast, target_frames)
        
        # Combine features
        features = np.concatenate([
            mfccs.flatten(),
            chroma.flatten(),
            spectral_contrast.flatten()
        ])
        
        return features
    
    def extract_features_from_file(self, filepath):
        """Extract features from audio file"""
        audio, sr = librosa.load(filepath, sr=self.sample_rate)
        
        # Noise reduction
        audio = nr.reduce_noise(y=audio, sr=sr)
        
        # Extract comprehensive features
        features = {}
        
        # MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        
        # Pitch and tone
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        features['pitch_mean'] = np.mean(pitches[pitches > 0])
        features['pitch_std'] = np.std(pitches[pitches > 0])
        
        # Energy and loudness
        rms = librosa.feature.rms(y=audio)
        features['energy_mean'] = np.mean(rms)
        features['energy_std'] = np.std(rms)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = np.mean(zcr)
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        
        # Tempo and rhythm
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        features['tempo'] = tempo[0] if len(tempo) > 0 else 0
        
        # Voice quality metrics
        features['clarity'] = self._calculate_clarity(audio, sr)
        features['pace'] = self._calculate_speech_pace(audio, sr)
        
        return features
    
    def predict_confidence(self, features):
        """Predict confidence score from audio features"""
        # Reshape features for model input
        features_reshaped = features.reshape(1, -1)
        
        # Pad if necessary
        if features_reshaped.shape[1] < 1000:
            padding = 1000 - features_reshaped.shape[1]
            features_reshaped = np.pad(features_reshaped, ((0, 0), (0, padding)), mode='constant')
        
        # Predict confidence
        confidence = self.confidence_model.predict(features_reshaped, verbose=0)
        return float(confidence[0][0])
    
    def analyze_speech_quality(self, audio_features):
        """Analyze speech quality metrics"""
        quality_score = 0
        
        # Clarity score (based on spectral features)
        if 'clarity' in audio_features:
            quality_score += audio_features['clarity'] * 0.4
        
        # Pace score (optimal is 150-200 words per minute equivalent)
        if 'pace' in audio_features:
            pace = audio_features['pace']
            if 150 <= pace <= 200:
                quality_score += 0.3
            else:
                quality_score += 0.1
        
        # Energy consistency
        if 'energy_std' in audio_features:
            energy_std = audio_features['energy_std']
            if energy_std < 0.1:  # Consistent energy
                quality_score += 0.3
        
        return min(quality_score * 100, 100)
    
    def detect_filler_words(self, transcription):
        """Detect filler words in transcription"""
        filler_words = ['um', 'uh', 'ah', 'er', 'like', 'you know', 'actually', 'basically']
        words = transcription.lower().split()
        
        filler_count = sum(1 for word in words if word in filler_words)
        total_words = len(words)
        
        filler_ratio = filler_count / total_words if total_words > 0 else 0
        filler_score = max(0, 100 - (filler_ratio * 1000))  # Penalize heavily for fillers
        
        return {
            'filler_count': filler_count,
            'filler_ratio': filler_ratio,
            'score': filler_score
        }
    
    def _pad_or_truncate(self, feature, target_frames):
        """Pad or truncate feature to target frames"""
        current_frames = feature.shape[1]
        
        if current_frames > target_frames:
            # Truncate
            return feature[:, :target_frames]
        elif current_frames < target_frames:
            # Pad
            padding = target_frames - current_frames
            return np.pad(feature, ((0, 0), (0, padding)), mode='constant')
        else:
            return feature
    
    def _calculate_clarity(self, audio, sr):
        """Calculate speech clarity"""
        # Use spectral rolloff as clarity indicator
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        clarity_score = np.mean(spectral_rolloff) / (sr / 2)  # Normalize
        
        return float(clarity_score)
    
    def _calculate_speech_pace(self, audio, sr):
        """Calculate speech pace (words per minute approximation)"""
        # Estimate pace from syllable rate
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]
        
        # Convert tempo to approximate words per minute
        # This is a simplified conversion
        pace = tempo * 2.5
        
        return float(pace)