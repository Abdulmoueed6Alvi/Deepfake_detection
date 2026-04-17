import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib

class SpatialStreamNetwork:
    """
    Spatial Stream: Extracts visual features (edges, textures, colors)
    Simulates Xception/EfficientNet-B0 behavior using traditional ML features
    """
    
    def __init__(self, input_size=256*256):
        self.input_size = input_size
        self.model = MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            max_iter=100,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_features(self, spatial_data):
        """Extract spatial features from batch"""
        features_list = []
        
        for spatial in spatial_data:
            img = spatial['image'].flatten()
            edges = spatial['edges'].flatten()
            hist = spatial['histogram']
            
            # Combine all spatial features
            combined = np.concatenate([
                img[:1000],  # Sample from image
                edges[:1000],  # Sample from edges
                hist  # Histogram features
            ])
            
            features_list.append(combined)
        
        return np.array(features_list)
    
    def train(self, X, y):
        """Train spatial stream"""
        print("Training Spatial Stream Network...")
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        train_score = self.model.score(X_scaled, y)
        print(f"  Spatial Stream Training Accuracy: {train_score:.4f}")
        return train_score
    
    def predict(self, X):
        """Predict with spatial stream"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict probabilities with spatial stream"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


class FrequencyStreamNetwork:
    """
    Frequency Stream: Extracts frequency domain artifacts (DCT, FFT patterns)
    Detects invisible GAN fingerprints using Fourier analysis
    """
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=50,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_features(self, frequency_data):
        """Extract frequency domain features"""
        features_list = []
        
        for freq in frequency_data:
            # Use statistical features from frequency domain
            stats = freq['stats']
            
            # Get DCT features
            dct_flat = np.abs(freq['dct']).flatten()[:1000]
            
            # Get FFT magnitude features
            mag_flat = freq['magnitude'].flatten()[:1000]
            
            # Combine frequency domain features
            combined = np.concatenate([
                [stats['dct_mean'], stats['dct_std'], 
                 stats['fft_mean'], stats['fft_std'],
                 stats['phase_mean']],
                dct_flat,
                mag_flat
            ])
            
            features_list.append(combined)
        
        return np.array(features_list)
    
    def train(self, X, y):
        """Train frequency stream"""
        print("Training Frequency Stream Network...")
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        train_score = self.model.score(X_scaled, y)
        print(f"  Frequency Stream Training Accuracy: {train_score:.4f}")
        return train_score
    
    def predict(self, X):
        """Predict with frequency stream"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict probabilities with frequency stream"""
        if not self.is_fitted:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


class FusionNetwork:
    """
    Fusion Layer: Combines predictions from both streams
    Ensemble voting with weighted confidence scores
    """
    
    def __init__(self, spatial_weight=0.5, frequency_weight=0.5):
        self.spatial_weight = spatial_weight
        self.frequency_weight = frequency_weight
        self.ensemble_model = GradientBoostingClassifier(
            n_estimators=50,
            max_depth=5,
            random_state=42
        )
        self.is_fitted = False
    
    def fuse_predictions(self, spatial_proba, frequency_proba):
        """
        Fuse predictions from both streams using weighted average
        spatial_proba: (batch_size, 2) - probabilities from spatial stream
        frequency_proba: (batch_size, 2) - probabilities from frequency stream
        """
        # Weighted fusion of confidence scores
        fused_proba = (
            self.spatial_weight * spatial_proba +
            self.frequency_weight * frequency_proba
        )
        
        return fused_proba
    
    def train(self, spatial_proba, frequency_proba, y):
        """Train fusion layer using ensemble"""
        print("Training Fusion Network...")
        
        # Combine stream outputs as features for ensemble
        X_ensemble = np.hstack([spatial_proba, frequency_proba])
        
        self.ensemble_model.fit(X_ensemble, y)
        self.is_fitted = True
        
        train_score = self.ensemble_model.score(X_ensemble, y)
        print(f"  Ensemble Model Training Accuracy: {train_score:.4f}")
        return train_score
    
    def predict(self, spatial_proba, frequency_proba):
        """Predict using ensemble"""
        if not self.is_fitted:
            raise ValueError("Fusion model not trained yet")
        
        X_ensemble = np.hstack([spatial_proba, frequency_proba])
        return self.ensemble_model.predict(X_ensemble)
    
    def predict_proba(self, spatial_proba, frequency_proba):
        """Predict probabilities using ensemble"""
        if not self.is_fitted:
            raise ValueError("Fusion model not trained yet")
        
        X_ensemble = np.hstack([spatial_proba, frequency_proba])
        return self.ensemble_model.predict_proba(X_ensemble)


class TwoStreamNetwork:
    """
    Complete Two-Stream Deepfake Detection Network
    Combines Spatial and Frequency analysis with fusion layer
    """
    
    def __init__(self):
        self.spatial_stream = SpatialStreamNetwork()
        self.frequency_stream = FrequencyStreamNetwork()
        self.fusion = FusionNetwork(spatial_weight=0.5, frequency_weight=0.5)
        self.is_trained = False
    
    def train(self, batch_data):
        """Train all components"""
        print("\n" + "="*60)
        print("TRAINING TWO-STREAM DEEPFAKE DETECTION NETWORK")
        print("="*60 + "\n")
        
        # Extract features from batch data
        spatial_features = self.spatial_stream.extract_features(batch_data['spatial'])
        frequency_features = self.frequency_stream.extract_features(batch_data['frequency'])
        labels = batch_data['labels']
        
        # Train individual streams
        spatial_acc = self.spatial_stream.train(spatial_features, labels)
        frequency_acc = self.frequency_stream.train(frequency_features, labels)
        
        # Get probabilities for fusion training
        spatial_proba = self.spatial_stream.predict_proba(spatial_features)
        frequency_proba = self.frequency_stream.predict_proba(frequency_features)
        
        # Train fusion layer
        fusion_acc = self.fusion.train(spatial_proba, frequency_proba, labels)
        
        self.is_trained = True
        
        print(f"\n{'Individual Stream Accuracies:':60}")
        print(f"  - Spatial Stream:     {spatial_acc:.4f}")
        print(f"  - Frequency Stream:   {frequency_acc:.4f}")
        print(f"  - Fused Ensemble:     {fusion_acc:.4f}")
        
        return {
            'spatial': spatial_acc,
            'frequency': frequency_acc,
            'ensemble': fusion_acc
        }
    
    def predict(self, batch_data):
        """Make predictions on batch"""
        if not self.is_trained:
            raise ValueError("Network not trained yet")
        
        spatial_features = self.spatial_stream.extract_features(batch_data['spatial'])
        frequency_features = self.frequency_stream.extract_features(batch_data['frequency'])
        
        # Get predictions and probabilities from both streams
        spatial_proba = self.spatial_stream.predict_proba(spatial_features)
        frequency_proba = self.frequency_stream.predict_proba(frequency_features)
        
        # Final ensemble prediction
        ensemble_pred = self.fusion.predict(spatial_proba, frequency_proba)
        ensemble_proba = self.fusion.predict_proba(spatial_proba, frequency_proba)
        
        return {
            'spatial_pred': self.spatial_stream.predict(spatial_features),
            'frequency_pred': self.frequency_stream.predict(frequency_features),
            'ensemble_pred': ensemble_pred,
            'spatial_proba': spatial_proba,
            'frequency_proba': frequency_proba,
            'ensemble_proba': ensemble_proba
        }
    
    def save(self, model_dir):
        """Save trained models"""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        joblib.dump(self.spatial_stream, os.path.join(model_dir, 'spatial_stream.pkl'))
        joblib.dump(self.frequency_stream, os.path.join(model_dir, 'frequency_stream.pkl'))
        joblib.dump(self.fusion, os.path.join(model_dir, 'fusion_network.pkl'))
        print(f"Models saved to {model_dir}")
    
    def load(self, model_dir):
        """Load trained models"""
        import os
        
        self.spatial_stream = joblib.load(os.path.join(model_dir, 'spatial_stream.pkl'))
        self.frequency_stream = joblib.load(os.path.join(model_dir, 'frequency_stream.pkl'))
        self.fusion = joblib.load(os.path.join(model_dir, 'fusion_network.pkl'))
        self.is_trained = True
        print(f"Models loaded from {model_dir}")
