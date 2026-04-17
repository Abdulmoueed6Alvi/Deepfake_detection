import os
import sys
import uuid
import numpy as np
import cv2
from flask import Flask, request, render_template, redirect, url_for, flash
import requests
import base64

# Make src directory importable for joblib unpickle (two_stream_network module path)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import two_stream_network
from data_loader import DeepfakeDataLoader
from two_stream_network import TwoStreamNetwork

app = Flask(__name__)
app.secret_key = 'deepfake-secret-key-123'

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'mp4', 'mov', 'avi', 'mkv'}

model = TwoStreamNetwork()

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_or_train_model():
    if os.path.exists(os.path.join(MODEL_DIR, 'spatial_stream.pkl')):
        model.load(MODEL_DIR)
        return model

    # Train quickly on synthetic data from existing files
    # If no synthetic data exists, generate it automatically
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    if not os.path.exists(os.path.join(data_dir, 'real')):
        # Generate a small dataset if missing
        loader = DeepfakeDataLoader(data_dir=data_dir, img_size=128, num_samples=100)
        loader.generate_synthetic_data()
    else:
        loader = DeepfakeDataLoader(data_dir=data_dir, img_size=128, num_samples=100)
        loader.real_images = [os.path.join(data_dir, 'real', f) for f in sorted(os.listdir(os.path.join(data_dir, 'real')))]
        loader.fake_images = [os.path.join(data_dir, 'fake', f) for f in sorted(os.listdir(os.path.join(data_dir, 'fake')))]

    batches = loader.load_batch(batch_size=32)
    
    # Train on multiple batches for better learning
    for i in range(min(5, len(batches))):  # Train on up to 5 batches
        train_batch = {
            'spatial': batches[i]['spatial'],
            'frequency': batches[i]['frequency'],
            'labels': batches[i]['labels']
        }
        model.train(train_batch)
    
    model.save(MODEL_DIR)
    return model


def extract_frame_from_video(video_path, img_output_path):
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    if not success:
        raise ValueError('Unable to read frame from video')
    cv2.imwrite(img_output_path, frame)
    return img_output_path


def predict_image(image_path):
    loader = DeepfakeDataLoader(data_dir=os.path.join(os.path.dirname(__file__), 'data'), img_size=128, num_samples=0)
    spatial_features = [loader.extract_spatial_features(image_path)]
    frequency_features = [loader.extract_frequency_features(image_path)]

    batch_data = {
        'spatial': spatial_features,
        'frequency': frequency_features,
        'labels': np.array([0])
    }

    prediction = model.predict(batch_data)
    ensemble_pred = int(prediction['ensemble_pred'][0])
    proba = float(prediction['ensemble_proba'][0][1])

    # Get all analysis scores first
    symmetry_analysis, symmetry_score = analyze_facial_symmetry(image_path)
    texture_analysis, texture_score = analyze_skin_texture(image_path)
    lighting_analysis, lighting_score = analyze_lighting_consistency(image_path)
    boundary_analysis, boundary_score = analyze_object_boundaries(image_path)
    gan_analysis, gan_score = analyze_gan_fingerprints(image_path)
    reverse_search_analysis, reverse_score = reverse_image_search_placeholder(image_path)
    deepai_analysis, deepai_score = analyze_with_deepai(image_path)
    
    # Calculate AI suspicion score (0-100)
    ai_suspicion_score = 0
    
    # Neural network contribution (if < 90% confident it's real)
    if proba < 0.9:
        ai_suspicion_score += (1 - proba) * 40  # Max 40 points
    
    # Facial symmetry (high symmetry is suspicious)
    if symmetry_score > 85:
        ai_suspicion_score += min(25, (symmetry_score - 85) * 0.5)
    
    # Skin texture (very smooth skin is suspicious)
    if texture_score < 25:
        ai_suspicion_score += min(20, (25 - texture_score) * 0.8)
    
    # Lighting consistency (inconsistent lighting is suspicious)
    if "AI indicator" in lighting_analysis:
        ai_suspicion_score += 15
    
    # Object boundaries (blended boundaries are suspicious)
    if "AI indicator" in boundary_analysis:
        ai_suspicion_score += 15
    
    # GAN fingerprints (any GAN detection is highly suspicious)
    if gan_score > 50:
        ai_suspicion_score += min(30, gan_score * 0.6)
    
    # DeepAI detector (strong external validation)
    if deepai_score > 60:
        ai_suspicion_score += min(35, deepai_score * 0.5)
    
    # Reverse search indicators
    if reverse_score > 50:
        ai_suspicion_score += 10
    
    # Decision logic: Only classify as fake if strong evidence
    if ai_suspicion_score > 60:  # Require strong evidence (>60/100)
        ensemble_pred = 0  # Fake
        proba = max(0.01, 1 - (ai_suspicion_score / 100))
        detection_reason = f"Strong AI indicators detected (Score: {ai_suspicion_score:.1f}/100)"
    elif ai_suspicion_score > 30:  # Moderate suspicion
        # Keep original prediction but note suspicion
        detection_reason = f"Moderate AI suspicion (Score: {ai_suspicion_score:.1f}/100) - Manual review recommended"
    else:
        detection_reason = f"Low AI indicators (Score: {ai_suspicion_score:.1f}/100) - Appears authentic"

    # Calculate quality score
    quality_score = calculate_quality_score(image_path, frequency_features[0])
    
    # Detect content type
    content_type = detect_content_type(image_path)

    return ensemble_pred, proba, quality_score, content_type, symmetry_analysis, texture_analysis, lighting_analysis, boundary_analysis, gan_analysis, reverse_search_analysis, deepai_analysis, detection_reason


def calculate_quality_score(image_path, freq_features):
    """Calculate image quality score based on various metrics"""
    img = cv2.imread(image_path)
    
    # Sharpness using Laplacian variance
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Brightness
    brightness = np.mean(gray)
    
    # Contrast
    contrast = gray.std()
    
    # Frequency domain quality (high frequency content)
    freq_quality = freq_features['stats']['fft_std'] * 100
    
    # Normalize and combine scores
    sharpness_score = min(100, sharpness / 500 * 100)  # Normalize sharpness
    brightness_score = 100 - abs(brightness - 128) / 128 * 100  # Optimal around 128
    contrast_score = min(100, contrast / 50 * 100)  # Normalize contrast
    freq_score = min(100, freq_quality)
    
    # Weighted average
    quality = (sharpness_score * 0.4 + brightness_score * 0.2 + contrast_score * 0.2 + freq_score * 0.2)
    
    return round(quality, 1)


def detect_content_type(image_path):
    """Detect the main content type of the image"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Load Haar cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        return "👤 Person (Face Detected)"
    
    # Check for text/document (high contrast, low color variance)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color_variance = np.var(hsv[:, :, 0]) + np.var(hsv[:, :, 1]) + np.var(hsv[:, :, 2])
    
    # Edge density for text detection
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / (img.shape[0] * img.shape[1])
    
    if edge_density > 0.1 and color_variance < 1000:
        return "📄 Document/Page (Text Detected)"
    
    # Color analysis for nature/artificial
    avg_color = np.mean(img, axis=(0, 1))
    green_ratio = avg_color[1] / (np.sum(avg_color) + 1)  # Green channel ratio
    
    if green_ratio > 0.35:
        return "🌿 Nature/Landscape (High Green Content)"
    
    # Check for logos (high contrast, geometric shapes)
    if edge_density > 0.05 and color_variance > 2000:
        return "🏷️ Logo/Graphic (Geometric Patterns)"
    
    # Default
    return "🖼️ General Image"


def analyze_facial_symmetry(image_path):
    """Analyze facial symmetry for potential AI generation indicators"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) == 0:
        return "No face detected", 0
    
    # Take the largest face
    face = max(faces, key=lambda x: x[2] * x[3])
    x, y, w, h = face
    
    # Extract face region
    face_img = gray[y:y+h, x:x+w]
    
    # Split into left and right halves
    mid = w // 2
    left_half = face_img[:, :mid]
    right_half = cv2.flip(face_img[:, mid:], 1)  # Flip right half horizontally
    
    # Resize to same size if needed
    if left_half.shape[1] > right_half.shape[1]:
        left_half = left_half[:, :right_half.shape[1]]
    elif right_half.shape[1] > left_half.shape[1]:
        right_half = right_half[:, :left_half.shape[1]]
    
    # Calculate symmetry score using MSE
    mse = np.mean((left_half - right_half) ** 2)
    symmetry_score = max(0, 100 - mse / 10)  # Lower MSE = higher symmetry
    
    if symmetry_score > 85:
        return f"High symmetry ({symmetry_score:.1f}%) - Potential AI indicator", symmetry_score
    elif symmetry_score > 70:
        return f"Moderate symmetry ({symmetry_score:.1f}%)", symmetry_score
    else:
        return f"Natural asymmetry ({symmetry_score:.1f}%)", symmetry_score


def analyze_skin_texture(image_path):
    """Analyze skin texture for smoothness and imperfections"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) == 0:
        return "No face detected", 0
    
    # Take the largest face
    face = max(faces, key=lambda x: x[2] * x[3])
    x, y, w, h = face
    
    # Extract face region
    face_img = gray[y:y+h, x:x+w]
    
    # Apply bilateral filter to smooth skin
    smoothed = cv2.bilateralFilter(face_img, 9, 75, 75)
    
    # Calculate texture variance
    texture_diff = cv2.absdiff(face_img, smoothed)
    texture_variance = np.var(texture_diff)
    
    # Analyze for pores/wrinkles (high frequency details)
    kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
    edges = cv2.filter2D(face_img, -1, kernel)
    edge_density = np.sum(edges > 30) / (face_img.shape[0] * face_img.shape[1])
    
    # Smoothness score (lower variance = smoother skin = potential AI)
    smoothness_score = min(100, texture_variance * 10)
    
    if smoothness_score < 20:
        return f"Overly smooth skin ({smoothness_score:.1f}) - AI indicator", smoothness_score
    elif smoothness_score < 50:
        return f"Moderately smooth ({smoothness_score:.1f})", smoothness_score
    else:
        return f"Natural texture ({smoothness_score:.1f})", smoothness_score


def analyze_lighting_consistency(image_path):
    """Analyze lighting and shadow consistency"""
    img = cv2.imread(image_path)
    
    # Convert to grayscale for gradient analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Calculate gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Calculate gradient magnitude and direction
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    direction = np.arctan2(grad_y, grad_x)
    
    # Analyze shadow consistency (areas with low intensity)
    _, shadows = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    shadow_regions = cv2.findContours(shadows.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    
    # Check for inconsistent shadow directions
    if len(shadow_regions) > 0:
        # Calculate average gradient in shadow regions
        shadow_gradients = []
        for contour in shadow_regions[:5]:  # Check first 5 shadows
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 255, -1)
            avg_grad_x = np.mean(grad_x[mask > 0])
            avg_grad_y = np.mean(grad_y[mask > 0])
            shadow_gradients.append((avg_grad_x, avg_grad_y))
        
        # Check consistency of shadow directions
        if len(shadow_gradients) > 1:
            directions = [np.arctan2(gy, gx) for gx, gy in shadow_gradients]
            direction_variance = np.var(directions)
            
            if direction_variance > 1.0:  # High variance = inconsistent
                return "Inconsistent shadow directions - AI indicator", 30
            else:
                return "Consistent lighting", 80
        else:
            return "Limited shadow analysis", 50
    else:
        return "No significant shadows detected", 60


def analyze_object_boundaries(image_path):
    """Analyze object boundaries and edge quality"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect edges
    edges = cv2.Canny(gray, 100, 200)
    
    # Analyze edge continuity and quality
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    eroded = cv2.erode(dilated, kernel, iterations=1)
    
    # Calculate edge quality metrics
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    edge_continuity = np.sum(np.abs(dilated - eroded)) / np.sum(edges > 0) if np.sum(edges > 0) > 0 else 0
    
    # Check for unnatural patterns
    # Look for perfectly straight lines or regular patterns
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=50, maxLineGap=10)
    straight_lines = len(lines) if lines is not None else 0
    
    # Analyze boundary quality
    if edge_continuity > 0.3:
        boundary_quality = "Blended boundaries - AI indicator"
        score = 40
    elif straight_lines > 10:
        boundary_quality = "Geometric patterns detected"
        score = 50
    elif edge_density > 0.15:
        boundary_quality = "Detailed edges - likely real"
        score = 90
    else:
        boundary_quality = "Natural boundaries"
        score = 70
    
    return boundary_quality, score


def analyze_gan_fingerprints(image_path):
    """Analyze frequency domain for GAN-specific artifacts and fingerprints"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # FFT analysis for GAN fingerprints
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude_spectrum = np.abs(fft_shift)
    phase_spectrum = np.angle(fft_shift)
    
    # Log scale for better visualization
    magnitude_log = np.log1p(magnitude_spectrum)
    
    # Detect common GAN artifacts
    
    # 1. Grid-like patterns (common in some GANs)
    h, w = magnitude_log.shape
    center_region = magnitude_log[h//2-32:h//2+32, w//2-32:w//2+32]
    
    # Check for periodic patterns in frequency domain
    grid_score = detect_grid_patterns(center_region)
    
    # 2. Spectral artifacts (unnatural frequency distributions)
    spectral_score = analyze_spectral_artifacts(magnitude_log)
    
    # 3. Phase coherence analysis
    phase_coherence = analyze_phase_coherence(phase_spectrum)
    
    # 4. High-frequency noise patterns
    noise_score = analyze_high_frequency_noise(magnitude_log)
    
    # Combine scores
    gan_probability = (grid_score + spectral_score + (1 - phase_coherence) + noise_score) / 4 * 100
    
    # Identify potential GAN type based on patterns
    gan_type = identify_gan_type(grid_score, spectral_score, phase_coherence, noise_score)
    
    if gan_probability > 70:
        return f"High GAN probability ({gan_probability:.1f}%) - {gan_type}", gan_probability
    elif gan_probability > 40:
        return f"Moderate GAN indicators ({gan_probability:.1f}%) - {gan_type}", gan_probability
    else:
        return f"Low GAN indicators ({gan_probability:.1f}%)", gan_probability


def detect_grid_patterns(center_region):
    """Detect grid-like patterns common in GAN outputs"""
    # Look for regular patterns in frequency domain
    h, w = center_region.shape
    
    # Calculate autocorrelation
    autocorr = cv2.matchTemplate(center_region.astype(np.float32), 
                                center_region.astype(np.float32), 
                                cv2.TM_CCORR_NORMED)
    
    # Check for periodic peaks
    peaks = np.sum(autocorr > 0.8)
    grid_score = min(1.0, peaks / 100.0)  # Normalize
    
    return grid_score


def analyze_spectral_artifacts(magnitude_log):
    """Analyze for unnatural spectral distributions"""
    # Check for artifacts in different frequency bands
    h, w = magnitude_log.shape
    
    # Low frequency analysis
    low_freq = magnitude_log[h//2-16:h//2+16, w//2-16:w//2+16]
    low_var = np.var(low_freq)
    
    # Mid frequency analysis  
    mid_freq = magnitude_log[h//2-64:h//2+64, w//2-64:w//2+64]
    mid_var = np.var(mid_freq)
    
    # High frequency analysis
    high_freq = magnitude_log[h//2-128:h//2+128, w//2-128:w//2+128]
    high_var = np.var(high_freq)
    
    # GANs often have unnatural variance distributions
    spectral_ratio = (mid_var / (low_var + 1)) * (high_var / (mid_var + 1))
    spectral_score = min(1.0, spectral_ratio / 10.0)
    
    return spectral_score


def analyze_phase_coherence(phase_spectrum):
    """Analyze phase coherence (lower coherence may indicate GAN)"""
    # Calculate phase gradient consistency
    grad_x = np.gradient(phase_spectrum, axis=1)
    grad_y = np.gradient(phase_spectrum, axis=0)
    
    coherence = 1.0 / (1.0 + np.mean(np.abs(grad_x) + np.abs(grad_y)))
    return coherence


def analyze_high_frequency_noise(magnitude_log):
    """Analyze high-frequency noise patterns"""
    h, w = magnitude_log.shape
    
    # Extract high frequency region
    high_freq_region = magnitude_log[h//2-128:h//2+128, w//2-128:w//2+128]
    
    # Calculate noise statistics
    noise_std = np.std(high_freq_region)
    noise_mean = np.mean(high_freq_region)
    
    # GANs often have characteristic high-frequency noise
    noise_ratio = noise_std / (noise_mean + 1)
    noise_score = min(1.0, noise_ratio / 2.0)
    
    return noise_score


def identify_gan_type(grid_score, spectral_score, phase_coherence, noise_score):
    """Identify potential GAN architecture based on patterns"""
    scores = {
        'StyleGAN': grid_score * 0.8 + spectral_score * 0.6 + (1-phase_coherence) * 0.4,
        'DCGAN': spectral_score * 0.7 + noise_score * 0.6 + grid_score * 0.3,
        'WGAN': (1-phase_coherence) * 0.8 + noise_score * 0.5 + spectral_score * 0.4,
        'VAE-GAN': noise_score * 0.6 + spectral_score * 0.5 + grid_score * 0.2
    }
    
    best_gan = max(scores, key=scores.get)
    confidence = scores[best_gan]
    
    if confidence > 0.6:
        return f"Potential {best_gan} pattern"
    elif confidence > 0.3:
        return f"Possible {best_gan} characteristics"
    else:
        return "Unidentified GAN pattern"


def reverse_image_search_placeholder(image_path):
    """Placeholder for reverse image search functionality
    
    NOTE: Full reverse image search requires API integration with services like:
    - Google Reverse Image Search API
    - Bing Visual Search API
    - TinEye API
    - Custom implementation with image hashing databases
    
    This placeholder provides basic checks for common indicators.
    """
    # Note: Full implementation would require API integration
    # This is a basic placeholder that could be extended
    
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # Basic checks that could indicate previously seen images
    # In a real implementation, this would query search engines/APIs
    
    # Check for common image dimensions (indicating stock photos)
    common_sizes = [(1920, 1080), (1280, 720), (800, 600), (1024, 768), (1024, 1024)]
    is_common_size = (w, h) in common_sizes or (h, w) in common_sizes
    
    # Check for metadata (if available)
    has_metadata = False  # Would need PIL/Pillow for EXIF
    
    # Calculate image hash for duplicate detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (8, 8))
    avg_color = np.mean(resized)
    hash_binary = (resized > avg_color).flatten()
    image_hash = ''.join(['1' if bit else '0' for bit in hash_binary])
    
    # Placeholder results
    if is_common_size:
        return "⚠️ Common resolution detected - may be stock photo or widely used image (Full reverse search recommended)", 60
    else:
        return "✅ Unique resolution - less likely to be repurposed content", 20


def analyze_with_deepai(image_path):
    """Pre-screening with DeepAI AI Image Detector API"""
    try:
        # DeepAI API endpoint
        api_url = "https://api.deepai.org/api/ai-image-detector"
        
        # You'll need to get an API key from DeepAI (https://deepai.org/)
        # Sign up for free account and get API key
        api_key = "YOUR_DEEPAI_API_KEY"  # Replace with actual API key
        
        # Read and encode image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        
        # Prepare API request
        headers = {
            'api-key': api_key
        }
        
        files = {
            'image': image_data
        }
        
        # Make API call
        response = requests.post(api_url, headers=headers, data={'image': image_data})
        
        if response.status_code == 200:
            result = response.json()
            
            # DeepAI returns output with 'output' containing the result
            if 'output' in result:
                ai_score = result['output'].get('ai_score', 0.5)
                real_probability = 1 - ai_score
                
                if ai_score > 0.7:
                    return f"DeepAI: High AI probability ({ai_score:.2f})", ai_score * 100
                elif ai_score > 0.4:
                    return f"DeepAI: Moderate AI indicators ({ai_score:.2f})", ai_score * 100
                else:
                    return f"DeepAI: Low AI indicators ({ai_score:.2f})", ai_score * 100
            else:
                return "DeepAI: API response error", 50
        else:
            return f"DeepAI: API error ({response.status_code})", 50
            
    except Exception as e:
        # Fallback for demo - simulate DeepAI analysis
        print(f"DeepAI API call failed: {e}")
        return "DeepAI: Service unavailable (demo mode)", 30


@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('File name is empty')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = f"{uuid.uuid4().hex}_{file.filename}"
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)

            # If video, extract first frame
            ext = file.filename.rsplit('.', 1)[1].lower()
            if ext in {'mp4', 'mov', 'avi', 'mkv'}:
                img_path = os.path.join(UPLOAD_FOLDER, f"frame_{uuid.uuid4().hex}.png")
                try:
                    extract_frame_from_video(file_path, img_path)
                except Exception as e:
                    flash(f'Video processing failed: {str(e)}')
                    return redirect(request.url)
            else:
                img_path = file_path

            # Ensure model loaded/trained
            load_or_train_model()

            try:
                pred_label, prob, quality, content, symmetry, texture, lighting, boundary, gan, reverse, deepai, detection_reason = predict_image(img_path)
            except Exception as e:
                flash(f'Prediction failed: {str(e)}')
                return redirect(request.url)

            result_text = 'Fake' if pred_label == 0 else 'Real'
            confidence_text = f'{prob*100:.2f}% confidence'
            quality_text = f'Quality: {quality}%'
            content_text = f'Content: {content}'
            analysis_text = f'• {symmetry}<br>• {texture}<br>• {lighting}<br>• {boundary}<br>• {gan}<br>• {reverse}<br>• {deepai}<br>• <strong>Detection Reason: {detection_reason}</strong>'

            return render_template('index.html', result=result_text, confidence=confidence_text, quality=quality_text, content=content_text, analysis=analysis_text, filename=filename)

        flash('Unsupported file type')
        return redirect(request.url)

    return render_template('index.html')


if __name__ == '__main__':
    load_or_train_model()
    app.run(debug=True)
