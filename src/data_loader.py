import os
import numpy as np
import cv2
from PIL import Image
import random
from scipy.fftpack import dct

class DeepfakeDataLoader:
    """
    Data loader for deepfake detection that creates synthetic training data
    with both spatial and frequency features.
    """
    
    def __init__(self, data_dir, img_size=256, num_samples=100):
        self.data_dir = data_dir
        self.img_size = img_size
        self.num_samples = num_samples
        self.real_images = []
        self.fake_images = []
        
    def generate_synthetic_data(self):
        """Generate synthetic real and fake images for training"""
        print(f"Generating {self.num_samples * 2} synthetic training images...")
        
        os.makedirs(os.path.join(self.data_dir, 'real'), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, 'fake'), exist_ok=True)
        
        for i in range(self.num_samples):
            # Generate real image (noise with natural frequency distribution)
            real_img = self._generate_real_image(i)
            real_path = os.path.join(self.data_dir, 'real', f'real_{i:04d}.png')
            cv2.imwrite(real_path, real_img)
            self.real_images.append(real_path)
            
            # Generate fake image (GAN-like artifacts in frequency domain)
            fake_img = self._generate_fake_image(i)
            fake_path = os.path.join(self.data_dir, 'fake', f'fake_{i:04d}.png')
            cv2.imwrite(fake_path, fake_img)
            self.fake_images.append(fake_path)
            
            if (i + 1) % 10 == 0:
                print(f"Generated {i + 1}/{self.num_samples} sample pairs")
        
        print(f"Data generation complete! Real: {len(self.real_images)}, Fake: {len(self.fake_images)}")
        return self.real_images, self.fake_images
    
    def _generate_real_image(self, seed):
        """Generate realistic looking image with natural frequency patterns"""
        random.seed(seed)
        np.random.seed(seed)
        
        # Create base image from Perlin-like noise
        img = np.random.randn(self.img_size, self.img_size, 3) * 30
        
        # Add smooth gradients (natural for faces)
        for c in range(3):
            gradient_x = np.linspace(0, 50, self.img_size)
            gradient_y = np.linspace(0, 50, self.img_size)
            grad = np.outer(gradient_y, gradient_x)
            img[:, :, c] += grad
        
        # Add some Gaussian blur for natural smoothness
        img = cv2.GaussianBlur(img.astype(np.uint8), (5, 5), 1.0)
        
        return np.clip(img, 0, 255).astype(np.uint8)
    
    def _generate_fake_image(self, seed):
        """Generate fake image with GAN-like frequency artifacts"""
        random.seed(seed + 1000)
        np.random.seed(seed + 1000)
        
        # Start with a base image
        img = np.random.randn(self.img_size, self.img_size, 3) * 30
        
        # Add unnatural periodic patterns (characteristic of GANs)
        x = np.arange(self.img_size)
        y = np.arange(self.img_size)
        X, Y = np.meshgrid(x, y)
        
        # Add artificial frequency patterns (GAN fingerprints)
        for c in range(3):
            periodic = 30 * np.sin(2 * np.pi * X / 32) * np.cos(2 * np.pi * Y / 32)
            img[:, :, c] += periodic
        
        # Add color blocks (compression artifacts)
        block_size = 8
        for i in range(0, self.img_size, block_size):
            for j in range(0, self.img_size, block_size):
                block = img[i:i+block_size, j:j+block_size]
                img[i:i+block_size, j:j+block_size] = np.mean(block) + np.random.randn(block_size, block_size, 3) * 5
        
        return np.clip(img, 0, 255).astype(np.uint8)
    
    def extract_spatial_features(self, img_path):
        """Extract spatial domain features from image"""
        img = cv2.imread(img_path)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Feature extraction: edge detection, texture, local patterns
        edges = cv2.Canny(img_gray, 100, 200)
        
        # Histogram features
        hist = cv2.calcHist([img_gray], [0], None, [32], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Prepare image for normalization
        img_normalized = img.astype(np.float32) / 255.0
        
        return {
            'image': img_normalized,
            'edges': edges.astype(np.float32) / 255.0,
            'histogram': hist
        }
    
    def extract_frequency_features(self, img_path):
        """Extract frequency domain features using DCT/FFT"""
        img = cv2.imread(img_path)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # DCT Transform
        dct_coeffs = dct(dct(img_gray.T, norm='ortho').T, norm='ortho')
        
        # FFT Transform
        fft_coeffs = np.fft.fft2(img_gray)
        magnitude_spectrum = np.abs(fft_coeffs)
        phase_spectrum = np.angle(fft_coeffs)
        
        # Log scale magnitude for better representation
        magnitude_spectrum = np.log1p(magnitude_spectrum)
        
        # Statistical features from frequency domain
        freq_stats = {
            'dct_mean': np.mean(np.abs(dct_coeffs)),
            'dct_std': np.std(np.abs(dct_coeffs)),
            'fft_mean': np.mean(magnitude_spectrum),
            'fft_std': np.std(magnitude_spectrum),
            'phase_mean': np.mean(phase_spectrum),
        }
        
        return {
            'dct': dct_coeffs.astype(np.float32),
            'magnitude': magnitude_spectrum.astype(np.float32),
            'phase': phase_spectrum.astype(np.float32),
            'stats': freq_stats
        }
    
    def load_batch(self, batch_size=32):
        """Load a batch of images with spatial and frequency features"""
        
        all_images = [(path, 1) for path in self.real_images] + \
                     [(path, 0) for path in self.fake_images]
        random.shuffle(all_images)
        
        batches = []
        for i in range(0, len(all_images), batch_size):
            batch = all_images[i:i+batch_size]
            
            spatial_features = []
            frequency_features = []
            labels = []
            
            for img_path, label in batch:
                spatial = self.extract_spatial_features(img_path)
                frequency = self.extract_frequency_features(img_path)
                
                spatial_features.append(spatial)
                frequency_features.append(frequency)
                labels.append(label)
            
            batches.append({
                'spatial': spatial_features,
                'frequency': frequency_features,
                'labels': np.array(labels)
            })
        
        return batches
