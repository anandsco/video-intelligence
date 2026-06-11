"""Feature extractor with a robust fallback chain (VideoMAE -> ResNet50 -> Color Histograms)."""

import logging
from pathlib import Path
from typing import List
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try importing torch and transformers
HAS_TORCH = False
HAS_TRANSFORMERS = False

try:
    import torch
    import torchvision.transforms as T
    from torchvision.models import resnet50, ResNet50_Weights
    HAS_TORCH = True
except ImportError:
    logger.warning("PyTorch not installed. Falling back to CPU-based color histogram feature extraction.")

try:
    from transformers import AutoImageProcessor, VideoMAEModel
    HAS_TRANSFORMERS = True
except ImportError:
    logger.warning("Hugging Face transformers not installed. Falling back to ResNet50 or Histogram extractor.")


class VideoFeatureExtractor:
    def __init__(self) -> None:
        self.mode = "histogram"
        self.device = "cpu"
        
        # 1. Attempt VideoMAE
        if HAS_TORCH and HAS_TRANSFORMERS:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Initializing VideoMAE (MCG-NJU/videomae-base-finetuned-kinetics)...")
                self.processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
                self.model = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
                self.model.to(self.device)
                self.model.eval()
                self.mode = "videomae"
                logger.info("VideoMAE loaded successfully on device: %s", self.device)
                return
            except Exception as exc:
                logger.warning("Failed to initialize VideoMAE, falling back to ResNet50: %s", exc)

        # 2. Attempt ResNet50
        if HAS_TORCH:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Initializing ResNet50 feature extractor...")
                # Load weights with fallback to local cache or model hub
                weights = ResNet50_Weights.DEFAULT
                self.resnet_transform = weights.transforms()
                self.resnet_model = resnet50(weights=weights)
                # Remove final fully connected layer to get embeddings
                self.resnet_model = torch.nn.Sequential(*(list(self.resnet_model.children())[:-1]))
                self.resnet_model.to(self.device)
                self.resnet_model.eval()
                self.mode = "resnet50"
                logger.info("ResNet50 loaded successfully on device: %s", self.device)
                return
            except Exception as exc:
                logger.warning("Failed to initialize ResNet50, falling back to Color Histograms: %s", exc)

        # 3. Fall back to Color Histograms
        logger.info("Using Color Histogram feature extractor (96-dimensional).")
        self.mode = "histogram"

    def extract_window_features(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract features for a window of frames."""
        if not frames:
            return np.zeros(1)

        if self.mode == "videomae":
            try:
                # VideoMAE expects a list of RGB channel frames
                rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
                inputs = self.processor(rgb_frames, return_tensors="pt")
                # Shape should be [1, 16, 3, 224, 224]
                pixel_values = inputs["pixel_values"].to(self.device)
                with torch.no_grad():
                    outputs = self.model(pixel_values)
                # Mean pool the last hidden state
                emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                return emb
            except Exception as exc:
                logger.warning("VideoMAE extraction failed; falling back to frame mean: %s", exc)
                self.mode = "histogram"

        if self.mode == "resnet50":
            try:
                embs = []
                for frame in frames:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = T.ToPILImage()(rgb)
                    tensor = self.resnet_transform(pil_img).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        out = self.resnet_model(tensor)
                    # Shape [1, 2048, 1, 1] -> [2048]
                    embs.append(out.squeeze().cpu().numpy())
                return np.mean(embs, axis=0)
            except Exception as exc:
                logger.warning("ResNet50 extraction failed; falling back to Color Histograms: %s", exc)
                self.mode = "histogram"

        # Color Histogram Fallback (3 channels * 32 bins = 96 dimensions)
        hists = []
        for frame in frames:
            h_b = cv2.calcHist([frame], [0], None, [32], [0, 256])
            h_g = cv2.calcHist([frame], [1], None, [32], [0, 256])
            h_r = cv2.calcHist([frame], [2], None, [32], [0, 256])
            hist = np.concatenate([h_b, h_g, h_r]).squeeze()
            # Normalize
            norm = np.linalg.norm(hist) + 1e-6
            hists.append(hist / norm)
        return np.mean(hists, axis=0)

    def extract_video_features(self, frame_paths: List[Path], window_size: int = 16, stride: int = 8) -> np.ndarray:
        """Generate window embeddings across the video timeline. Shape [T, D]."""
        num_frames = len(frame_paths)
        if num_frames == 0:
            return np.empty((0, 0))

        embeddings = []
        # Sliding window over frame paths
        for start_idx in range(0, num_frames - window_size + 1, stride):
            window_paths = frame_paths[start_idx : start_idx + window_size]
            frames = []
            for path in window_paths:
                frame = cv2.imread(str(path))
                if frame is not None:
                    frames.append(frame)
            
            if len(frames) == window_size:
                emb = self.extract_window_features(frames)
                embeddings.append(emb)

        if not embeddings:
            # Fallback if video is shorter than window_size
            frames = []
            for path in frame_paths:
                frame = cv2.imread(str(path))
                if frame is not None:
                    frames.append(frame)
            if frames:
                embeddings.append(self.extract_window_features(frames))
            else:
                return np.empty((0, 0))

        return np.stack(embeddings)
