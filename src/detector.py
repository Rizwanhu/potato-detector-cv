import cv2
import numpy as np


class PotatoDetector:
    def __init__(self, config: dict):
        self.min_area = config.get('min_potato_area', 500)
        self.max_area = config.get('max_potato_area', 50000)
        self.min_circularity = config.get('min_circularity', 0.3)

        # Background subtractor - MOG2 for moving object detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=False,
            history=100,
            varThreshold=50
        )

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Apply preprocessing for faster detection."""
        # Apply ROI if configured
        roi = frame
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Gaussian blur to reduce noise
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        return blur

    def apply_background_subtraction(self, frame: np.ndarray) -> np.ndarray:
        """Apply MOG2 background subtraction."""
        fg_mask = self.bg_subtractor.apply(frame)
        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        return fg_mask

    def detect_potatoes(self, fg_mask: np.ndarray) -> list:
        """Find potato contours in the foreground mask."""
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        potatoes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)

            # Filter by area
            if area < self.min_area or area > self.max_area:
                continue

            # Check circularity (potatoes are roughly circular)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < self.min_circularity:
                continue

            # Get bounding box
            x, y, w, h = cv2.boundingRect(cnt)
            potatoes.append({
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'area': area,
                'center': (x + w // 2, y + h // 2)
            })

        return potatoes

    def detect(self, frame: np.ndarray) -> list:
        """Main detection pipeline."""
        preprocessed = self.preprocess(frame)
        fg_mask = self.apply_background_subtraction(preprocessed)
        potatoes = self.detect_potatoes(fg_mask)
        return potatoes, fg_mask