import numpy as np
from collections import deque


class PotatoTracker:
    def __init__(self, max_distance: int = 50, max_disappeared: int = 10):
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

        # Trackers: object_id -> {'center': (x, y), 'counted': bool, 'disappeared': int}
        self.trackers = {}
        self.next_id = 0
        self.counted_ids = set()

    def update(self, detections: list) -> list:
        """Update trackers with new detections."""
        if not detections:
            # Mark all current trackers as disappeared
            for obj_id in list(self.trackers.keys()):
                self.trackers[obj_id]['disappeared'] += 1
            return list(self.trackers.values())

        # If no trackers, create new ones
        if not self.trackers:
            for det in detections:
                self._create_tracker(det)
            return list(self.trackers.values())

        # Match detections to existing trackers
        matched, unmatched_dets, unmatched_trks = self._match_detections(detections)

        # Update matched trackers
        for det_idx, obj_id in matched:
            self.trackers[obj_id]['center'] = detections[det_idx]['center']
            self.trackers[obj_id]['disappeared'] = 0

        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            self._create_tracker(detections[det_idx])

        # Remove disappeared trackers
        for obj_id in list(self.trackers.keys()):
            if self.trackers[obj_id]['disappeared'] > self.max_disappeared:
                del self.trackers[obj_id]

        return list(self.trackers.values())

    def _create_tracker(self, detection: dict):
        """Create a new tracker for a detection."""
        obj_id = self.next_id
        self.next_id += 1
        self.trackers[obj_id] = {
            'center': detection['center'],
            'counted': False,
            'disappeared': 0
        }

    def _match_detections(self, detections: list):
        """Match detections to existing trackers using distance."""
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(self.trackers.keys())

        for obj_id in unmatched_trks:
            tracker = self.trackers[obj_id]
            tracker_center = tracker['center']

            # Find closest detection
            min_dist = float('inf')
            best_match_idx = None

            for det_idx in unmatched_dets:
                det_center = detections[det_idx]['center']
                dist = np.sqrt(
                    (tracker_center[0] - det_center[0]) ** 2 +
                    (tracker_center[1] - det_center[1]) ** 2
                )

                if dist < min_dist and dist < self.max_distance:
                    min_dist = dist
                    best_match_idx = det_idx

            if best_match_idx is not None:
                matched.append((best_match_idx, obj_id))
                unmatched_dets.remove(best_match_idx)

        return matched, unmatched_dets, unmatched_trks

    def get_newly_counted(self) -> int:
        """Return count of newly counted potatoes that crossed the line."""
        new_count = 0
        for obj_id, tracker in self.trackers.items():
            if not tracker['counted']:
                tracker['counted'] = True
                self.counted_ids.add(obj_id)
                new_count += 1
        return new_count

    def get_total_counted(self) -> int:
        """Return total number of potatoes counted."""
        return len(self.counted_ids)

    def reset_count(self):
        """Reset the count."""
        self.counted_ids = set()
        for obj_id in self.trackers:
            self.trackers[obj_id]['counted'] = False