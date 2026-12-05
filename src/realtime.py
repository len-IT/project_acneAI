from collections import OrderedDict

import numpy as np
import torch
from torchvision.ops import box_iou

MATCH_IOU = 0.4
REFRESH_FRAMES = 15
BLEND = 0.5
MAX_SESSIONS = 8


class RealtimeSession:
    def __init__(self):
        self.boxes = np.zeros((0, 4), dtype=np.float32)
        self.probs = np.zeros((0, 0), dtype=np.float32)
        self.ages = np.zeros(0, dtype=np.int32)
        self.size = None

    def match(self, boxes, image_size):
        if self.size != image_size or len(self.boxes) == 0 or len(boxes) == 0:
            self.size = image_size
            return np.full(len(boxes), -1, dtype=np.int64)
        overlap = box_iou(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(self.boxes, dtype=torch.float32))
        best_iou, best_index = overlap.max(1)
        matched = best_index.numpy().astype(np.int64)
        matched[best_iou.numpy() < MATCH_IOU] = -1
        return matched

    def resolve(self, boxes, image_size, classify):
        matched = self.match(boxes, image_size)
        reusable = np.array([index >= 0 and self.ages[index] < REFRESH_FRAMES for index in matched], dtype=bool)
        pending = np.flatnonzero(~reusable)
        fresh = classify(boxes[pending]) if len(pending) else np.zeros((0, 0), dtype=np.float32)
        width = fresh.shape[1] if len(pending) else self.probs.shape[1]
        probs = np.zeros((len(boxes), width), dtype=np.float32)
        ages = np.zeros(len(boxes), dtype=np.int32)
        for row, index in enumerate(matched):
            if reusable[row]:
                probs[row] = self.probs[index]
                ages[row] = self.ages[index] + 1
        for position, row in enumerate(pending):
            previous = matched[row]
            probs[row] = fresh[position] if previous < 0 else BLEND * fresh[position] + (1 - BLEND) * self.probs[previous]
        self.boxes, self.probs, self.ages = np.asarray(boxes, dtype=np.float32), probs, ages
        return probs, int(len(pending))


class RealtimeSessions:
    def __init__(self):
        self.sessions = OrderedDict()

    def get(self, key):
        if key not in self.sessions:
            self.sessions[key] = RealtimeSession()
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        self.sessions.move_to_end(key)
        return self.sessions[key]
