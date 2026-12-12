"""Prediction plus Grad-CAM heatmap for one image."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import eval_tf


def predict_with_cam(model, image):
    image = image.convert("RGB")
    x = eval_tf(image).unsqueeze(0)

    feats = model.features(x)
    logits = model.classifier(torch.flatten(model.avgpool(feats), 1))
    probs = logits.softmax(1)[0]
    idx = int(probs.argmax())

    grads = torch.autograd.grad(logits[0, idx], feats)[0]
    cam = F.relu((grads.mean((2, 3), keepdim=True) * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    color = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * np.array(image) + 0.4 * color)
    return idx, probs.detach().numpy(), Image.fromarray(overlay)
