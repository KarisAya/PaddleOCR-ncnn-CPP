import cv2
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoModelForTextRecognition

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models"
