import gradio as gr
import numpy as np
import torch
from PIL import Image
from model import build_model


try:
    import spaces
    gpu = spaces.GPU(duration=20)
except ImportError:
    def gpu(fn):
        return fn


THRESHOLD = 0.5
NAMES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
# Colors: Red, Green, Blue, Orange
COLORS = np.array([[230, 57, 70], [42, 157, 143], [69, 123, 255], [244, 162, 97]], dtype=np.float32)

# Mean and Std from your notebook
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

device = "cuda" if torch.cuda.is_available() else "cpu"


model = build_model()
model.load_state_dict(torch.load("weights.pt", map_location="cpu"))
model.to(device).eval()

# 4. Preprocessing (Matches your to_input function)
def preprocess(image):
    # Convert to grayscale, resize to 128x800
    gray = image.convert("L").resize((800, 128))
    # Convert to numpy, scale to [0, 1], and add batch + channel dims
    x = np.asarray(gray, dtype=np.float32) / 255.0
    x = torch.from_numpy(x)[None, None]
    # Expand to 3 channels and normalize
    x = x.expand(-1, 3, -1, -1)
    return (x - MEAN) / STD

# 5. Prediction and Painting
@gpu
def predict(image):
    x = preprocess(image).to(device)
    
    with torch.no_grad():
        s, c = model(x)
        probs = torch.sigmoid(s)[0].cpu().numpy()
        cls_probs = torch.sigmoid(c)[0].cpu().numpy()

    # Create RGB canvas
    gray_img = image.convert("L").resize((800, 128))
    canvas = np.stack([np.asarray(gray_img, dtype=np.float32)] * 3, axis=-1)
    
    for i in range(4):
        # The Gate: Only paint if classifier is > 0.5
        if cls_probs[i] > 0.5:
            hit = probs[i] > THRESHOLD
            canvas[hit] = 0.5 * canvas[hit] + 0.5 * COLORS[i]
            
    return Image.fromarray(canvas.astype(np.uint8))

# 6. Build Interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Surface Image"),
    outputs=gr.Image(label="Predicted Masks"),
    title="Industrial Surface Defect Segmentation",
    description="Upload an image. Overlay colors: 🔴 defect_a · 🟢 defect_b · 🔵 defect_c · 🟠 defect_d",
)

if __name__ == "__main__":
    demo.launch()