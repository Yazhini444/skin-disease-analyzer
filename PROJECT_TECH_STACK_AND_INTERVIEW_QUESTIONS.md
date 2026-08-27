# Skin Disease Detection & Healthcare Assistant
## Comprehensive Tech Stack, System Architecture & Interview Preparation Guide

---

## 1. Project Overview

This project is an **AI-powered Web Application for Skin Disease Classification and Health Support**. It allows users to either upload photos of skin conditions or capture real-time images using a webcam. The backend runs deep learning inference using a fine-tuned **MobileNetV2** Convolutional Neural Network (CNN) to classify conditions across 8 major disease classes (Bacterial, Fungal, Parasitic, and Viral) and provides confidence scores, medical information, and recommended treatments. Additionally, it features an integrated wellness chatbot.

---

## 2. Complete Technology Stack

### 1. Machine Learning & Deep Learning
- **TensorFlow (v2.x)**: Core computational framework used for deep learning model training, tensor operations, and inference execution.
- **Keras (v3.x) / tf.keras**: High-level deep learning API for building neural network layers (`Sequential`, `Dense`, `Dropout`, `Flatten`, `BatchNormalization`).
- **MobileNetV2**: Pre-trained convolutional neural network architecture (trained on ImageNet) utilized for Transfer Learning due to its inverted residual structure, depthwise separable convolutions, and lightweight memory footprint.
- **Protobuf**: Google Protocol Buffers for structured data serialization between TensorFlow runtime components.
- **HDF5 (`h5py`)**: Hierarchical Data Format for persisting neural network weights and model architectures.

### 2. Computer Vision & Scientific Computing
- **OpenCV (`cv2` - opencv-python)**: Real-time image processing, decoding binary camera buffers, color-space transformations (`BGR -> RGB`), and bilinear image resizing to $224 \times 224 \times 3$.
- **NumPy**: Multi-dimensional numerical array manipulations, tensor transformations, batch dimension expansions, and `argmax` operations.
- **Pillow / Keras Image Utils**: Image loading, scaling, and PIL-to-NumPy array conversions.

### 3. Backend & API Services
- **Python 3.10+**: Core programming language.
- **Flask (v3.x)**: Micro web framework managing RESTful API endpoints (`/`, `/predict`, `/predict_live`, `/chat`, `/health`).
- **Werkzeug**: WSGI utility library providing secure filename sanitization (`secure_filename`) and HTTP request handling.
- **Base64**: Data encoding scheme used to stream canvas image data from client browsers over JSON payloads without multipart form overhead.
- **Tempfile**: System-safe temporary file creation and cleanup lifecycle.
- **Logging**: Python standard logging framework tracking application health, inference latency, and error traces to `app.log`.

### 4. Frontend & User Interface
- **HTML5**: Semantic document structure and camera `<video>` / `<canvas>` rendering.
- **CSS3**: Modern responsive UI with CSS variables, Glassmorphism effects, flexbox/grid layouts, and animations.
- **Vanilla JavaScript (ES6+)**:
  - `MediaDevices.getUserMedia()`: Browser webcam stream capture.
  - `HTMLCanvasElement.toDataURL()`: Client-side video frame capture to JPEG Base64.
  - `Fetch API`: Asynchronous HTTP POST requests to backend endpoints.
  - DOM manipulation for real-time UI state updates without page reloading.
- **FontAwesome 6**: Medical and UI iconography.

---

## 3. System Architecture & Data Flow

```
[ User Browser / Client ]
       │
       ├─► [Tab 1: File Upload]  ──► POST /predict (multipart/form-data) ──┐
       │                                                                  │
       ├─► [Tab 2: Live Webcam]  ──► POST /predict_live (JSON Base64)  ───┤
       │                                                                  ▼
       └─► [Tab 3: AI Chatbot]   ──► POST /chat (Form Data / JSON)        │
                                                                          │
┌───────────────────────── Flask Backend (back.py) ───────────────────────┘
│
├── 1. Image Ingestion & Preprocessing:
│      - Base64 decode / Tempfile read
│      - OpenCV BGR to RGB conversion
│      - Resize to (224, 224, 3)
│      - Normalization: x / 255.0 or MobileNet preprocessing
│      - Batch expansion: (1, 224, 224, 3)
│
├── 2. Deep Learning Inference:
│      - MobileNetV2 Feature Extractor (1280 feature maps)
│      - Flatten Layer -> Dense (128, ReLU) -> Dropout (0.5)
│      - Softmax Output (8 disease probabilities)
│
├── 3. Post-Processing & Response Mapping:
│      - argmax(probabilities) -> Disease Label & Confidence Score
│      - Disease Description & Treatment Suggestion Lookup
│      - JSON Response Construction
│
└── 4. Rule-Based Chatbot Engine:
       - Intent & symptom keyword extraction
       - Supportive health responses
```

---

## 4. Curated Technical Interview Questions & Answers

### Domain 1: Deep Learning & Computer Vision

#### Q1: Why did you choose MobileNetV2 over heavier models like ResNet50 or VGG16?
**Answer:** 
> MobileNetV2 uses **Depthwise Separable Convolutions** and **Inverted Residual Blocks with Linear Bottlenecks**. Compared to standard convolutions (like in VGG16), depthwise separable convolutions reduce computation and parameter count by roughly 8 to 9 times with only a minimal loss in accuracy. This makes MobileNetV2 ideal for real-time applications and web servers with CPU inference.

#### Q2: What is the purpose of the Softmax activation function in the final layer?
**Answer:**
> Softmax normalizes the raw logits output by the final dense layer into a probability distribution over the $K$ classes:
> $$\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$$
> All output values lie in the range $[0, 1]$ and sum to $1.0$, allowing us to interpret the outputs as class confidence scores.

#### Q3: Why is color space conversion (`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`) necessary for webcam captures?
**Answer:**
> OpenCV decodes images in **BGR** (Blue-Green-Red) order by default. However, TensorFlow/Keras and pre-trained models on ImageNet expect pixel arrays in **RGB** (Red-Green-Blue) order. If BGR images are passed directly without conversion, red and blue color channels are swapped, causing the convolutional filters to process incorrect chromatic features, severely degrading prediction accuracy.

#### Q4: Why is Dropout ($0.5$) used before the output layer?
**Answer:**
> Dropout is a regularization technique that randomly deactivates $50\%$ of the neurons during training at each forward/backward pass. This prevents neurons from co-adapting, forces the network to learn robust, generalized representations, and prevents overfitting on relatively small medical dataset subsets.

#### Q5: What is Transfer Learning and how was it applied here?
**Answer:**
> Transfer Learning takes features learned on a large dataset (ImageNet with 1.4M images) and applies them to a specialized task (skin disease classification). The convolutional base of MobileNetV2 acts as a fixed feature extractor, while custom top layers (`Flatten`, `Dense(128)`, `Dropout(0.5)`, `Dense(8, softmax)`) are fine-tuned on skin lesion images.

---

### Domain 2: Web Engineering & Flask Backend

#### Q6: How does the `/predict_live` endpoint handle webcam video frames without video streaming overhead?
**Answer:**
> Instead of establishing a continuous WebRTC or RTSP video stream, the frontend captures an individual frame snapshot onto an HTML5 `<canvas>` on user request. The canvas converts the image to a base64-encoded JPEG Data URL (`data:image/jpeg;base64,...`). The client sends this in a lightweight JSON POST request. The backend strips the header, decodes the raw binary buffer using `base64.b64decode`, and loads it directly into a NumPy array using `cv2.imdecode` without writing to disk.

#### Q7: Why use `secure_filename()` from Werkzeug?
**Answer:**
> `secure_filename()` removes path traversal sequences (such as `../` or `..\`) and illegal characters from uploaded filenames. Without sanitization, a malicious user could submit a filename like `../../etc/passwd` or `../../back.py` to overwrite system files or execute remote code.

#### Q8: What is the purpose of the `try...finally` block in the file upload endpoint?
**Answer:**
> When an image is uploaded, it is saved to a temporary location on disk for processing. Wrapping the prediction logic in a `try...finally` structure guarantees that `os.remove(temp_path)` is executed regardless of whether the prediction succeeded or raised an exception, preventing disk leaks.

---

### Domain 3: Debugging & Real-World Engineering Scenarios

#### Q9: What was the root cause of the Protobuf version error when importing TensorFlow, and how do you fix it?
**Answer:**
> TensorFlow 2.x links against specific Protobuf generated code (gencode). If the installed Protobuf Python runtime package is incompatible (e.g., runtime version older than gencode or major version mismatch like Protobuf 5.x vs 7.x), `google.protobuf.runtime_version.VersionError` is raised during module import. Upgrading or pinning `protobuf` to match TensorFlow's supported range resolves the runtime validation error.

#### Q10: Why did the legacy `.h5` model fail to load directly with Keras 3 `load_model()`?
**Answer:**
> Keras 3 introduced a new serialization architecture. Legacy HDF5 (`.h5`) files saved from Keras 2 Sequential models containing a nested Functional base model often cause tensor argument mismatches when deserializing layers like `Flatten` (`'list' object has no attribute 'shape'`). The solution is to rebuild the model graph programmatically in Keras 3, map weights from the HDF5 group hierarchy, and save it in the new `.keras` zip format.

#### Q11: What bug occurs if you load weights using HDF5 `visititems` alphabetically, and how did you resolve it?
**Answer:**
> `h5py.visititems()` traverses datasets in alphabetical order. For a `BatchNormalization` layer, this extracts weights as `['beta', 'gamma', 'moving_mean', 'moving_variance']`. However, Keras `layer.set_weights()` expects `['gamma', 'beta', 'moving_mean', 'moving_variance']`. This silently swaps scale (`gamma`) and shift (`beta`), corrupting normalization across all layers. The fix is to look up weights explicitly by exact variable name matching (`w.name`).

---

### Domain 4: System Design, Scalability & Medical AI Ethics

#### Q12: How would you deploy this application to production to handle 10,000 requests per minute?
**Answer:**
> 1. **WSGI Server**: Replace Flask's built-in single-threaded development server with a production WSGI server like **Gunicorn** or **Uvicorn** with multiple worker processes.
> 2. **Model Serving**: Decouple inference from the web server using **TensorFlow Serving** or **Triton Inference Server** with GPU acceleration.
> 3. **Asynchronous Queues**: Use **Celery** with **Redis/RabbitMQ** for asynchronous job processing so HTTP requests don't block.
> 4. **Containerization & Orchestration**: Containerize the app with **Docker** and deploy on **Kubernetes (EKS/GKE)** with Horizontal Pod Autoscaling (HPA) and an Application Load Balancer.
> 5. **Caching & CDN**: Use Cloudflare/CloudFront to serve static assets (`baddu.html`, CSS, JS) and cache common responses.

#### Q13: What are the ethical and clinical limitations of using this model for medical diagnostics?
**Answer:**
> 1. **No Substitute for Clinical Diagnosis**: Machine learning models can have false positives and false negatives; they serve only as triage or screening aids.
> 2. **Dataset Bias & Skin Tone Diversity**: Models trained primarily on lighter skin tones (Fitzpatrick scales I-II) may underperform on darker skin tones (scales V-VI).
> 3. **Image Artifacts**: Variations in lighting, blur, camera angle, and background clutter can mislead feature extractors.
> 4. **Compliance & Privacy**: Medical applications must comply with HIPAA / GDPR regulations regarding patient image storage and biometric data security.


System Architecture, Workflow & Tech Stack
1. End-to-End Workflow
mermaid
flowchart TD
    User([User]) -->|Opens Browser| UI[Web Interface: baddu.html]
    
    subgraph Frontend Actions
        UI -->|Upload Image| UploadMode[File Upload Tab]
        UI -->|Camera Capture| LiveMode[Live Webcam Tab]
        UI -->|Type Message| ChatMode[Support Chatbot Tab]
    end
    
    subgraph Flask Backend [back.py]
        UploadMode -->|POST /predict multipart/form-data| Preprocess1[Preprocess Image: resize 224x224, normalize 0-1]
        LiveMode -->|POST /predict_live base64 JSON| Decode[Base64 Decode & BGR to RGB via OpenCV]
        Decode --> Preprocess2[Resize 224x224 & Normalize]
        ChatMode -->|POST /chat user_input| RuleBot[Intent & Condition Matching Engine]
        
        Preprocess1 --> Model[MobileNetV2 Classifier]
        Preprocess2 --> Model
        
        Model --> Inference[Softmax Probabilities: 8 Classes]
        Inference --> PostProcess[Map Label + Confidence + Treatments + Description]
    end
    
    PostProcess -->|JSON Response| UI
    RuleBot -->|JSON Response| UI
    UI -->|Display Results| User
Detailed Step-by-Step Flow:
Application Launch:
Running python back.py loads final_skin_disease_model.keras (or reconstructs it from .h5), binds Flask to http://127.0.0.1:5000, and opens the UI in your default browser.
Image Input (Two Modes):
Upload Mode: User selects a JPG/PNG/WEBP file. It is validated and sent to /predict.
Live Webcam Mode: JavaScript accesses the browser camera via navigator.mediaDevices.getUserMedia, captures a frame to an HTML5 canvas, encodes it to base64, and sends it to /predict_live.
Image Processing & Preprocessing:
Backend decodes image arrays, converts color space (BGR $\rightarrow$ RGB), resizes the image to $(224, 224, 3)$, and normalizes pixel values to $[0.0, 1.0]$.
Deep Learning Inference:
The MobileNetV2 deep neural network computes class probabilities across 8 skin disease categories.
argmax extracts the predicted class label along with its confidence percentage.
Enrichment & Response:
The backend looks up treatment suggestions and disease summaries from internal dictionaries and returns a structured JSON payload to the UI.
Health Support Chatbot:
An integrated chatbot handles user questions on skin conditions, hydration, stress, and symptom guidance via /chat.
2. Technology Stack
Layer	Technologies Used
Frontend	HTML5, CSS3 (Modern Glassmorphism & Custom Properties), JavaScript (ES6+ Fetch API, MediaDevices API, Canvas API), FontAwesome 6
Backend Framework	Python 3.10+, Flask 3.x, Werkzeug
AI / Machine Learning	TensorFlow 2.x, Keras 3.x (MobileNetV2 Backbone, Dense Layers, Softmax)
Computer Vision & Math	OpenCV (cv2), NumPy, PIL / Keras Image Utilities
Model Storage & Serialization	HDF5 (h5py), Keras v3 Native Format (.keras)
Server & Utilities	Webbrowser, Logging, Tempfile, Base64
3. Main Python Libraries & Their Roles
1. tensorflow & tensorflow.keras
What it does: Deep learning computation and model execution engine.
Where it is used:
load_model: Loads the trained neural network model into memory.
MobileNetV2: The base convolutional neural network architecture (pre-trained on ImageNet) used as the feature extractor.
layers (Sequential, Dense, Dropout, Flatten): Builds the classification head.
model.predict(): Executes the forward pass to produce probability distributions across the 8 disease classes.
2. cv2 (OpenCV - Open Source Computer Vision)
What it does: Computer vision and image array manipulation.
Where it is used:
cv2.imdecode(): Decodes raw binary image byte-streams into NumPy image arrays directly in memory (for live webcam frames).
cv2.cvtColor(..., cv2.COLOR_BGR2RGB): Converts OpenCV's default BGR color space to RGB expected by the neural network.
cv2.resize(): Standardizes incoming frames to $(224, 224)$ dimensions.
3. numpy (np)
What it does: High-performance multi-dimensional array mathematics.
Where it is used:
np.expand_dims(): Adds the batch dimension (1, 224, 224, 3) required by TensorFlow.
np.argmax(): Finds the class index corresponding to the highest probability.
Pixel normalization (arr / 255.0) and array slicing.
4. flask
What it does: Lightweight WSGI web application framework.
Where it is used:
Routing HTTP requests: @app.route('/'), @app.route('/predict'), @app.route('/predict_live'), @app.route('/chat'), @app.route('/health').
render_template: Renders the 

baddu.html
 frontend.
jsonify: Formats Python dictionaries into JSON responses for frontend JavaScript.
request: Parses incoming multipart/form-data, JSON bodies, and file uploads.
5. h5py
What it does: Reads and writes HDF5 binary data format.
Where it is used:
Direct inspection, extraction, and migration of weights from the legacy final_skin_disease_model (1).h5 file layer-by-layer.
6. werkzeug.utils (secure_filename)
What it does: Web application security utilities.
Where it is used:
Sanitizes uploaded file names to prevent directory traversal attacks (e.g., ../../malicious.jpg).
7. Standard Python Utilities (tempfile, base64, webbrowser, logging)
base64: Decodes base64-encoded JPEG strings sent from the webcam client.
tempfile: Handles secure temporary file storage during file uploads and prediction cycles.
webbrowser: Automatically opens the web application in the user's default browser on startup.
logging: Logs server events, prediction traces, and errors to both app.log and standard output.
4. Disease Classification Categories
The model classifies input images into 8 target conditions:

Code	Disease Name	Category
BA-cellulitis	Cellulitis	Bacterial
BA-impetigo	Impetigo	Bacterial
FU-athlete-foot	Athlete's Foot (Tinea Pedis)	Fungal
FU-nail-fungus	Nail Fungus (Onychomycosis)	Fungal
FU-ringworm	Ringworm (Tinea Corporis)	Fungal
PA-cutaneous-larva-migrans	Cutaneous Larva Migrans	Parasitic
VI-chickenpox	Chickenpox (Varicella)	Viral
VI-shingles	Shingles (Herpes Zoster)	Viral