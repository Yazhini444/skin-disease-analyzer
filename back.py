import os
import sys
import tempfile
import time
import random
import base64
import logging
import webbrowser
import numpy as np
import cv2
import h5py

# Suppress TensorFlow logging and oneDNN notice
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, request, jsonify, render_template, abort
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image

# Base directory for relative file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(BASE_DIR, "app.log")),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Initialize the Flask application
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit file uploads to 16MB
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()  # Use system temp directory

# List of disease classes
class_labels = [
    "BA-cellulitis", "BA-impetigo", "FU-athlete-foot", "FU-nail-fungus",
    "FU-ringworm", "PA-cutaneous-larva-migrans", "VI-chickenpox", "VI-shingles"
]

# Treatment suggestions for each disease
treatment_suggestions = {
    "BA-cellulitis": ["💊 Oral antibiotics", "🧊 Elevate affected area", "🛏️ Rest and avoid strenuous activity"],
    "BA-impetigo": ["🧴 Topical antibiotics", "🚿 Clean affected area gently", "👐 Avoid scratching to prevent spread"],
    "FU-athlete-foot": ["🧴 Antifungal cream or spray", "🧦 Wear breathable socks", "💨 Keep feet clean and dry"],
    "FU-nail-fungus": ["💊 Oral antifungal medication", "💅 Antifungal nail polish or cream", "✂️ Trim nails regularly"],
    "FU-ringworm": ["🧴 Antifungal cream or ointment", "🧼 Avoid sharing personal items", "🧺 Wash clothing and bedding in hot water"],
    "PA-cutaneous-larva-migrans": ["💊 Antiparasitic medication", "❄️ Apply cold compress for itching", "🚫 Avoid walking barefoot on contaminated soil"],
    "VI-chickenpox": ["💊 Antiviral medication if caught early", "🧴 Calamine lotion for itching", "🛏️ Plenty of rest and fluids"],
    "VI-shingles": ["💊 Antiviral medication", "💆 Pain relievers", "🧊 Cool compresses for blisters"]
}

# Additional information about each condition
disease_info = {
    "BA-cellulitis": "A common bacterial skin infection that causes redness, swelling, and tenderness. It often affects the lower legs but can occur anywhere on the body.",
    "BA-impetigo": "A highly contagious bacterial skin infection that causes red sores which burst and leave crusty, golden patches.",
    "FU-athlete-foot": "A fungal infection that usually begins between the toes, causing itching, burning, and cracked, scaly skin.",
    "FU-nail-fungus": "A fungal infection that affects the nails, causing discoloration, thickening, and crumbling edges.",
    "FU-ringworm": "Despite its name, ringworm is not caused by a worm but by a fungus. It causes a red, circular rash with clearer skin in the middle.",
    "PA-cutaneous-larva-migrans": "A parasitic skin infection caused by hookworm larvae, creating itchy, raised tracks under the skin.",
    "VI-chickenpox": "A viral infection causing an itchy rash with fluid-filled blisters that eventually become scabs.",
    "VI-shingles": "Caused by the same virus as chickenpox, shingles creates a painful rash that typically appears as a band around one side of the torso."
}

def load_or_build_model():
    """
    Loads the trained model from .keras format if available,
    or reconstructs the MobileNetV2 architecture and restores weights from .h5.
    """
    keras_path = os.path.join(BASE_DIR, "final_skin_disease_model.keras")
    h5_path = os.path.join(BASE_DIR, "final_skin_disease_model (1).h5")

    # 1. Try loading directly from .keras file
    if os.path.exists(keras_path):
        try:
            loaded_model = load_model(keras_path)
            logger.info(f"Model loaded successfully from {keras_path}")
            return loaded_model
        except Exception as e:
            logger.warning(f"Could not load {keras_path} directly ({e}), trying reconstruction...")

    # 2. Reconstruct from .h5 file if available
    if os.path.exists(h5_path):
        try:
            logger.info("Building MobileNetV2 architecture and restoring weights from HDF5...")
            base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
            
            rebuilt_model = Sequential([
                base_model,
                layers.Flatten(name='flatten_1'),
                layers.Dense(128, activation='relu', name='dense_2'),
                layers.Dropout(0.5, name='dropout_1'),
                layers.Dense(8, activation='softmax', name='dense_3')
            ])
            rebuilt_model.build((None, 224, 224, 3))

            # Load weights layer by layer from HDF5
            with h5py.File(h5_path, 'r') as f:
                mw = f['model_weights']
                
                # Base model weights
                mb_weights = mw['mobilenetv2_1.00_224']
                for layer in base_model.layers:
                    if layer.weights and layer.name in mb_weights:
                        layer_grp = mb_weights[layer.name]
                        weight_values = []
                        for w in layer.weights:
                            short_name = w.name.split('/')[-1].split(':')[0]
                            if short_name in layer_grp:
                                weight_values.append(np.array(layer_grp[short_name]))
                        if weight_values and len(weight_values) == len(layer.weights):
                            layer.set_weights(weight_values)
                            
                # Top dense layers
                dense2_grp = mw['dense_2']
                d2_weights = [
                    np.array(dense2_grp['sequential_1']['dense_2']['kernel']),
                    np.array(dense2_grp['sequential_1']['dense_2']['bias'])
                ]
                rebuilt_model.get_layer('dense_2').set_weights(d2_weights)

                dense3_grp = mw['dense_3']
                d3_weights = [
                    np.array(dense3_grp['sequential_1']['dense_3']['kernel']),
                    np.array(dense3_grp['sequential_1']['dense_3']['bias'])
                ]
                rebuilt_model.get_layer('dense_3').set_weights(d3_weights)

            # Save in modern .keras format for fast startup in future runs
            try:
                rebuilt_model.save(keras_path)
                logger.info(f"Model saved in Keras format at {keras_path}")
            except Exception as se:
                logger.warning(f"Could not save .keras cache: {se}")

            logger.info("Model loaded and weights restored successfully")
            return rebuilt_model
        except Exception as e:
            logger.error(f"Failed to restore model from HDF5: {str(e)}")

    logger.error("No valid model file found!")
    return None

# Load model
model = load_or_build_model()

# Preprocessing the image from file path
def preprocess_image(img_path):
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        arr = image.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        return arr / 255.0
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        raise

# Predict disease from file path
def predict_disease(img_path):
    if model is None:
        raise ValueError("Model not loaded")
    
    processed = preprocess_image(img_path)
    preds = model.predict(processed, verbose=0)
    idx = int(np.argmax(preds[0]))
    label = class_labels[idx]
    confidence = float(preds[0][idx])
    return label, confidence

# Preprocessing for image array (e.g. from webcam capture)
def preprocess_image_array(img_array):
    try:
        # OpenCV imdecode returns BGR, convert to RGB for model
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img_array
        img_resized = cv2.resize(img_rgb, (224, 224))
        img_norm = img_resized.astype("float32") / 255.0
        return np.expand_dims(img_norm, axis=0)
    except Exception as e:
        logger.error(f"Error preprocessing image array: {str(e)}")
        raise

# Prediction logic for image array
def predict_from_array(img_array):
    if model is None:
        raise ValueError("Model not loaded")
    
    img_input = preprocess_image_array(img_array)
    preds = model.predict(img_input, verbose=0)
    idx = int(np.argmax(preds[0]))
    label = class_labels[idx]
    confidence = float(preds[0][idx])
    return label, confidence

# Chatbot response function
def chatbot_response(user_input):
    user_input = user_input.lower()
    
    responses = {
        "ringworm": [
            "I'm sorry you're dealing with ringworm. It's a common fungal infection, but with proper treatment, it can be managed effectively.",
            "Ringworm can be uncomfortable, but remember, it's treatable. Make sure to follow your doctor's advice and keep the affected area clean and dry.",
            "Don't worry, ringworm is not actually caused by a worm, but by a fungus. Over-the-counter antifungal creams can help, but consult your healthcare provider for the best course of action."
        ],
        "athletes_foot": [
            "Athlete's foot is a common fungal infection, but with proper care, it can be treated. Keep your feet clean and dry, and use antifungal treatments as recommended.",
            "It's understandable to feel frustrated with athlete's foot, but remember, it's treatable. Following good foot hygiene and using antifungal products can make a big difference.",
            "You're not alone in dealing with athlete's foot. Many people experience it, and with consistent treatment, it will improve. Don't hesitate to consult a healthcare professional if needed."
        ],
        "athlete's foot": [
            "Athlete's foot is a common fungal infection, but with proper care, it can be treated. Keep your feet clean and dry, and use antifungal treatments as recommended.",
            "It's understandable to feel frustrated with athlete's foot, but remember, it's treatable. Following good foot hygiene and using antifungal products can make a big difference.",
            "You're not alone in dealing with athlete's foot. Many people experience it, and with consistent treatment, it will improve. Don't hesitate to consult a healthcare professional if needed."
        ],
        "water intake": [
            "Staying hydrated is important! Try to drink plenty of water throughout the day to keep your body functioning well.",
            "Drinking water regularly can help you feel better and stay focused. Aim for at least 8 cups of water daily.",
            "If you're feeling thirsty, make sure to hydrate. Your body will thank you for it!"
        ],
        "dizzy": [
            "Feeling dizzy can be unsettling. It might be a sign that you need to hydrate, take a break, or rest. If it persists, consider consulting a healthcare provider.",
            "Dizziness can happen for various reasons. If you've been standing up quickly or feeling tired, try sitting down and resting.",
            "If dizziness continues, it's a good idea to check your hydration levels and see if you need to eat something light."
        ],
        "not good": [
            "I'm sorry to hear that you're not feeling well. Sometimes we all have bad days, but remember, things can improve with some care.",
            "It's okay to not feel good sometimes. Take a moment for yourself and focus on what you can do to feel better.",
            "I'm here for you. If you're not feeling great, it's important to rest and take care of yourself. Things will get better."
        ],
        "can i overcome the disease": [
            "Yes, with the right treatment and care, most conditions can be managed effectively. It's important to follow your doctor's advice and treatment plan.",
            "Many diseases are treatable, and with patience and proper care, you can overcome them. Don't lose hope.",
            "Most skin conditions and diseases are treatable. Stay positive and trust the process of your recovery."
        ],
        "lonely": [
            "Feeling lonely is tough. You're not alone in this—reach out to someone you trust, or talk to me anytime.",
            "Loneliness can feel heavy, but connecting with others—even a short conversation—can make a big difference.",
            "You matter. Try doing something you enjoy or stepping outside for a bit of sunlight. You're not alone."
        ],
        "angry": [
            "It's okay to feel angry. Emotions are valid—try taking deep breaths or writing down what's bothering you.",
            "Anger can be overwhelming. A short walk or some quiet time might help you feel a bit more centered.",
            "You're allowed to feel what you're feeling. If you want to talk about it, I'm here to listen."
        ],
        "anxious": [
            "Anxiety can be intense. Try slowing your breath—in through your nose, out through your mouth.",
            "You're safe right now. Ground yourself by noticing five things you can see, four you can touch, three you can hear...",
            "It's okay to feel anxious. It means your body is trying to protect you. Let's take a moment together to pause."
        ],
        "nauseous": [
            "Feeling nauseous is never fun. Try sipping water or ginger tea, and rest in a cool, quiet place.",
            "If nausea continues, it might help to avoid strong smells and heavy meals. Listen to your body.",
            "Take it easy for now. Light snacks like crackers and small sips of fluids can help with nausea."
        ],
        "itchy": [
            "Itching can be frustrating—try to avoid scratching and use soothing lotions or antihistamines if needed.",
            "Keep the area clean and cool. If it doesn't get better, a healthcare provider might help identify the cause.",
            "You might try a cold compress to calm the itch. Don't worry—you'll find relief soon."
        ],
        "dehydration": [
            "Feeling dehydrated? Try sipping water slowly and frequently. Electrolyte drinks can also help.",
            "Fatigue, dry mouth, or dizziness might mean you need more fluids. Take a break and hydrate.",
            "Hydration is key. Rest in a cool area, drink some water, and give your body what it needs."
        ],
        "fatigue": [
            "Fatigue can happen when you're overworked or not getting enough rest. Make sure you're taking breaks and getting enough sleep.",
            "If you're feeling tired, consider slowing down and giving yourself time to recharge. Rest and hydration are key.",
            "It's normal to feel fatigued sometimes. Try to prioritize self-care and relaxation to help restore your energy."
        ],
        "stress": [
            "Stress can take a toll on your well-being. Try to find a moment of calm, whether through breathing exercises, meditation, or a short walk.",
            "It's okay to feel stressed, but remember to take small breaks and focus on what you can control.",
            "Stress can be overwhelming, but breaking tasks into smaller steps can help make things feel more manageable."
        ],
        "cellulitis": [
            "Cellulitis is a bacterial skin infection that requires medical attention. If you suspect you have cellulitis, please consult a healthcare provider.",
            "Symptoms of cellulitis include redness, swelling, warmth, and tenderness. It's important to seek medical treatment promptly.",
            "Cellulitis typically requires antibiotics. While waiting to see a doctor, keep the area clean and elevated if possible."
        ],
        "impetigo": [
            "Impetigo is a contagious bacterial skin infection. It usually requires antibiotic treatment, so please consult a healthcare provider.",
            "To help prevent spreading impetigo, avoid touching the affected areas and wash your hands frequently.",
            "While waiting to see a doctor for impetigo, keep the affected areas clean with gentle washing and avoid sharing personal items."
        ],
        "shingles": [
            "Shingles can be painful and requires prompt medical attention. Antiviral medications work best when started early.",
            "If you suspect shingles, please consult a healthcare provider, especially if the rash is near your eyes or you have a weakened immune system.",
            "While waiting to see a doctor for shingles, you might find relief with cool, wet compresses and over-the-counter pain relievers."
        ],
        "chickenpox": [
            "Chickenpox is highly contagious. If you suspect you have it, please isolate and consult a healthcare provider.",
            "To help relieve chickenpox symptoms, try calamine lotion, cool baths with baking soda, and over-the-counter antihistamines for itching.",
            "Stay hydrated and rest while recovering from chickenpox. Contact a doctor if you develop a high fever or if the rash appears infected."
        ],
        "help": [
            "I can help with information about skin conditions, general health advice, and emotional support. What specific information are you looking for?",
            "I'm here to assist with questions about skin health, treatments, and general wellness. How can I help you today?",
            "You can ask me about different skin conditions, self-care tips, or just chat if you're feeling down. What would you like to know about?"
        ],
        "default": [
            "I'm here to listen. Can you tell me more?",
            "It's okay to feel that way. Let's talk about it.",
            "You're not alone. I'm here to help.",
            "Take a deep breath. You're doing great."
        ]
    }

    for condition, reply_options in responses.items():
        if condition in user_input:
            return random.choice(reply_options)
    
    return random.choice(responses["default"])

# Route to render main page
@app.route('/')
def index():
    return render_template('baddu.html')

# Route to handle predictions from file uploads
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Please check server logs."}), 500
    
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    allowed_extensions = {'jpg', 'jpeg', 'png', 'webp'}
    filename = secure_filename(file.filename)
    if '.' not in filename or filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return jsonify({"error": "Invalid file format. Please upload JPG or PNG images only."}), 400
    
    timestamp = int(time.time() * 1000)
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_img_{timestamp}.jpg")
    try:
        file.save(temp_path)
        label, confidence = predict_disease(temp_path)
        additional_info = disease_info.get(label, "No additional information available.")
        
        return jsonify({
            "label": label,
            "confidence": confidence,
            "treatments": treatment_suggestions.get(label, ["No treatment found."]),
            "info": additional_info
        })
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return jsonify({"error": f"An error occurred during analysis: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temporary file {temp_path}: {str(e)}")

# Flask route to handle the user input and return a chatbot response
@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_input = request.form.get('user_input', '')
        if not user_input:
            # Also check json payload if sent as json
            json_data = request.get_json(silent=True)
            if json_data and 'user_input' in json_data:
                user_input = json_data['user_input']

        if not user_input:
            return jsonify({"error": "No input provided"}), 400
            
        response = chatbot_response(user_input)
        return jsonify({'response': response})
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({"error": "Failed to process your request"}), 500

# Handle image from webcam (base64 string)
@app.route("/predict_live", methods=["POST"])
def predict_live():
    if model is None:
        return jsonify({"error": "Model not loaded. Please check server logs."}), 500
        
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
            
        img_data = data['image']
        if not img_data.startswith('data:image'):
            return jsonify({"error": "Invalid image format"}), 400

        header, encoded = img_data.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_np is None or img_np.size == 0:
            raise ValueError("Failed to decode image data")

        label, confidence = predict_from_array(img_np)
        additional_info = disease_info.get(label, "No additional information available.")
        treatments = treatment_suggestions.get(label, ["No treatment info available."])

        return jsonify({
            "label": label,
            "confidence": confidence,
            "treatments": treatments,
            "info": additional_info
        })
    except Exception as e:
        logger.error(f"Error during live prediction: {str(e)}")
        return jsonify({"error": f"Failed to analyze image: {str(e)}"}), 500

# Route to check if the application is running
@app.route('/health')
def health_check():
    return jsonify({
        "status": "up",
        "model_loaded": model is not None
    })

# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "The requested resource was not found"}), 404

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "The file is too large. Maximum size is 16MB"}), 413

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "An internal server error occurred"}), 500

# Start the Flask server
if __name__ == "__main__":
    if model is None:
        logger.warning("Warning: Model not loaded. The application will run but predictions will fail.")
        print("Warning: Model not loaded. The application will run but predictions will fail.")
    else:
        logger.info("Application ready with loaded model.")
        print("Application ready with loaded model.")
    
    # Open browser automatically on main process
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        webbrowser.open("http://127.0.0.1:5000", new=2)
        
    app.run(host="127.0.0.1", port=5000, debug=True)