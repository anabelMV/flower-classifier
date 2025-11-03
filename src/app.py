from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import sys

# Get absolute paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# Configure Flask with multiple possible template locations
template_locations = [
    os.path.join(project_root, 'templates'),
    os.path.join(current_dir, 'templates'),
    'templates',
    '../templates'
]

static_locations = [
    os.path.join(project_root, 'static'),
    os.path.join(current_dir, 'static'),
    'static',
    '../static'
]

# Find existing templates and static folders
template_folder = None
static_folder = None

for location in template_locations:
    if os.path.exists(location):
        template_folder = location
        break

for location in static_locations:
    if os.path.exists(location):
        static_folder = location
        break

if template_folder is None:
    template_folder = template_locations[0]
if static_folder is None:
    static_folder = static_locations[0]

print(f"📁 Current dir: {current_dir}")
print(f"📁 Project root: {project_root}")
print(f"📁 Templates: {template_folder}")
print(f"📁 Static: {static_folder}")

app = Flask(__name__, 
           template_folder=template_folder,
           static_folder=static_folder)

# Multiple possible upload locations
upload_locations = [
    os.path.join(static_folder, 'uploads'),
    os.path.join(project_root, 'static', 'uploads'),
    os.path.join(current_dir, 'static', 'uploads'),
    'static/uploads'
]

for upload_loc in upload_locations:
    os.makedirs(upload_loc, exist_ok=True)

app.config['UPLOAD_FOLDER'] = upload_locations[0]

class FlowerPredictor:
    def __init__(self):
        self.model = None
        self.class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
        self.model_loaded = False
        self.load_model()
    
    def load_model(self):
        """Load model from multiple possible locations"""
        possible_model_paths = [
            # Fast models first
            os.path.join(project_root, 'models', 'fast_flower_classifier.keras'),
            os.path.join(project_root, 'models', 'fast_flower_classifier.h5'),
            
            # Flexible models
            os.path.join(project_root, 'models', 'flexible_flower_classifier.h5'),
            os.path.join(project_root, 'models', 'working_flower_classifier.h5'),
            os.path.join(project_root, 'models', 'adaptive_flower_classifier.h5'),
            os.path.join(project_root, 'models', 'final_flower_classifier.h5'),
            os.path.join(project_root, 'models', 'improved_flower_classifier.h5'),
            os.path.join(project_root, 'models', 'flower_classifier.h5'),
            
            # Relative paths
            'models/fast_flower_classifier.keras',
            'models/fast_flower_classifier.h5',
            'models/flexible_flower_classifier.h5',
            '../models/fast_flower_classifier.keras',
            '../models/fast_flower_classifier.h5',
        ]
        
        print("🔍 Looking for trained model...")
        
        for model_path in possible_model_paths:
            try:
                if os.path.exists(model_path):
                    print(f"📁 Loading: {model_path}")
                    self.model = tf.keras.models.load_model(model_path)
                    self.model_loaded = True
                    
                    # Load class names from multiple possible locations
                    class_names_paths = [
                        os.path.join(project_root, 'models', 'class_names.txt'),
                        os.path.join(current_dir, 'models', 'class_names.txt'),
                        'models/class_names.txt',
                        '../models/class_names.txt',
                    ]
                    
                    classes_loaded = False
                    for class_path in class_names_paths:
                        if os.path.exists(class_path):
                            try:
                                with open(class_path, 'r') as f:
                                    self.class_names = [line.strip() for line in f if line.strip()]
                                print(f"✅ Classes loaded from file: {self.class_names}")
                                classes_loaded = True
                                break
                            except Exception as e:
                                print(f"⚠️ Error loading classes from {class_path}: {e}")
                    
                    if not classes_loaded:
                        print(f"⚠️ No class names file found, using defaults: {self.class_names}")
                    
                    model_name = os.path.basename(model_path)
                    print(f"✅ Model loaded successfully: {model_name}")
                    
                    # Model type information
                    if 'fast' in model_name:
                        print("⚡ FAST model loaded - Optimized performance")
                    elif 'flexible' in model_name:
                        print("🎯 FLEXIBLE model loaded - Best compatibility")
                    elif 'working' in model_name:
                        print("🛠️ WORKING model loaded - Reliable performance")
                    else:
                        print("📦 Basic model loaded")
                    
                    return
            except Exception as e:
                print(f"❌ Error loading {model_path}: {e}")
                continue
        
        print("❌ No trained model found in any location")
        print("💡 To train a model, run: python train_fast.py")
        print("📁 Checked locations:")
        for path in possible_model_paths[:8]:  # Show first 8 paths
            print(f"   - {path}")
        self.model_loaded = False
    
    def preprocess_image(self, image):
        """Preprocess image for the model"""
        # Handle different model input sizes
        if self.model is not None:
            # Get expected input shape from model
            input_shape = self.model.input_shape
            if input_shape[1] is not None:
                target_size = (input_shape[1], input_shape[2])
            else:
                target_size = (128, 128)  # Default for fast model
        else:
            target_size = (128, 128)  # Fallback size
        
        # Resize to expected size
        image = image.resize(target_size)
        
        # Convert to array and normalize
        image_array = tf.keras.utils.img_to_array(image)
        image_array = tf.expand_dims(image_array, 0)  # Add batch dimension
        image_array = image_array / 255.0  # Normalize to [0,1]
        
        return image_array
    
    def predict(self, image):
        """Make prediction"""
        if not self.model_loaded or self.model is None:
            return "Model not available - Please train a model first", 0
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Handle different model output formats
            if predictions.shape[1] == len(self.class_names):
                # Categorical model output
                confidence = np.max(predictions[0]) * 100
                predicted_class_idx = np.argmax(predictions[0])
                predicted_class = self.class_names[predicted_class_idx]
            else:
                # Fallback for sparse models
                score = tf.nn.softmax(predictions[0])
                predicted_class_idx = np.argmax(score)
                predicted_class = self.class_names[predicted_class_idx]
                confidence = 100 * np.max(score)
            
            # Convert to standard float for JSON
            confidence_float = float(confidence)
            confidence_rounded = round(confidence_float, 2)
            
            return predicted_class, confidence_rounded
            
        except Exception as e:
            return f"Prediction error: {str(e)}", 0

# Initialize predictor
print("🚀 Initializing Flower Classifier...")
predictor = FlowerPredictor()

@app.route('/')
def home():
    """Main page"""
    model_status = "Ready" if predictor.model_loaded else "Not Trained"
    model_type = "Trained Model" if predictor.model_loaded else "No Model"
    
    return render_template('index.html', 
                         model_status=model_status,
                         model_type=model_type,
                         classes=predictor.class_names)

@app.route('/predict', methods=['POST'])
def predict():
    """Predict flower type from uploaded image"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    try:
        # Verify it's an image
        if not file.content_type.startswith('image/'):
            return jsonify({'error': 'File must be an image (JPG, PNG, JPEG)'})
        
        # Check file size (max 10MB)
        file.seek(0, 2)  # Go to end of file
        file_size = file.tell()
        file.seek(0)  # Go back to start
        
        if file_size > 10 * 1024 * 1024:  # 10MB
            return jsonify({'error': 'Image is too large. Maximum 10MB.'})
        
        # Read and process image
        image_data = file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Ensure RGB mode
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Make prediction
        predicted_class, confidence = predictor.predict(image)
        
        # Check if there was an error in prediction
        if isinstance(predicted_class, str) and predicted_class.startswith("Error"):
            return jsonify({'error': predicted_class})
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence,
            'success': True,
            'message': f'Identified as {predicted_class} with {confidence}% confidence'
        })
    
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'})

@app.route('/status')
def status():
    """API endpoint to check model status"""
    return jsonify({
        'model_loaded': predictor.model_loaded,
        'model_type': 'Trained Model' if predictor.model_loaded else 'No Model',
        'classes': predictor.class_names,
        'message': 'Run train_fast.py to train a model' if not predictor.model_loaded else 'Model is ready for predictions'
    })

@app.route('/test')
def test():
    """Test endpoint to verify the system is working"""
    try:
        if not predictor.model_loaded:
            return jsonify({
                'status': 'System running but no model trained',
                'message': 'Please run train_fast.py first'
            })
        
        # Create a simple test image
        test_image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
        predicted_class, confidence = predictor.predict(test_image)
        
        return jsonify({
            'status': '✅ System working correctly',
            'test_prediction': predicted_class,
            'test_confidence': confidence,
            'model_loaded': True,
            'classes_available': predictor.class_names
        })
    except Exception as e:
        return jsonify({'error': f'Test failed: {str(e)}'})

@app.route('/instructions')
def instructions():
    """Instructions page"""
    return """
    <html>
        <head>
            <title>Flower Classifier - Instructions</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }
                h1 { color: #2c3e50; }
                h2 { color: #34495e; margin-top: 30px; }
                code { background: #f4f4f4; padding: 2px 6px; border-radius: 4px; }
                a { color: #3498db; text-decoration: none; }
                a:hover { text-decoration: underline; }
            </style>
        </head>
        <body>
            <h1>🌷 Flower Classifier Instructions</h1>
            
            <h2>Getting Started:</h2>
            <ol>
                <li>Train a model: <code>python train_fast.py</code></li>
                <li>Run the app: <code>python app.py</code></li>
                <li>Open your browser to the shown URL</li>
                <li>Upload flower images to test the model</li>
            </ol>
            
            <h2>Supported Flower Types:</h2>
            <ul>
                <li>🌼 Daisy</li>
                <li>🌞 Dandelion</li>
                <li>🌹 Roses</li>
                <li>🌻 Sunflowers</li>
                <li>🌷 Tulips</li>
            </ul>
            
            <h2>For Best Results:</h2>
            <ul>
                <li>Use clear, well-lit photos</li>
                <li>Focus on a single flower</li>
                <li>Use common image formats (JPG, PNG)</li>
                <li>Keep file size under 10MB</li>
            </ul>
            
            <a href="/">← Back to Classifier</a>
        </body>
    </html>
    """

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Create necessary directories
    for upload_loc in upload_locations:
        os.makedirs(upload_loc, exist_ok=True)
    
    os.makedirs(os.path.join(project_root, 'models'), exist_ok=True)
    os.makedirs(os.path.join(current_dir, 'models'), exist_ok=True)
    
    print("\n" + "="*60)
    print("🌷 FLOWER CLASSIFIER APP")
    print("="*60)
    print(f"📁 Current directory: {current_dir}")
    print(f"📁 Project root: {project_root}")
    print(f"📁 Templates folder: {template_folder}")
    print(f"📁 Static folder: {static_folder}")
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"✅ Model loaded: {predictor.model_loaded}")
    
    if predictor.model_loaded:
        print(f"🎯 Model type: {type(predictor.model).__name__}")
        print(f"📊 Classes: {predictor.class_names}")
        print(f"🔧 Input shape: {predictor.model.input_shape}")
    else:
        print("💡 To get started, train a model with: python train_fast.py")
    
    print(f"🌐 Server will start at: http://127.0.0.1:5000")
    print("="*60)
    
    # Start the Flask application
    app.run(host='0.0.0.0', port=5000, debug=True)