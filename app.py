from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import os
import numpy as np
import cv2
import pickle
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from functools import wraps
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///retinal_ai.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

db = SQLAlchemy(app)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    analyses = db.relationship('Analysis', backref='user', lazy=True)

class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    model_type = db.Column(db.String(20), nullable=False)
    prediction = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    all_predictions = db.Column(db.Text)  # Store all model predictions as JSON
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Create tables
with app.app_context():
    db.create_all()

# Login decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        
        # Verify user exists in database
        user = User.query.get(session['user_id'])
        if not user:
            flash('Session expired. Please login again.', 'error')
            session.clear()
            return redirect(url_for('login'))
            
        return f(*args, **kwargs)
    return decorated_function

# Load models and preprocessors
print("Loading models...")
models_loaded = False
try:
    # Disease models
    with open('models/svm_model.pkl', 'rb') as f:
        svm_disease = pickle.load(f)
    with open('models/random_forest_model.pkl', 'rb') as f:
        rf_disease = pickle.load(f)
    with open('models/xgboost_model.pkl', 'rb') as f:
        xgb_disease = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        label_encoder_disease = pickle.load(f)
    with open('models/feature_scaler.pkl', 'rb') as f:
        scaler_disease = pickle.load(f)
    
    # Tumor models  
    with open('models/svm_model_tumor.pkl', 'rb') as f:
        svm_tumor = pickle.load(f)
    with open('models/random_forest_model_tumor.pkl', 'rb') as f:
        rf_tumor = pickle.load(f)
    with open('models/xgboost_model_tumor.pkl', 'rb') as f:
        xgb_tumor = pickle.load(f)
    with open('models/tumor_label_encoder.pkl', 'rb') as f:
        label_encoder_tumor = pickle.load(f)
    with open('models/tumor_feature_scaler.pkl', 'rb') as f:
        scaler_tumor = pickle.load(f)
    
    models_loaded = True
    print("✓ All model files loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    print("Please make sure all model files exist in the 'models' folder:")
    print("Disease models: svm_model.pkl, random_forest_model.pkl, xgboost_model.pkl, label_encoder.pkl, feature_scaler.pkl")
    print("Tumor models: svm_model_tumor.pkl, random_forest_model_tumor.pkl, xgboost_model_tumor.pkl, tumor_label_encoder.pkl, tumor_feature_scaler.pkl")

# Load ResNet50
print("Loading ResNet50 model...")
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
x = GlobalAveragePooling2D()(base_model.output)
resnet_extractor = Model(inputs=base_model.input, outputs=x)
print("✓ ResNet50 model loaded successfully!")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Load and preprocess a single image - EXACTLY as in training
    """
    img = cv2.imread(image_path)
    
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize image to exactly 224x224 using INTER_AREA (same as training)
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize pixel values to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    return img

def extract_glcm_features(image):
    """
    Extract GLCM (Gray-Level Co-occurrence Matrix) features
    EXACTLY as in training code
    """
    # Convert to grayscale
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # Calculate GLCM with EXACT same parameters as training
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray, distances=distances, angles=angles, 
                        levels=256, symmetric=True, normed=True)
    
    # Extract properties in EXACT same order as training
    properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    glcm_features = []
    
    for prop in properties:
        feature = graycoprops(glcm, prop)
        glcm_features.extend(feature.flatten())
    
    return np.array(glcm_features)

def extract_lbp_features(image, num_points=24, radius=3):
    """
    Extract LBP (Local Binary Pattern) features
    EXACTLY as in training code
    """
    # Convert to grayscale
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # Calculate LBP with EXACT same parameters as training
    lbp = local_binary_pattern(gray, num_points, radius, method='uniform')
    
    # Calculate histogram with EXACT same parameters as training
    n_bins = num_points + 2  # 26 bins
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    
    return hist

def extract_color_features(image):
    """
    Extract color histogram features from RGB and HSV color spaces
    EXACTLY as in training code
    """
    # RGB histogram - 32 bins per channel
    rgb_hist = []
    for i in range(3):
        hist, _ = np.histogram(image[:, :, i], bins=32, range=(0, 1), density=True)
        rgb_hist.extend(hist)
    
    # Convert to HSV
    hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv = hsv.astype(np.float32) / 255.0
    
    # HSV histogram - 32 bins per channel
    hsv_hist = []
    for i in range(3):
        hist, _ = np.histogram(hsv[:, :, i], bins=32, range=(0, 1), density=True)
        hsv_hist.extend(hist)
    
    return np.array(rgb_hist + hsv_hist)

def extract_traditional_features(image):
    """
    Combine all traditional features: GLCM + LBP + Color
    Total: 20 + 26 + 192 = 238 features
    """
    glcm_feat = extract_glcm_features(image)  # 5 properties * 4 angles = 20 features
    lbp_feat = extract_lbp_features(image)    # 26 features
    color_feat = extract_color_features(image) # 32*3 + 32*3 = 192 features
    
    # Concatenate all features
    combined_features = np.concatenate([glcm_feat, lbp_feat, color_feat])
    
    return combined_features

def extract_resnet_features(image):
    """
    Extract deep features using ResNet50
    EXACTLY as in training code
    """
    # Prepare image for ResNet (expects values in specific range)
    img = (image * 255.0).astype(np.float32)
    img = preprocess_input(img)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    # Extract features
    features = resnet_extractor.predict(img, verbose=0)
    
    # Flatten features
    features = features.flatten()
    
    return features

def extract_all_features(image):
    """
    Extract and combine all features: Traditional + ResNet
    Total: 238 + 2048 = 2286 features
    EXACTLY as in training code
    """
    traditional_feat = extract_traditional_features(image)  # 238 features
    resnet_feat = extract_resnet_features(image)           # 2048 features
    
    # Concatenate all features
    all_features = np.concatenate([traditional_feat, resnet_feat])
    
    return all_features

def get_confidence_score(probabilities, predicted_class):
    """Convert model probabilities to confidence percentage"""
    if hasattr(probabilities, 'shape') and len(probabilities.shape) > 1:
        # For multi-class classification
        confidence = probabilities[0][predicted_class]
    else:
        # For binary or decision function
        confidence = np.abs(probabilities[0])
    
    # Normalize to 0-100%
    confidence_percent = min(max(confidence * 100, 0), 99.9)
    return confidence_percent

def get_all_predictions(features_scaled, model_type):
    """
    Get predictions from all three models for a given model type
    """
    if model_type == 'disease':
        models = {
            'SVM': svm_disease,
            'Random Forest': rf_disease, 
            'XGBoost': xgb_disease
        }
        label_encoder = label_encoder_disease
    else:  # tumor
        models = {
            'SVM': svm_tumor,
            'Random Forest': rf_tumor,
            'XGBoost': xgb_tumor
        }
        label_encoder = label_encoder_tumor
    
    predictions = {}
    
    for model_name, model in models.items():
        try:
            # Get prediction
            pred = model.predict(features_scaled)[0]
            label = label_encoder.inverse_transform([pred])[0]
            
            # Get probabilities/confidence
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(features_scaled)[0]
                confidence = probs[pred] * 100
                all_probs = {label_encoder.classes_[i]: float(probs[i] * 100) for i in range(len(probs))}
            else:
                # For SVM without probability
                decision_scores = model.decision_function(features_scaled)[0]
                if len(decision_scores) > 1:
                    confidence = decision_scores[pred]
                    # Normalize SVM decision scores to 0-100%
                    confidence = min(max((confidence + 3) / 6 * 100, 0), 99.9)
                else:
                    confidence = min(max((abs(decision_scores[0]) + 1) / 4 * 100, 0), 99.9)
                all_probs = {label: float(confidence)}
            
            predictions[model_name] = {
                'prediction': label,
                'confidence': round(float(confidence), 2),
                'all_probabilities': all_probs
            }
            
        except Exception as e:
            print(f"Error with {model_name}: {e}")
            predictions[model_name] = {
                'prediction': 'Error',
                'confidence': 0.0,
                'all_probabilities': {}
            }
    
    return predictions

def get_consensus_prediction(all_predictions):
    """Get consensus prediction from all models"""
    predictions = [pred['prediction'] for pred in all_predictions.values() if pred['prediction'] != 'Error']
    
    if not predictions:
        return 'Unknown'
    
    # Return the most common prediction
    from collections import Counter
    counter = Counter(predictions)
    consensus = counter.most_common(1)[0][0]
    
    return consensus

# Routes
@app.route('/')
def index():
    """Landing page - redirects to dashboard if logged in, else shows landing page"""
    if 'user_id' in session:
        # Verify user still exists
        user = User.query.get(session['user_id'])
        if user:
            return redirect(url_for('dashboard'))
        else:
            session.clear()
    
    return render_template('landing.html')

@app.route('/landing')
def landing():
    """Explicit landing page route"""
    if 'user_id' in session:
        user = User.query.get(session['user_id'])
        if user:
            return redirect(url_for('dashboard'))
    
    return render_template('landing.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('signup'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return redirect(url_for('signup'))
        
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, email=email, password=hashed_password)
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Account created successfully! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    try:
        user = User.query.get(session['user_id'])
        
        # Check if user exists
        if not user:
            flash('User not found. Please login again.', 'error')
            session.clear()
            return redirect(url_for('login'))
        
        recent_analyses = Analysis.query.filter_by(user_id=user.id).order_by(Analysis.timestamp.desc()).limit(10).all()
        
        total_analyses = Analysis.query.filter_by(user_id=user.id).count()
        disease_count = Analysis.query.filter_by(user_id=user.id, model_type='disease').count()
        tumor_count = Analysis.query.filter_by(user_id=user.id, model_type='tumor').count()
        
        return render_template('dashboard.html', 
                             user=user, 
                             recent_analyses=recent_analyses,
                             total_analyses=total_analyses,
                             disease_count=disease_count,
                             tumor_count=tumor_count)
    
    except Exception as e:
        print(f"Error in dashboard: {e}")
        flash('An error occurred. Please try again.', 'error')
        return redirect(url_for('login'))

@app.route('/analyze')
@login_required
def analyze():
    try:
        user = User.query.get(session['user_id'])
        if not user:
            flash('User not found. Please login again.', 'error')
            session.clear()
            return redirect(url_for('login'))
        
        # Get available classes for display
        disease_classes = list(label_encoder_disease.classes_) if models_loaded else []
        tumor_classes = list(label_encoder_tumor.classes_) if models_loaded else []
        
        return render_template('analyze.html', 
                             user=user,
                             disease_classes=disease_classes,
                             tumor_classes=tumor_classes,
                             models_loaded=models_loaded)
    
    except Exception as e:
        print(f"Error in analyze: {e}")
        flash('An error occurred. Please try again.', 'error')
        return redirect(url_for('dashboard'))

@app.route('/history')
@login_required
def history():
    try:
        user = User.query.get(session['user_id'])
        if not user:
            flash('User not found. Please login again.', 'error')
            session.clear()
            return redirect(url_for('login'))
        
        all_analyses = Analysis.query.filter_by(user_id=user.id).order_by(Analysis.timestamp.desc()).all()
        return render_template('history.html', analyses=all_analyses, user=user)
    
    except Exception as e:
        print(f"Error in history: {e}")
        flash('An error occurred. Please try again.', 'error')
        return redirect(url_for('dashboard'))

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if not models_loaded:
        return jsonify({'error': 'Models not loaded. Please contact administrator.'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    model_type = request.form.get('model_type', 'disease')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            print(f"\n{'='*60}")
            print(f"Processing: {filename}")
            print(f"Model Type: {model_type}")
            print(f"{'='*60}")
            
            # Preprocess and extract features (EXACTLY as in training)
            img = preprocess_image(filepath)
            features = extract_all_features(img)
            features = features.reshape(1, -1)
            
            # Scale features
            if model_type == 'disease':
                features_scaled = scaler_disease.transform(features)
            else:  # tumor
                features_scaled = scaler_tumor.transform(features)
            
            # Get predictions from ALL models
            all_predictions = get_all_predictions(features_scaled, model_type)
            consensus_prediction = get_consensus_prediction(all_predictions)
            
            # Use XGBoost as primary prediction (most reliable)
            primary_model = 'XGBoost'
            if primary_model in all_predictions:
                primary_pred = all_predictions[primary_model]
                final_prediction = primary_pred['prediction']
                final_confidence = primary_pred['confidence']
            else:
                # Fallback to first available model
                first_model = next(iter(all_predictions.values()))
                final_prediction = first_model['prediction']
                final_confidence = first_model['confidence']
            
            # Save to database
            import json
            analysis = Analysis(
                user_id=session['user_id'],
                image_path=f'uploads/{filename}',
                model_type=model_type,
                prediction=final_prediction,
                confidence=final_confidence,
                all_predictions=json.dumps(all_predictions)
            )
            db.session.add(analysis)
            db.session.commit()
            
            print(f"✓ Consensus Prediction: {consensus_prediction}")
            print(f"✓ Primary Prediction ({primary_model}): {final_prediction} ({final_confidence:.2f}%)")
            for model_name, pred in all_predictions.items():
                print(f"  {model_name}: {pred['prediction']} ({pred['confidence']:.2f}%)")
            print(f"{'='*60}\n")
            
            return jsonify({
                'success': True,
                'prediction': final_prediction,
                'confidence': final_confidence,
                'consensus': consensus_prediction,
                'all_predictions': all_predictions,
                'image_path': f'/static/uploads/{filename}',
                'analysis_id': analysis.id,
                'model_type': model_type
            })
        
        except Exception as e:
            print(f"\n❌ Error during prediction: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/analysis/<int:analysis_id>')
@login_required
def analysis_detail(analysis_id):
    try:
        user = User.query.get(session['user_id'])
        if not user:
            flash('User not found. Please login again.', 'error')
            session.clear()
            return redirect(url_for('login'))
        
        analysis = Analysis.query.get_or_404(analysis_id)
        
        # Check if analysis belongs to current user
        if analysis.user_id != session['user_id']:
            flash('Access denied', 'error')
            return redirect(url_for('history'))
        
        # Parse all predictions
        import json
        all_predictions = json.loads(analysis.all_predictions) if analysis.all_predictions else {}
        
        return render_template('analysis_detail.html', 
                             analysis=analysis, 
                             all_predictions=all_predictions,
                             user=user)
    
    except Exception as e:
        print(f"Error in analysis_detail: {e}")
        flash('An error occurred. Please try again.', 'error')
        return redirect(url_for('history'))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)