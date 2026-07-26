import os
from plant_disease_classifier import PlantDiseaseClassifier

BINARY_CLASSES = ['Healthy', 'Diseased']
MULTI_CLASSES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 
    'Squash___Powdery_mildew', 'Squash___healthy', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___healthy'
]

classifier = PlantDiseaseClassifier(
    multi_model_path='best_checkpoint.pth',
    binary_model_path='binary_best_checkpoint.pth',
    multi_classes=MULTI_CLASSES,
    binary_classes=BINARY_CLASSES
)

test_dir = "test_samples"

print("Evaluation Started...\n" + "-"*50)

for class_folder in sorted(os.listdir(test_dir)):
    class_path = os.path.join(test_dir, class_folder)
    if os.path.isdir(class_path):
        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            try:
                prediction = classifier.predict(img_path)
                print(f"File: {img_file:<20} | True: {class_folder:<30} | Prediction: {prediction}")
            except Exception as e:
                print(f"Error on {img_file}: {e}")

print("-"*50 + "\nEvaluation Finished.")