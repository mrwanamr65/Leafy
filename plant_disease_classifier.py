import torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms
from PIL import Image
import os

class PlantDiseaseClassifier:
    def __init__(self, multi_model_path, binary_model_path, multi_classes, binary_classes, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.multi_classes = multi_classes
        self.binary_classes = binary_classes
        self.multi_model = self._build_model(len(self.multi_classes))
        self._load_weights(self.multi_model, multi_model_path)
        self.binary_model = self._build_model(len(self.binary_classes))
        self._load_weights(self.binary_model, binary_model_path)
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _build_model(self, num_classes):
        model = models.efficientnet_b0(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        return model.to(self.device)

    def _load_weights(self, model, path):
        if os.path.exists(path):
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
        else:
            raise FileNotFoundError(f"Weights file not found: {path}")

    def predict(self, image_path):
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
     
            bin_outputs = self.binary_model(input_tensor)
            _, bin_pred = torch.max(bin_outputs, 1)
            
            if self.binary_classes[bin_pred.item()] == 'Healthy':
                return "Healthy"
            
    
            multi_outputs = self.multi_model(input_tensor)
            _, multi_pred = torch.max(multi_outputs, 1)
            return self.multi_classes[multi_pred.item()]