import os
import random
import subprocess
import zipfile

dataset_name = "abdallahalidev/plantvillage-dataset"
zip_name = "plantvillage-dataset.zip"
dest_dir = "test_samples"

print("Downloading dataset from Kaggle...")
subprocess.run(["kaggle", "datasets", "download", "-d", dataset_name])

print("Extracting 2 images per class...")
if not os.path.exists(dest_dir):
    os.makedirs(dest_dir)

with zipfile.ZipFile(zip_name, 'r') as zip_ref:
    all_files = zip_ref.namelist()
    color_files = [f for f in all_files if 'plantvillage dataset/color/' in f and f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    class_files = {}
    for f in color_files:
        class_name = f.split('/')[-2] 
        if class_name not in class_files:
            class_files[class_name] = []
        class_files[class_name].append(f)
        
    for class_name, files in class_files.items():
        selected_files = random.sample(files, min(2, len(files)))
        
        class_dest_dir = os.path.join(dest_dir, class_name)
        if not os.path.exists(class_dest_dir):
            os.makedirs(class_dest_dir)
            
        for file_path in selected_files:
            file_name = os.path.basename(file_path)
            with zip_ref.open(file_path) as source, open(os.path.join(class_dest_dir, file_name), 'wb') as target:
                target.write(source.read())

print("Cleaning up downloaded zip file...")
os.remove(zip_name)
print(f"Done! 2 images per class have been saved in '{dest_dir}'.")