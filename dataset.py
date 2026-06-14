import kagglehub

# Download latest version
path = kagglehub.dataset_download("wobotintelligence/face-mask-detection-dataset")

print("Path to dataset files:", path)