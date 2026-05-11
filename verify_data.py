import os

# The exact path you provided
data_path = r"D:\Plant Disease Detection\dataset"

# List all folders (these are your "classes")
folders = os.listdir(data_path)

print(f"Checking dataset at: {data_path}")
print("-" * 30)

total_images = 0

for folder in folders:
    folder_path = os.path.join(data_path, folder)
    
    # Make sure we are looking at a folder, not a random file
    if os.path.isdir(folder_path):
        images = os.listdir(folder_path)
        count = len(images)
        total_images += count
        print(f"Class: {folder:<40} | Images: {count}")

print("-" * 30)
print(f"Total Classes: {len(folders)}")
print(f"Total Images:  {total_images}")