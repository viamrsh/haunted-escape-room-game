# generate_image_for_vae.py
# This script assembles 25 room folders using a diffusion pipeline to generate images.
# Each room folder will contain:
#   • 2 generated door images,
#   • 4 generated atmosphere images,
#   • 1 generated hallowean image,
#   • 2 riddle images (copied from a pre-generated folder),
#   • 1 sudoku image (copied from a pre-generated folder),
#   • 2 guess-word images (copied from a pre-generated folder),
#   • 1 ghost GIF (generated from a random ghost video).
#
# IMPORTANT:
# - Install required packages:
#      !pip install diffusers accelerate transformers safetensors imageio opencv-python-headless
# - Log in to Hugging Face using:
#      !huggingface-cli login
#   or set your HF_TOKEN environment variable.
# - If you don’t have access to the gated model "black-forest-labs/FLUX.1-dev",
#   the code will fall back to a public model.
#
# Adjust folder paths as needed.

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

import os
import random
import shutil
import imageio
import numpy as np
import cv2
import torch
from diffusers import DiffusionPipeline
from PIL import Image, ImageFilter

##############################################
# Set Base Paths – adjust these if your folder structure differs
##############################################
BASE_PATH = '/content/drive/My Drive/haunted escape room'
ASSETS_PATH = os.path.join(BASE_PATH, 'asserts')
RIDDLE_TEXT_DIR = os.path.join(BASE_PATH, 'models', 'riddle')
SUDOKU_TEXT_DIR = os.path.join(BASE_PATH, 'models', 'sudoku')
GUESS_TEXT_DIR = os.path.join(BASE_PATH, 'models', 'valid_guesses')
GHOST_VIDEO_DIR = os.path.join(ASSETS_PATH, 'video')
ROOMS_OUTPUT_DIR = os.path.join(BASE_PATH, 'models', 'rooms')
os.makedirs(ROOMS_OUTPUT_DIR, exist_ok=True)

##############################################
# Folder Check Function
##############################################
def check_folder(path):
    if not os.path.exists(path):
        print(f"Warning: Folder not found: {path}. Please verify your Drive structure.")

for folder in [os.path.join(ASSETS_PATH, 'door'),
               os.path.join(ASSETS_PATH, 'atmosphere'),
               os.path.join(ASSETS_PATH, 'ghost'),
               os.path.join(ASSETS_PATH, 'hallowean'),
               RIDDLE_TEXT_DIR, SUDOKU_TEXT_DIR, GUESS_TEXT_DIR, GHOST_VIDEO_DIR]:
    check_folder(folder)

##############################################
# Define Prompts for Diffusion Image Generation
##############################################
DOOR_PROMPT = "a photo-realistic haunted wooden door with eerie lighting"
ATMOSPHERE_PROMPT = "a dark, haunted mansion corridor with decaying walls and thick fog"
HALLOWEAN_PROMPT = "a spooky hallowean room with ghostly figures and dim, eerie lighting"

##############################################
# Set Hugging Face Token
##############################################
hf_token = os.getenv("HF_TOKEN")
if hf_token is None:
    hf_token = input("HF_TOKEN not found. Please enter your Hugging Face token: ")

##############################################
# Load Pre-trained Diffusion Pipeline (FLUX.1-dev)
##############################################
# Try to load the gated model; if access is not permitted, you can add a fallback here.
try:
    pipe = DiffusionPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        torch_dtype=torch.float16,
        use_auth_token=hf_token
    )
    print("✅ Gated model FLUX.1-dev loaded successfully.")
except Exception as e:
    print("⚠ Could not load FLUX.1-dev. Falling back to public model 'runwayml/stable-diffusion-v1-5'.")
    pipe = DiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        use_auth_token=hf_token  # Token is optional for public models
    )

# Enable CPU offload only if CUDA is available
if torch.cuda.is_available():
    pipe.enable_model_cpu_offload()
else:
    print("Warning: CUDA is not available; skipping model CPU offload.")

##############################################
# Helper Function: Generate Image from Prompt
##############################################
def generate_image(prompt, num_inference_steps=50, guidance_scale=7.5):
    image = pipe(prompt, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale).images[0]
    return image

##############################################
# Helper Function: Copy a Random Image from a Folder
##############################################
def copy_random_image(source_dir, destination_path):
    if os.path.exists(source_dir):
        files = [f for f in os.listdir(source_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        if files:
            chosen = random.choice(files)
            shutil.copy(os.path.join(source_dir, chosen), destination_path)
        else:
            print(f"No images found in {source_dir}")
    else:
        print(f"Source directory not found: {source_dir}")

##############################################
# Helper Function: Generate a Ghost GIF from Video
##############################################
def generate_ghost_gif(video_dir, output_path, num_frames=10, fps=10):
    if not os.path.exists(video_dir):
        print(f"Ghost video directory not found: {video_dir}")
        return
    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(('.mp4','.avi','.mov'))]
    if not video_files:
        print(f"No video files found in {video_dir}")
        return
    video_path = os.path.join(video_dir, random.choice(video_files))
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < num_frames:
        indices = list(range(frame_count))
    else:
        indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
    frames = []
    current_frame = 0
    ret, frame = cap.read()
    while ret:
        if current_frame in indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            frames.append(pil_img)
        current_frame += 1
        ret, frame = cap.read()
    cap.release()
    if frames:
        imageio.mimsave(output_path, frames, duration=1.0/fps)
        print(f"✅ Ghost GIF saved at: {output_path}")
    else:
        print("No frames extracted from video.")

##############################################
# Assemble 25 Room Folders
##############################################
def assemble_rooms(num_rooms=25):
    for room_num in range(1, num_rooms+1):
        room_dir = os.path.join(ROOMS_OUTPUT_DIR, f"room_{room_num:02d}")
        os.makedirs(room_dir, exist_ok=True)
        print(f"Generating content for Room {room_num}...")

        # Generate 2 door images
        for i in range(1, 3):
            door_img = generate_image(DOOR_PROMPT)
            door_path = os.path.join(room_dir, f"door_{i}.png")
            door_img.save(door_path)

        # Generate 4 atmosphere images
        for i in range(1, 5):
            atmos_img = generate_image(ATMOSPHERE_PROMPT)
            atmos_path = os.path.join(room_dir, f"atmosphere_{i}.png")
            atmos_img.save(atmos_path)

        # Generate 1 hallowean image
        hall_img = generate_image(HALLOWEAN_PROMPT)
        hall_path = os.path.join(room_dir, "hallowean.png")
        hall_img.save(hall_path)

        # Copy 2 riddle images from pre-generated folder
        for i in range(1, 3):
            dest_path = os.path.join(room_dir, f"riddle_{i}.png")
            copy_random_image(RIDDLE_TEXT_DIR, dest_path)

        # Copy 1 sudoku image from pre-generated folder
        sudoku_dest = os.path.join(room_dir, "sudoku.png")
        copy_random_image(SUDOKU_TEXT_DIR, sudoku_dest)

        # Copy 2 guess word images from pre-generated folder
        for i in range(1, 3):
            dest_path = os.path.join(room_dir, f"guess_{i}.png")
            copy_random_image(GUESS_TEXT_DIR, dest_path)

        # Generate ghost GIF from a random ghost video
        ghost_gif_path = os.path.join(room_dir, "ghost.gif")
        generate_ghost_gif(GHOST_VIDEO_DIR, ghost_gif_path, num_frames=10, fps=10)

        print(f"Room {room_num} assembled.")
    print("✅ All rooms have been assembled successfully.")

##############################################
# Main Routine
##############################################
if __name__ == "__main__":
    assemble_rooms(num_rooms=25)
