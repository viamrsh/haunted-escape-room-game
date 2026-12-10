# %%writefile /content/drive/My\ Drive/haunted_escape_room/train.py
import os
import json
import random
import textwrap
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import argparse
from PIL import Image, ImageDraw, ImageFont
import sys
from tqdm import tqdm
sys.path.append('/content/drive/My Drive/haunted escape room')

from app.config import Config
from app.ai.llm_module import LLMModel  # Ensure LLMModel uses PositionalEncoding(max_len=5000) with batch_first=True
from app.ai.gan_module import GANGenerator, GANDiscriminator

##########################################
# Define OUTPUT_BASE_DIR
##########################################
OUTPUT_BASE_DIR = Config.GHOST_DIR

##########################################
# Helper Functions: Cleaning and Tokenizing
##########################################
def clean_text(sentence: str) -> str:
    return sentence.replace("<color=", "").replace(">", " ").replace("</color>", " ")

def tokenize(sentence, word2idx):
    return [word2idx.get(word.lower(), word2idx["<UNK>"]) for word in clean_text(sentence).split()]

##########################################
# Data Loading Functions
##########################################
def load_riddles_from_csv(csv_path):
    """
    Load texts from a CSV file using the 'clue' column
    (since your CSV files for riddles have columns: rowid, clue, answer, etc.)
    """
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return []
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    print(f"CSV columns in {os.path.basename(csv_path)}: {df.columns.tolist()}")
    # Use "clue" column if available
    if "clue" in df.columns:
        return df["clue"].astype(str).tolist()
    elif "Riddle" in df.columns:
        return df["Riddle"].astype(str).tolist()
    else:
        print(f"Neither 'clue' nor 'Riddle' found in {csv_path}.")
        return []

def load_sudoku_from_csv(csv_path):
    """
    Load sudoku puzzles from a CSV file using the 'puzzle' column.
    """
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return []
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    if "puzzle" not in df.columns:
        print(f"Column 'puzzle' not found in {csv_path}.")
        return []
    return df["puzzle"].astype(str).tolist()

def load_mix_letters_from_csv(csv_path):
    """
    Load words from a CSV file using the 'word' column.
    """
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return []
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    if "word" not in df.columns:
        print(f"Column 'word' not found in {csv_path}.")
        return []
    return df["word"].astype(str).tolist()

def load_all_training_texts():
    texts = []
    # Riddles: from times.csv and big_dave.csv (using 'clue' column)
    riddles_dir = os.path.join(Config.BASE_DIR, "llm", "riddles")
    times_csv = os.path.join(riddles_dir, "Riddles.csv")
    big_dave_csv = os.path.join(riddles_dir, "mbig_dave.csv")
    texts += load_riddles_from_csv(times_csv)
    texts += load_riddles_from_csv(big_dave_csv)

    # Sudoku puzzles
    sudoku_csv = os.path.join(Config.BASE_DIR, "llm", "sudoku",  "nsudoku.csv")
    texts += load_sudoku_from_csv(sudoku_csv)

    # Mix-of-letters
    mix_folder = os.path.join(Config.BASE_DIR, "llm",  "mmixing of letters")
    valid_guesses_csv = os.path.join(mix_folder, "valid_guesses.csv")
    valid_solutions_csv = os.path.join(mix_folder, "valid_solutions.csv")
    texts += load_mix_letters_from_csv(valid_guesses_csv)
    texts += load_mix_letters_from_csv(valid_solutions_csv)

    # If no data is found, use dummy data
    if not texts:
        print("No data found, using dummy texts")
        texts = [
            "the ghost is near", "escape the curse", "haunted mansion", "beware the spirits",
            "find the hidden key", "riddle of doom", "mysterious corridor", "lost in the dark",
            "ancient symbols", "hidden passage", "ghostly whispers", "eerie shadows",
            "cryptic message", "spectral apparition", "phantom presence", "haunted portrait"
        ]

    return texts

##########################################
# Vocabulary and Dataset Setup
##########################################
def build_vocab(sentences, min_freq=1):
    word_freq = {}
    for sentence in sentences:
        c = clean_text(sentence)
        for word in c.split():
            word = word.lower()
            word_freq[word] = word_freq.get(word, 0) + 1
    vocab = {word for word, freq in word_freq.items() if freq >= min_freq}
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word in sorted(vocab):
        word2idx[word] = len(word2idx)
    return word2idx

class TextDataset(Dataset):
    def __init__(self, sentences, word2idx, max_seq_len=20):
        self.data = []
        for sentence in sentences:
            tokens = self.tokenize(sentence, word2idx)
            if len(tokens) < max_seq_len:
                tokens += [word2idx["<PAD>"]] * (max_seq_len - len(tokens))
            else:
                tokens = tokens[:max_seq_len]
            self.data.append(torch.tensor(tokens, dtype=torch.long))

    def tokenize(self, sentence, word2idx):
        c = clean_text(sentence)
        return [word2idx.get(word.lower(), word2idx["<UNK>"]) for word in c.split()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

##########################################
# Training Routines: LLM and GAN
##########################################
def train_llm():
    texts = load_all_training_texts()
    print(f"Loaded {len(texts)} training texts.")

    vocab = build_vocab(texts)
    vocab_path = os.path.join(Config.GHOST_DIR, "vocab.json")
    os.makedirs(Config.GHOST_DIR, exist_ok=True)
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)
    print(f"Vocabulary saved with size: {len(vocab)}")

    vocab_size = len(vocab)
    pad_idx = vocab["<PAD>"]

    dataset = TextDataset(texts, vocab, max_seq_len=20)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = LLMModel(
        vocab_size=vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        max_seq_length=20  # Training on sequences of length 20.
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    num_epochs = 1000  # Changed to 25 epochs
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            batch = batch.to(device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            optimizer.zero_grad()
            outputs = model(inputs)  # (batch, seq_len-1, vocab_size)
            outputs = outputs.reshape(-1, vocab_size)
            targets = targets.reshape(-1)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"[LLM] Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f}", flush=True)

    model_path = os.path.join(Config.GHOST_DIR, "llm_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"LLM model saved to: {model_path}")
    return model, vocab

def train_gan():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load vocabulary.
    vocab_path = os.path.join(Config.GHOST_DIR, "vocab.json")
    if not os.path.exists(vocab_path):
        print("Vocabulary file not found. Please run train_llm() first.")
        exit(1)
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    vocab_size = len(vocab)
    pad_idx = vocab["<PAD>"]

    noise_dim = 100
    gan_generator = GANGenerator(noise_dim=noise_dim, vocab_size=vocab_size, llm_d_model=128).to(device)
    gan_discriminator = GANDiscriminator().to(device)

    llm_weights_path = os.path.join(Config.GHOST_DIR, "llm_model.pth")
    if not os.path.exists(llm_weights_path):
        print("LLM weights not found. Please run train_llm() first.")
        exit(1)
    gan_generator.llm.load_state_dict(torch.load(llm_weights_path, map_location=device))
    print("Loaded trained LLM weights into GAN generator.", flush=True)

    # Dummy image dataset.
    class DummyImageDataset(Dataset):
        def __init__(self, num_samples=500):
            self.num_samples = num_samples
        def __len__(self):
            return self.num_samples
        def __getitem__(self, idx):
            return torch.randn(3, 64, 64)
    image_dataset = DummyImageDataset(num_samples=500)
    image_dataloader = DataLoader(image_dataset, batch_size=16, shuffle=True)

    # Prepare dummy text data for GAN conditioning using vocabulary keys.
    dummy_texts = list(vocab.keys())
    def tokenize_text(text):
        return [vocab.get(word.lower(), vocab["<UNK>"]) for word in clean_text(text).split()]
    text_data_list = [torch.tensor(tokenize_text(word), dtype=torch.long) for word in dummy_texts]
    max_seq_len = 20
    padded_texts = []
    for tokens in text_data_list:
        if len(tokens) < max_seq_len:
            tokens = torch.cat([tokens, torch.zeros(max_seq_len - len(tokens), dtype=torch.long)])
        else:
            tokens = tokens[:max_seq_len]
        padded_texts.append(tokens)
    text_data = torch.stack(padded_texts)
    num_texts = text_data.size(0)

    adversarial_loss = nn.BCELoss()
    optimizer_G = torch.optim.Adam(gan_generator.parameters(), lr=1e-3)
    optimizer_D = torch.optim.Adam(gan_discriminator.parameters(), lr=1e-3)

    num_epochs = 1000  # Changed to 25 epochs
    gan_generator.train()
    gan_discriminator.train()

    for epoch in range(num_epochs):
        d_loss_sum = 0
        g_loss_sum = 0
        batch_count = 0

        for real_images in tqdm(image_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)

            optimizer_D.zero_grad()
            real_loss = adversarial_loss(gan_discriminator(real_images), valid)

            noise = torch.randn(batch_size, noise_dim).to(device)
            indices = torch.randint(0, num_texts, (batch_size,))
            text_batch = text_data[indices].to(device)

            fake_images = gan_generator(noise, text_batch)
            fake_loss = adversarial_loss(gan_discriminator(fake_images.detach()), fake)

            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
            gen_loss = adversarial_loss(gan_discriminator(fake_images), valid)
            gen_loss.backward()
            optimizer_G.step()

            d_loss_sum += d_loss.item()
            g_loss_sum += gen_loss.item()
            batch_count += 1

        avg_d_loss = d_loss_sum / batch_count
        avg_g_loss = g_loss_sum / batch_count
        print(f"[GAN] Epoch {epoch+1}/{num_epochs} - D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}", flush=True)

        # Save intermediate models every 5 epochs
        if (epoch + 1) % 5 == 0:
            intermediate_gen_path = os.path.join(Config.GHOST_DIR, f"gan_generator_epoch_{epoch+1}.pth")
            torch.save(gan_generator.state_dict(), intermediate_gen_path)
            print(f"Saved intermediate generator at epoch {epoch+1}")

    gan_gen_save_path = os.path.join(Config.GHOST_DIR, "gan_generator.pth")
    gan_disc_save_path = os.path.join(Config.GHOST_DIR, "gan_discriminator.pth")
    torch.save(gan_generator.state_dict(), gan_gen_save_path)
    torch.save(gan_discriminator.state_dict(), gan_disc_save_path)
    print(f"GAN generator saved to: {gan_gen_save_path}", flush=True)
    print(f"GAN discriminator saved to: {gan_disc_save_path}", flush=True)
    return gan_generator, gan_discriminator

def generate_samples(generator, vocab, device, num_samples=5):
    """Generate and save sample images from the trained GAN"""
    # Create a reverse mapping from index to word
    idx2word = {idx: word for word, idx in vocab.items()}

    # Select some sample prompts
    sample_prompts = [
        "the ghost is near",
        "haunted mansion",
        "mysterious corridor",
        "ancient symbols",
        "ghostly whispers"
    ]

    # Tokenize the prompts
    tokenized_prompts = []
    for prompt in sample_prompts:
        tokens = [vocab.get(word.lower(), vocab["<UNK>"]) for word in prompt.split()]
        if len(tokens) < 20:
            tokens += [vocab["<PAD>"]] * (20 - len(tokens))
        else:
            tokens = tokens[:20]
        tokenized_prompts.append(tokens)

    text_inputs = torch.tensor(tokenized_prompts, dtype=torch.long).to(device)

    # Generate images
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, generator.noise_dim).to(device)
        fake_images = generator(noise, text_inputs)

    # Convert to PIL images and save
    from torchvision.utils import save_image
    os.makedirs(os.path.join(Config.GHOST_DIR, "samples"), exist_ok=True)
    for i in range(num_samples):
        img_path = os.path.join(Config.GHOST_DIR, "samples", f"sample_{i}.png")
        save_image(fake_images[i], img_path, normalize=True)
        print(f"Saved sample image to {img_path}")
if __name__ == "__main__":
    #parser = argparse.ArgumentParser(description='Train LLM and GAN models')
    #parser.add_argument('--mode', type=str, default='all', choices=['llm', 'gan', 'all'],
    #                    help='Which model to train (llm, gan, or all)')
    #args = parser.parse_args() # This line causes SystemExit: 2 in Jupyter Notebook

    # Manually set the mode (change 'all' to 'llm' or 'gan' for specific modes)
    args = type('', (), {})()  # Create an empty object to simulate argparse
    args.mode = 'all'  # Change to 'llm', 'gan', or 'all' based on what you want to do

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    if args.mode == 'llm':
        llm_model, vocab = train_llm()
    elif args.mode == 'gan':
        train_gan()
    else:  # 'all'
        llm_model, vocab = train_llm()
        gan_generator, gan_discriminator = train_gan()
        # Generate some sample images
        generate_samples(gan_generator, vocab, device)
