import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler
from transformers import BertTokenizer, BertForQuestionAnswering, get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
print(os.listdir('/content/drive/My Drive/haunted escape room/llm/riddles'))

# Define constants
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 2e-5
WARMUP_STEPS = 0.1
WEIGHT_DECAY = 0.01
MODEL_NAME = 'bert-base-uncased'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create a dataset class for riddles
class RiddleDataset(Dataset):
    def __init__(self, riddles, answers, hints, tokenizer, max_length=MAX_LENGTH):
        self.riddles = riddles
        self.answers = answers
        self.hints = hints
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.riddles)

    def __getitem__(self, idx):
        riddle = str(self.riddles[idx])
        answer = str(self.answers[idx])
        hint = str(self.hints[idx]) if self.hints is not None else ""

        # Combine riddle with hint if available
        if hint and hint != "nan":
            input_text = riddle + " [SEP] " + hint
        else:
            input_text = riddle

        # Tokenize inputs
        encoding = self.tokenizer.encode_plus(
            input_text,
            answer,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten(),
            'riddle_text': riddle,
            'answer_text': answer,
            'hint_text': hint
        }

# Augment the riddle dataset
def augment_riddle_data(df):
    augmented_df = df.copy()
    new_rows = []

    for _, row in df.iterrows():
        riddle = row['Riddle']
        answer = row['Answer']
        hint = row['Hint'] if 'Hint' in row else ""

        # Variation 1: Rephrase "What am I?" to "Can you guess what I am?"
        if "What am I?" in riddle:
            new_riddle = riddle.replace("What am I?", "Can you guess what I am?")
            new_rows.append({
                'Riddle': new_riddle,
                'Answer': answer,
                'Hint': hint
            })

        # Variation 2: Replace "I have" with "I possess"
        if "I have" in riddle:
            new_riddle = riddle.replace("I have", "I possess")
            new_rows.append({
                'Riddle': new_riddle,
                'Answer': answer,
                'Hint': hint
            })

        # Variation 3: Add "Riddle me this:" prefix
        new_riddle = "Riddle me this: " + riddle
        new_rows.append({
            'Riddle': new_riddle,
            'Answer': answer,
            'Hint': hint
        })

    # Add new rows to the dataframe
    augmented_df = pd.concat([augmented_df, pd.DataFrame(new_rows)], ignore_index=True)

    return augmented_df

# Load and prepare the dataset
def load_riddle_dataset(csv_path, tokenizer, augment=True, test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)

    # Clean the data
    df = df.dropna(subset=['Riddle', 'Answer'])

    # Augment data if requested
    if augment:
        df = augment_riddle_data(df)
        print(f"Data augmented: {len(df)} examples")

    # Split into train and validation sets
    train_df, val_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    # Create datasets
    train_dataset = RiddleDataset(
        train_df['Riddle'].values,
        train_df['Answer'].values,
        train_df['Hint'].values if 'Hint' in train_df.columns else None,
        tokenizer
    )

    val_dataset = RiddleDataset(
        val_df['Riddle'].values,
        val_df['Answer'].values,
        val_df['Hint'].values if 'Hint' in val_df.columns else None,
        tokenizer
    )

    # Create dataloaders
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=BATCH_SIZE
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    return train_dataloader, val_dataloader, train_df, val_df

# Define the model
class RiddleSolverModel(torch.nn.Module):
    def __init__(self, model_name=MODEL_NAME):
        super(RiddleSolverModel, self).__init__()
        self.bert = BertForQuestionAnswering.from_pretrained(model_name)

        # Add specialized layers for riddle understanding
        self.hidden_size = self.bert.config.hidden_size

        # Metaphor understanding layer
        self.metaphor_layer = torch.nn.Linear(self.hidden_size, self.hidden_size)

        # Wordplay detection layer
        self.wordplay_layer = torch.nn.Linear(self.hidden_size, self.hidden_size)

        # Final prediction layer
        self.classifier = torch.nn.Linear(self.hidden_size * 3, 1)

        # Dropout for regularization
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )

        # Extract features from BERT
        sequence_output = outputs.start_logits
        pooled_output = sequence_output[:, 0, :]  # [CLS] token representation

        # Process through specialized layers
        metaphor_features = torch.relu(self.metaphor_layer(pooled_output))
        wordplay_features = torch.relu(self.wordplay_layer(pooled_output))

        # Combine features
        combined_features = torch.cat([
            pooled_output,
            metaphor_features,
            wordplay_features
        ], dim=1)

        # Apply dropout
        combined_features = self.dropout(combined_features)

        # Final prediction
        logits = self.classifier(combined_features)

        return logits

# Predict answer for a riddle
def predict_answer(model, tokenizer, riddle, all_possible_answers=None):
    model.eval()

    # If no answers provided, use all answers from the dataset
    if all_possible_answers is None:
        # Load the dataset to get all possible answers
        df = pd.read_csv('/content/drive/My Drive/haunted escape room/llm/riddles/riddlea')
        all_possible_answers = df['Answer'].unique()

    best_score = -float('inf')
    best_answer = None

    for answer in all_possible_answers:
        # Tokenize the riddle and answer pair
        encoding = tokenizer.encode_plus(
            riddle,
            str(answer),
            add_special_tokens=True,
            max_length=MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors='pt'
        )

        # Move to device
        input_ids = encoding['input_ids'].to(DEVICE)
        attention_mask = encoding['attention_mask'].to(DEVICE)
        token_type_ids = encoding['token_type_ids'].to(DEVICE)

        # Get prediction score
        with torch.no_grad():
            score = model(input_ids, attention_mask, token_type_ids)
            score = score.item()

        # Update best answer if score is higher
        if score > best_score:
            best_score = score
            best_answer = answer

    return best_answer

# Train the model
def train_riddle_solver(model, train_dataloader, val_dataloader, tokenizer, epochs=EPOCHS):
    # Move model to device
    model.to(DEVICE)

    # Set up optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Calculate total training steps
    total_steps = len(train_dataloader) * epochs

    # Set up learning rate scheduler
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(WARMUP_STEPS * total_steps),
        num_training_steps=total_steps
    )

    # Loss function
    criterion = torch.nn.BCEWithLogitsLoss()

    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }

    # Training loop
    best_val_accuracy = 0
    for epoch in range(epochs):
        print(f"\n{'='*20} Epoch {epoch+1}/{epochs} {'='*20}")

        # Training phase
        model.train()
        train_loss = 0
        progress_bar = tqdm(train_dataloader, desc="Training")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            token_type_ids = batch['token_type_ids'].to(DEVICE)

            # Clear gradients
            model.zero_grad()

            # Forward pass
            outputs = model(input_ids, attention_mask, token_type_ids)

            # Create target: 1 for correct answer
            targets = torch.ones_like(outputs)

            # Calculate loss
            loss = criterion(outputs, targets)

            # Backward pass
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # Update parameters
            optimizer.step()

            # Update learning rate
            scheduler.step()

            # Update training loss
            train_loss += loss.item()

            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})

        # Calculate average training loss
        avg_train_loss = train_loss / len(train_dataloader)
        history['train_loss'].append(avg_train_loss)
        print(f"Average training loss: {avg_train_loss:.4f}")

        # Validation phase
        model.eval()
        val_loss = 0
        val_accuracy = 0
        total_examples = 0

        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validation"):
                # Move batch to device
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                token_type_ids = batch['token_type_ids'].to(DEVICE)
                riddles = batch['riddle_text']
                correct_answers = batch['answer_text']

                # Forward pass
                outputs = model(input_ids, attention_mask, token_type_ids)

                # Create target: 1 for correct answer
                targets = torch.ones_like(outputs)

                # Calculate loss
                loss = criterion(outputs, targets)
                val_loss += loss.item()

                # Evaluate accuracy by predicting answers
                for i, riddle in enumerate(riddles):
                    predicted_answer = predict_answer(model, tokenizer, riddle)
                    if predicted_answer.lower() == correct_answers[i].lower():
                        val_accuracy += 1
                    total_examples += 1

        # Calculate average validation loss and accuracy
        avg_val_loss = val_loss / len(val_dataloader)
        val_accuracy = val_accuracy / total_examples

        history['val_loss'].append(avg_val_loss)
        history['val_accuracy'].append(val_accuracy)

        print(f"Validation Loss: {avg_val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")

        # Save the best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_riddle_solver_model.pt')
            print("Saved best model checkpoint!")

    # Plot training history
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')

    plt.subplot(1, 2, 2)
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Validation Accuracy')

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

    return model, history

# Evaluate the model
def evaluate_model(model, tokenizer, test_dataloader):
    model.eval()

    correct = 0
    total = 0
    predictions = []
    ground_truths = []

    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating"):
            riddles = batch['riddle_text']
            correct_answers = batch['answer_text']

            for i, riddle in enumerate(riddles):
                predicted_answer = predict_answer(model, tokenizer, riddle)

                # Convert to lowercase for comparison
                pred_lower = predicted_answer.lower()
                true_lower = correct_answers[i].lower()

                # Check if prediction is correct
                if pred_lower == true_lower:
                    correct += 1

                # Store predictions and ground truths
                predictions.append(pred_lower)
                ground_truths.append(true_lower)

                total += 1

    # Calculate accuracy
    accuracy = correct / total

    # Print results
    print(f"Evaluation Results:")
    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.4f}")

    # Sample of predictions
    print("\nSample Predictions:")
    for i in range(min(10, total)):
        print(f"Riddle: {test_dataloader.dataset.riddles[i]}")
        print(f"True Answer: {ground_truths[i]}")
        print(f"Predicted Answer: {predictions[i]}")
        print("-" * 50)

    return {
        'accuracy': accuracy,
        'predictions': predictions,
        'ground_truths': ground_truths
    }

# Main function
def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Using device: {DEVICE}")

    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    # Load dataset
    print("Loading dataset...")
    riddle_csv_path = '/content/drive/My Drive/haunted escape room/llm/riddles/Riddles.csv' # Corrected path

    # Check if the file exists
    if not os.path.exists(riddle_csv_path):
        raise FileNotFoundError(f"Riddle CSV file not found at: {riddle_csv_path}")

    train_dataloader, val_dataloader, train_df, val_df = load_riddle_dataset(
        riddle_csv_path,  # Use the corrected path
        tokenizer,
        augment=True
    )


    print(f"Training on {len(train_df)} examples, validating on {len(val_df)} examples")

    # Initialize model
    print("Initializing model...")
    model = RiddleSolverModel()

    # Train model
    print("Starting training...")
    trained_model, history = train_riddle_solver(
        model,
        train_dataloader,
        val_dataloader,
        tokenizer,
        epochs=EPOCHS
    )

    # Save the final model
    torch.save(trained_model.state_dict(), 'final_riddle_solver_model.pt')
    print("Training complete! Final model saved.")

    # Evaluate the model
    print("Evaluating model...")
    evaluation_results = evaluate_model(trained_model, tokenizer, val_dataloader)

    # Test with a sample riddle
    sample_riddle = "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?"
    predicted_answer = predict_answer(trained_model, tokenizer, sample_riddle)
    print(f"\nSample Riddle: {sample_riddle}")
    print(f"Predicted Answer: {predicted_answer}")

    # Additional test riddles
    test_riddles = [
        "What has a head and a tail that are only made of gold?",
        "I have branches, but no fruit, trunk or leaves. What am I?",
        "What has keys, but no locks; space, but no room; you can enter, but not go in?"
    ]

    print("\nTesting additional riddles:")
    for riddle in test_riddles:
        answer = predict_answer(trained_model, tokenizer, riddle)
        print(f"Riddle: {riddle}")
        print(f"Predicted Answer: {answer}\n")

if __name__ == "__main__":
    main()
