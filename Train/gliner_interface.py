import json
from gliner import GLiNER

import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

import warnings
from importlib.metadata import version
import argparse
version('GLiNER')

# Set the GLiNER model to be used (from HuggingFace)
model = GLiNER.from_pretrained("numind/NuNerZero")
model_name = "NuNerZero"
warnings.filterwarnings("ignore", category=UserWarning)


parser = argparse.ArgumentParser()
parser.add_argument("--run", type=int, choices=[1, 2, 3, 4, 5], required=True,
                    help="Run to replicate (1=Baseline, 2=SYN-Gold, 3=SYN-Gold+Silver, 4=EMB-Gold, 5=SYN+EMB-Gold)")
parser.add_argument("--test", action="store_true", help="Whether to use the official test set for predictions")
parser.add_argument("--finetune", action="store_true", help="Whether to finetune the model or just generate predictions with the pre-trained model")
args = parser.parse_args()

# Define the confidence threshold to be used in evaluation
THRESHOLD = 0.6

# Define whether the code should be used for fine-tuning
finetune_model = args.finetune

# Define the path to articles for which the final trained will generate predicted entities
generate_predictions = True
PATH_ARTICLES = "../Articles/json_format/articles_dev.json" 
PATH_TEST_ARTICLES = "../Articles/json_format/articles_test.json"
PATH_OUTPUT_NER_PREDICTIONS = "../Predictions/predicted_entities.json"

print('## LOADING TRAINING DATA ##')
PATH_GOLD_TRAIN = "data/train_gold.json"
PATH_SILVER_TRAIN = "data/train_silver.json"
PATH_SILVER_TRAIN_2025 = "data/train_silver_2025.json"
PATH_BRONZE_TRAIN = "data/train_bronze.json"
PATH_DEV = "data/dev.json"

PATH_AUGMENTED_GOLD_SYN = "data/train_gold_augmented_strategy_synonym_p15.json"
PATH_AUGMENTED_GOLD_EMB = "data/train_gold_augmented_entities_only_embeddings.json"
PATH_AUGMENTED_GOLD_SYN_EMB = "data/train_gold_augmented_synonym15_entities_only_embeddings.json"

PATH_AUGMENTED_SILVER_SYN = "data/train_silver_augmented_strategy_synonym_p15.json"
PATH_AUGMENTED_SILVER_2025_SYN = "data/train_silver2025_augmented_strategy_synonym_p15.json"

with open(PATH_DEV, 'r', encoding='utf-8') as file:
	eval_data = json.load(file)
     
def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
    
match args.run:
    case 1:
        train_data = load_json(PATH_GOLD_TRAIN)
    case 2:
        train_data = load_json(PATH_GOLD_TRAIN) + load_json(PATH_AUGMENTED_GOLD_SYN)
    case 3:
        train_data = (
        load_json(PATH_GOLD_TRAIN) + 
        load_json(PATH_AUGMENTED_GOLD_SYN) +
        load_json(PATH_SILVER_TRAIN) +
        load_json(PATH_AUGMENTED_SILVER_SYN) +
        load_json(PATH_SILVER_TRAIN_2025) + 
        load_json(PATH_AUGMENTED_SILVER_2025_SYN)
        )
    case 4:
        train_data = load_json(PATH_GOLD_TRAIN) + load_json(PATH_AUGMENTED_GOLD_EMB)
    case 5:
        train_data = load_json(PATH_GOLD_TRAIN) + load_json(PATH_AUGMENTED_GOLD_SYN_EMB)
    
print(f"Run {args.run}: loaded {len(train_data)} training instances.")

# converting entities-level train data to token-level 
new_data = []
for d in train_data:
    new_ner = []
    for s, f, c in d["ner"]:
        for i in range(s, f + 1):
            # labels are intended to be lower-case
            new_ner.append((i, i, c.lower()))
    new_d = {
        "tokenized_text": d["tokenized_text"],
        "ner": new_ner,
    }
    new_data.append(new_d)
train_data = new_data

# converting entities-level eval data to token-level 
new_data = []
for d in eval_data:
    new_ner = []
    for s, f, c in d["ner"]:
        for i in range(s, f + 1):
            # labels are intended to be lower-case
            new_ner.append((i, i, c.lower()))
    new_d = {
        "tokenized_text": d["tokenized_text"],
        "ner": new_ner,
    }
    new_data.append(new_d)
eval_data = new_data

from types import SimpleNamespace

# Define the hyperparameters in a config variable
config = SimpleNamespace(
    num_epochs=10, # regulate number of full passes over the training data
    eval_every=300,
    
    train_batch_size=4, # regulate batch size depending on GPU memory available.
    
    max_len=384, # maximum sentence length. 2048 for NuNerZero_long_context
    
    save_directory="logs", # log dir,
    device='cuda' if torch.cuda.is_available() else 'cpu', #'cuda', # training device - cpu or cuda

    warmup_ratio=0.1, # Other parameters
    lr_encoder=1e-5,
    lr_others=5e-5,
    freeze_token_rep=False,

    max_types=15,
    shuffle_types=True,
    random_drop=True,
    max_neg_type_ratio=1,
)

# * converting entities-level data to token-level data
# * making entity_types lower-cased!!!
eval_data = {
    "entity_types": [
        "anatomical location",
        "animal",
        "biomedical technique",
        "bacteria",
        "chemical",
        "dietary supplement",
        "ddf",
        "drug",
        "food",
        "gene",
        "human",
        "microbiome",
        "statistical technique",
    ],
    "samples": eval_data
}

print('## DEFINING TRAINING FUNCTION ##') 
def train(model, config, train_data, eval_data=None):
    model = model.to(config.device)

    # Set sampling parameters from config
    model.set_sampling_params(
        max_types=config.max_types,
        shuffle_types=config.shuffle_types,
        random_drop=config.random_drop,
        max_neg_type_ratio=config.max_neg_type_ratio,
        max_len=config.max_len
    )

    model.train()

    # Initialize data loaders
    train_loader = model.create_dataloader(train_data, batch_size=config.train_batch_size, shuffle=True)

    # Optimizer
    optimizer = model.get_optimizer(config.lr_encoder, config.lr_others, config.freeze_token_rep)

    total_steps = len(train_loader) * config.num_epochs
    pbar = tqdm(total=total_steps)

    if config.warmup_ratio < 1:
        num_warmup_steps = int(total_steps * config.warmup_ratio)
    else:
        num_warmup_steps = int(config.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps
    )

    step = 0
    best_f1 = 0
    best_step = 0
    
    for epoch in range(config.num_epochs):
        for x in train_loader:

            for k, v in x.items():
                if isinstance(v, torch.Tensor):
                    x[k] = v.to(config.device)

            loss = model(x)  # Forward pass

            # Check if loss is nan
            if torch.isnan(loss):
                continue

            loss.backward()  # Compute gradients
            optimizer.step()  # Update parameters
            scheduler.step()  # Update learning rate schedule
            optimizer.zero_grad()  # Reset gradients

            pbar.update(1)

            if (step + 1) % config.eval_every == 0:

                model.eval()

                if eval_data is not None:
                    results, f1 = model.evaluate(eval_data["samples"], flat_ner=True, threshold=THRESHOLD, batch_size=32,
                                        entity_types=eval_data["entity_types"])

                    print(f"Step={step} | F1={f1:.4f}\n{results}")
                    
                    # Track best F1 score
                    if f1 > best_f1:
                        best_f1 = f1
                        best_step = step
                        print(f"New best F1: {best_f1:.4f} at step {best_step}")

                if not os.path.exists(config.save_directory):
                    os.makedirs(config.save_directory)

                model.save_pretrained(f"{config.save_directory}/finetuned_{step}")

                model.train()

            step += 1

    return best_step, best_f1

if finetune_model:
    print('## LAUNCHING TRAINING ##')
    best_step, best_f1 = train(model, config, train_data, eval_data)

    print(f'## TRAINING COMPLETE: Best F1={best_f1:.4f} at step {best_step} ##')
    print('## LOADING BEST MODEL FOR INFERENCE ##')
    output_path = f"outputs/{model_name}_finetuned_T{str(THRESHOLD*100)}"
    best_checkpoint_path = f"{config.save_directory}/finetuned_{best_step}"
    
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    # Copy best checkpoint to outputs
    os.system(f'cp -r {best_checkpoint_path}/* {output_path}/')
    os.system(f'cp {output_path}/gliner_config.json {output_path}/config.json')

prediction_labels = [
    "anatomical location",
    "animal",
    "biomedical technique",
    "bacteria",
    "chemical",
    "dietary supplement",
    "DDF",
    "drug",
    "food",
    "gene",
    "human",
    "microbiome",
    "statistical technique" 
]

if generate_predictions:
    if not finetune_model:
        print(f"Generating predictions with pre-trained model for run {args.run}")
        model_path = f"../PretrainedModels/NuNerZero_run{args.run}_T60.0"
        md = GLiNER.from_pretrained(model_path, local_files_only=True)
        md.to(config.device)
    else :
        output_path = f"outputs/{model_name}_finetuned_T{str(THRESHOLD*100)}"
        print(f"## LOADING PRE-TRAINED MODEL {output_path} ##")
        md = GLiNER.from_pretrained(output_path, local_files_only=True)
        md.to(config.device)


    if args.test:
        print("Generating predictions for the official test set...")
        with open(PATH_TEST_ARTICLES, 'r', encoding='utf-8') as file:
            articles = json.load(file)
    else:
        print("Generating predictions for the dev set...")
        with open(PATH_ARTICLES, 'r', encoding='utf-8') as file:
            articles = json.load(file)

    print(f"len(articles): {len(articles)}")
    #entity_labels = eval_data['entity_types']
    entity_labels = prediction_labels

    # Dictionary to hold predicted entities
    # PMID -> {{'start_idx': ..., 'end_idx': ..., 'text_span': ..., 'entity_label': ..., 'score': ...}, ...}
    predictions = {} 

    for pmid, content in tqdm(articles.items(), total=len(articles), desc="Predicting entities..."):
        title = content['title']
        abstract = content['abstract']

        # Predict entities 
        title_entities = md.predict_entities(title, entity_labels, threshold=THRESHOLD, flat_ner=True, multi_label=False)
        abstract_entities = md.predict_entities(abstract, entity_labels, threshold=THRESHOLD, flat_ner=True, multi_label=False)

        # Adjust indices for predicted entities in the abstract
        for entity in abstract_entities:
            entity['start'] += len(title) + 1
            entity['end'] += len(title) + 1

        # Remove duplicates from predicted entities
        unique_entities = []
        seen_entities = set()

        # Remove duplicates from title entities and add tag field with value 't'
        for entity in title_entities:
            key = (entity['start'], entity['end'], entity['text'], entity['label'], entity['score'])
            if key not in seen_entities:
                tmp_entity = {
                    'start_idx': entity['start'],
                    'end_idx': entity['end'],
                    'tag': 't',
                    'text_span': entity['text'],
                    'entity_label': entity['label'],
                    'score': entity['score']
                }
                unique_entities.append(tmp_entity)
                seen_entities.add(key)

        # Remove duplicates from abstract entities and add tag field with value 'a'
        for entity in abstract_entities:
            key = (entity['start'], entity['end'], entity['text'], entity['label'], entity['score'])
            if key not in seen_entities:
                tmp_entity = {
                    'start_idx': entity['start'],
                    'end_idx': entity['end'],
                    'tag': 'a',
                    'text_span': entity['text'],
                    'entity_label': entity['label'],
                    'score': entity['score']
                }
                unique_entities.append(tmp_entity)
                seen_entities.add(key)

        predictions[pmid] = unique_entities
        articles[pmid]['pred_entities'] = unique_entities

    # Convert any non-serializable data if necessary
    def default_serializer(obj):
        if isinstance(obj, set):
            return list(obj)
        # Add other types if needed
        raise TypeError(f'Type {type(obj)} not serializable')
    
    with open(PATH_OUTPUT_NER_PREDICTIONS, 'w', encoding='utf-8') as f:
        json.dump(articles, f, ensure_ascii=False, indent=2, default=default_serializer)

    print(f"## Predictions have been exported in JSON format to '/{PATH_OUTPUT_NER_PREDICTIONS}' ##")

    
