# GutBrainIE-2026 NOVALINCS

Solution for the GutBrainIE-2026 shared task by team NOVALINCS. Code is adapted from the baseline code provided by the organizers, accessible [here](https://github.com/MMartinelli-hub/GutBrainIE_2026_Baseline).

## Requirements

This project expects the packages listed in `requirements.txt`.

Install them from the repository root with:

```bash
pip install -r requirements.txt
```

The pre-trained models and the model used for entity augmentation are available from this Google Drive link: <https://drive.google.com/drive/folders/19f9wYugmEUZZCX-j1W1V9MCr8-UpJQxk?usp=sharing>.

Place the pre-trained models in the `PretrainedModels` folder, and the word2vec model in the `Utils` folder.
Without the pre-trained models, generating predictions without training will not be possible.

The training and inference script uses PyTorch with CUDA 12.6 packages, so a GPU-enabled environment is recommended.

## Project Layout

- `Train` contains the main training and prediction script.
- `Eval` contains submission validation utilities.
- `Articles` and `Annotations` contain the dataset files used by the script.
- `PretrainedModels` contains the pre-trained GLiNER checkpoints for each run.
- `Predictions` is where prediction output is written.
- `Utils` contains additional scripts that are necessary for the project.

## Running the Code

The main entry point is `Train/gliner_interface.py`.

Run it from the `Train` directory because the script uses relative paths for the data files:

```bash
cd Train
python gliner_interface.py --run 1
```

### Command-Line Arguments

`--run` is required and selects which training setup to use:

- `1` = Baseline, gold training data only
- `2` = Gold data + synonym-augmented gold data
- `3` = Gold data + synonym-augmented gold data + silver data + silver augmentations
- `4` = Gold data + embedding-based gold augmentation
- `5` = Gold data + synonym and embedding-based gold augmentation

`--finetune` enables model fine-tuning before prediction.

- Without `--finetune`, the script only loads the matching pre-trained model from `PretrainedModels` and generates predictions.
- With `--finetune`, the script trains the model, saves checkpoints under `Train/logs`, copies the best checkpoint to `Train/outputs`, and then runs prediction.

`--test` switches prediction from the development articles to the official test set.

- Without `--test`, predictions are generated for `Articles/json_format/articles_dev.json`.
- With `--test`, predictions are generated for `Articles/json_format/articles_test.json`.

### Example Commands

Use the pre-trained baseline on the dev set:

```bash
cd Train
python gliner_interface.py --run 1
```

Fine-tune run 5 and predict on the dev set:

```bash
cd Train
python gliner_interface.py --run 5 --finetune
```

Fine-tune run 3 and generate predictions for the test set:

```bash
cd Train
python gliner_interface.py --run 3 --finetune --test
```

### Output Files

- Prediction JSON is written to `Predictions/predicted_entities.json`.
- Fine-tuned checkpoints are saved under `Train/logs`.
- The loaded fine-tuned model is copied to `Train/outputs/NuNerZero_finetuned_T60.0`.

## Evaluating Predictions

The NER evaluator expects predictions in evaluation format. To evaluate a run:

1. Convert `Predictions/predicted_entities.json` to `Predictions/predicted_entities_eval_format.json` using `Utils/NER_predictions_to_evaluation_format.py`.
2. Run `Eval/evaluate.py` after confirming `PREDICTIONS_PATH_NER` points to the converted file.

The evaluator computes micro and macro precision, recall, and F1 against the dev set.

## Data Augmentation

The data augmentation scripts are available in the `Utils` folder. The augmented datasets are stored in the `Annotations/Train/augmented_datasets/augmented_datasets.zip` file. It is not necessary to unzip this file for the project to function. This file contains the augmented datasets in the same format as the provided base datasets.

If the user wants to generate these datasets again, they will have to manually choose from which dataset to augment and what strategies to use.
