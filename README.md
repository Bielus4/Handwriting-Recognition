# Handwriting Recognition (CRNN + CTC)

A project implementing a Handwritten Name Recognition system using a **CRNN (Convolutional Recurrent Neural Network)** trained with the **CTC (Connectionist Temporal Classification)** loss function.

The model takes an image containing a handwritten word as input and outputs the recognized character sequence, without requiring prior segmentation into individual letters.

## How it works

The notebook implements a full pipeline:

1. **Data loading** – CSV files with labels (`written_name_train_v2.csv`, `written_name_validation_v2.csv`, `written_name_test_v2.csv`) along with the corresponding images.
2. **Data cleaning** – removal of missing `IDENTITY` values and samples labeled `UNREADABLE`, normalization of labels to uppercase.
3. **Sample limiting** – random sampling of the training set (90,000) and validation set (9,000) to reduce computation time.
4. **Character vocabulary construction** – mapping character → index (`char_to_num`) and back (`num_to_char`), with a dedicated "blank" index required by CTC.
5. **Image preprocessing** – resizing to 64×256 px (cropping/padding with white background), 90° rotation, pixel value scaling to the [0, 1] range.
6. **Label encoding** – converting text to sequences of indices and padding to a common maximum length.
7. **Model architecture (CRNN)**:
   - 3 convolutional blocks (Conv2D + BatchNorm + ReLU + MaxPooling, with Dropout),
   - a `Reshape` + `Dense` layer mapping features to a sequence,
   - 2 Bidirectional LSTM layers,
   - an output `Dense` + `Softmax` layer over the character vocabulary,
   - CTC loss implemented via an additional `Lambda` layer (`K.ctc_batch_cost`).
8. **Training** – Adam optimizer, `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, and `TensorBoard` callbacks.
9. **Inference and decoding** – decoding the model output using beam search (`K.ctc_decode`).
10. **Evaluation** – character-level precision/recall/F1 metrics, **WER** (Word Error Rate), **CER** (Character Error Rate), and character-level / whole-label recognition accuracy.

## Data

The project is designed to work with the **Handwriting Recognition** dataset available on Kaggle:
👉 https://www.kaggle.com/datasets/landlord/handwriting-recognition

Expected directory structure (matches the default Kaggle environment):

```
/kaggle/input/handwriting-recognition/
├── train_v2/train/
├── validation_v2/validation/
├── test_v2/test/
├── written_name_train_v2.csv
├── written_name_validation_v2.csv
└── written_name_test_v2.csv
```

> To run the notebook locally, download the dataset and update the `DATA_PATH` variable to point to your local path.

## Requirements

- Python 3.9+
- tensorflow
- opencv-python (`cv2`)
- numpy
- pandas
- matplotlib
- scikit-learn
- editdistance

Install dependencies:

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn editdistance
```

## Usage

1. Download the dataset and set the `DATA_PATH` variable accordingly.
2. Run `Handwriting-Recognition.ipynb` cell by cell (or as a whole) in Jupyter/Kaggle/Colab.
3. The model saves the best weights to `best_crnn.keras`, and training logs to the `./logs` directory (viewable in TensorBoard).

## Results

At the end, the notebook prints:
- sample predictions on the validation set,
- character-level precision, recall, and F1-score,
- average WER and CER,
- single-character and whole-label recognition accuracy (in %).

Exact values depend on the number of epochs, sample size, and the hardware used for training.

## Notes

- The random seed is fixed (`seed=42`) for reproducibility.
- The number of training/validation samples is limited by default (90k/9k) — this can be changed by editing `train_limit` and `val_limit`.
- The code is written in a single notebook cell — for further development, consider splitting it into modules (data preparation, model, training, evaluation).

## License

Add a `LICENSE` file appropriate for the repository (e.g. MIT) if the project is meant to be public.
