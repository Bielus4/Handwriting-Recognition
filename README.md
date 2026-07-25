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
