# Enchanted Wings: Marvels of Butterfly Species

## Project Overview

Enchanted Wings is a Flask-based web application that uses a trained TensorFlow/Keras deep learning model to identify butterfly species from uploaded images.

Users can upload a butterfly image and receive a predicted species, confidence score, and top predictions.

## Technologies Used

- Python
- Flask
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pillow
- HTML, CSS
- Gunicorn

## Project Structure

```text
Enchanted_Wings/
│
├── app.py
├── classes.txt
├── my_model.h5
├── requirements.txt
├── Procfile
├── README.md
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── uploads/
        └── .gitkeep
```

## Installation and Setup

### 1. Clone the repository

```cmd
git clone https://github.com/jayasudha37/Enchanted-Wings-Marvels-of-Butterfly-Species.git
cd Enchanted-Wings-Marvels-of-Butterfly-Species
```

### 2. Create a virtual environment

```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```cmd
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

## Model and Class Labels

- `my_model.h5` contains the trained butterfly classification model.
- `classes.txt` contains the butterfly species labels, one label per line.
- The label order must match the model's output neuron order.
- The application uses MobileNetV2 preprocessing through `preprocess_input`.
- Input images are resized to 224 × 224 pixels.

## Deployment

The application includes a `Procfile` for Gunicorn-based deployment.

Start command:

```bash
gunicorn app:app --workers 1 --threads 1 --timeout 300
```

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Important Model Limitations

- The displayed confidence score is the model's output score and is not necessarily a calibrated probability.
- The classifier predicts among its trained species classes.
- An unrelated image may still receive a species prediction.
- Model performance should be evaluated using a separate test dataset.

## Author

Developed as a Butterfly Species Classification project using Deep Learning and Flask.
