# 🧠 Handwritten Digit Recognition using CNN

A deep learning project that recognizes handwritten digits (0–9) using a **Convolutional Neural Network (CNN)**. The model is trained on the MNIST dataset and deployed as an interactive **Streamlit** web application, allowing users to upload digit images and receive real-time predictions.

---

## 🚀 Features

- Train a CNN model for handwritten digit classification.
- Upload an image of a handwritten digit.
- Automatic image preprocessing.
- Real-time digit prediction.
- Confidence score for predictions.
- Interactive and user-friendly Streamlit interface.

---

## 📂 Project Structure

```
Handwritten-Digit-Recognition/
│
├── app.py                 # Streamlit application
├── cnn_model.keras               # Trained CNN model
├── Digit_Analyzer.ipynb # Jupyter Notebook for model training
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Pillow (PIL)
- Matplotlib
- Streamlit

---

## 📊 Model Architecture

The project uses a **Convolutional Neural Network (CNN)** consisting of:

- Convolutional Layers
- ReLU Activation
- Max Pooling Layers
- Flatten Layer
- Dense Layers
- Softmax Output Layer

The model is trained to classify handwritten digits from **0 to 9**.

---

## 📸 Application Workflow

1. Upload an image containing a handwritten digit.
2. The image is preprocessed to match the model's input format.
3. The trained CNN model predicts the digit.
4. The predicted digit and confidence score are displayed.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/FenilViradiya/Digit-Analyzer.git
```

### 2. Navigate to the project directory

```bash
cd Digit-Analyzer
```

### 3. Create a virtual environment (Recommended)

Windows:

```bash
python -m venv .venv
```

Activate:

Command Prompt

```bash
.venv\Scripts\activate
```

PowerShell

```bash
.\.venv\Scripts\Activate.ps1
```

---

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📷 Sample Output

- Upload handwritten digit image
- Model predicts the digit
- Confidence score displayed

---

## 📈 Future Improvements

- Support drawing digits directly on a canvas.
- Improve model accuracy with data augmentation.
- Deploy the application on Streamlit Community Cloud.
- Add prediction history.
- Support multiple uploaded images.

---

## 🤝 Contributing

Contributions are welcome!

If you find any issues or have suggestions for improvements, feel free to open an issue or submit a pull request.

---

## 👨‍💻 Author

**Fenil**

If you found this project helpful, consider giving it a ⭐ on GitHub!