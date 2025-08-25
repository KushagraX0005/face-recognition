# Real-Time Face Recognition System using DeepFace and OpenCV

This project is a real-time face recognition system that uses the `DeepFace` library along with `OpenCV` and pre-trained models to detect and recognize faces from a webcam feed. It supports multiple persons and multiple reference images per person, allowing accurate and flexible face identification.

---

## 🚀 Features

- 🔍 Real-time face detection using OpenCV's Haar Cascade.
- 🧠 Face recognition using `DeepFace` with `Facenet512` model.
- 📂 Supports **multiple persons**, each with multiple **reference images**.
- 🧮 Uses **Euclidean distance** for face embedding comparison.
- ✅ Automatically labels recognized faces with names.
- ❌ Unrecognized faces are marked as "Unknown".
- 🖥️ Simple webcam feed display with bounding boxes and name labels.

---

## 🗂️ Folder Structure

```
project/
│
├── face-dataset/
│   ├── Alice/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   ├── Bob/
│   │   └── img1.jpg
│   └── ...
│
├── main.py
└── README.md
```

Each folder inside `face-dataset/` represents one person. All images inside that folder will be used for reference.

---

## 📦 Requirements

Install the required dependencies:

```bash
pip install deepface opencv-python numpy
```

> ⚠️ `deepface` will automatically handle model downloads and backend dependencies on first run.

---

## ▶️ How to Run

1. Place all your reference images in the `face-dataset` folder, using subfolders named after each person.
2. Run the application:

```bash
python main.py
```

3. A webcam window will open. The system will detect and recognize faces in real-time.
4. Press `q` to quit the application.

---

## 📸 Sample Output (Text View)

```
[INFO] Loaded 12 reference images.
[INFO] Detected: Alice
[INFO] Detected: Unknown
```

The application will draw green boxes around recognized faces and red boxes around unknown ones, with name labels.

---

## ⚙️ Configuration

- `model_name`: DeepFace model to use. Default is `Facenet512`.
- `threshold`: Distance threshold for face match. Lower values increase accuracy.
- `frame_check_interval`: Frame interval for face recognition to reduce CPU usage.

---

## 🙋‍♂️ Contributing

Pull requests are welcome. Feel free to submit any improvements or suggestions.

---

## 🪪 License

This project is open-source and free to use for personal and educational purposes.

---

## ✨ Author

Made with ❤️ by **Kushagra Nigam**