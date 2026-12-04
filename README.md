# FaceMatch - Face Recognition Service

A web application that lets you store face images and search for similar faces.

---

## How to Run

### 1. Install Requirements

Open a terminal in the project folder and run:

```
pip install -r requirements.txt
```

### 2. Start the Server

```
python app.py
```

You should see:
```
Face Recognition Web Service
Running on http://127.0.0.1:5000
```

### 3. Open in Browser

Go to **http://localhost:5000** in your web browser.

---

## How to Use

### Adding Images to Database

1. On the **Search** page, find the **"Add Photos"** card
2. Click or drag-drop one or more images containing faces
3. The system will detect faces and store them

### Searching for Similar Faces

1. Use the **"Find a Face"** card
2. Upload an image with a face you want to find
3. The system will show matching faces from your database; click one to view it full size

### Managing Gallery

1. Click **"Gallery"** in the navigation
2. View all stored images; click one to open it (swipe or use the arrow keys to browse, drag down or press Esc to close)
3. Click **"Select"**, then click the images you want to remove
4. Click **"Delete"** in the bar at the bottom and confirm
5. A single image can also be deleted from the viewer with the trash button

---

## Technology

| Component | What It Does |
|-----------|--------------|
| **Face Detection** | Finds faces and 5 facial landmarks in images (SCRFD-10G, InsightFace) |
| **Face Alignment** | Straightens faces using the landmarks for better comparison |
| **Face Embedding** | Converts faces to numbers for matching (R100 Glint360K model) |
| **Face Database** | Stores and searches face data quickly (FAISS) |

---

## Project Files

```
face-match/
├── app.py              # Main application
├── config.json         # Settings
├── requirements.txt    # Python packages
├── models/             # Custom ONNX models (optional)
├── templates/          # Web pages (base layout, Search, Gallery)
├── static/             # CSS, JavaScript (ui, viewer, page scripts), uploads
├── database/           # Stored face data
├── tests/              # Unit tests
└── utils/              # Helper code
```

---

## Notes

- On the first upload the InsightFace `antelopev2` model pack (about 350 MB) is downloaded to `~/.insightface/models`; later starts only take a few seconds while models load
- To use your own models instead, put ONNX files at the paths in `config.json` (`models/detection.onnx`, `models/recognition.onnx`)
- Match strictness can be changed with `similarity_threshold` in `config.json` (higher = stricter)
- The server only listens on this computer by default. To open it to other devices on your network set `FACEMATCH_HOST=0.0.0.0` (port: `FACEMATCH_PORT`, debug mode: `FACEMATCH_DEBUG=1`, never together with `0.0.0.0`)
- Supported image formats: JPG, PNG, WebP, GIF, BMP (max 50 MB per upload)
- Works best with clear, front-facing photos
- Run the tests with `python tests/test_components.py`
