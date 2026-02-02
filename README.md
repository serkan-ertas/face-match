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

1. On the home page, click **"Add to Database"** section
2. Click or drag-drop one or more images containing faces
3. The system will detect faces and store them

### Searching for Similar Faces

1. Click the **"Search Faces"** section
2. Upload an image with a face you want to find
3. The system will show matching faces from your database

### Managing Gallery

1. Click **"Gallery"** in the navigation
2. View all stored images
3. Select images using checkboxes
4. Click **"Select All"** to select everything
5. Click **"Delete Selected"** to remove images

---

## Technology

| Component | What It Does |
|-----------|--------------|
| **Face Detection** | Finds faces in images (RetinaFace-R50) |
| **Face Alignment** | Straightens faces for better comparison |
| **Face Embedding** | Converts faces to numbers for matching (R100 model) |
| **Face Database** | Stores and searches face data quickly (FAISS) |

---

## Project Files

```
face-service/
├── app.py              # Main application
├── config.json         # Settings
├── requirements.txt    # Python packages
├── models/             # AI models (required)
├── templates/          # Web pages
├── static/             # CSS, JavaScript, uploads
├── database/           # Stored face data
└── utils/              # Helper code
```

---

## Notes

- First upload may take a few seconds while models load
- Supported image formats: JPG, PNG, WebP, GIF, BMP
- Works best with clear, front-facing photos
