# 🚌 YOLOv8 Bus Occupancy Detection API

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-green.svg)](https://fastapi.tiangolo.com)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Latest-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A high-performance REST API for real-time person detection and bus occupancy monitoring using YOLOv8. Built for **Team SahYatri's** Smart Transportation System.

## 🎯 Overview

This API provides real-time person detection capabilities for bus occupancy monitoring systems. It uses YOLOv8 (nano model) for fast and accurate person detection, processes images from camera feeds, and integrates with bus management systems to provide occupancy data.

## ✨ Features

- **🔍 Real-time Person Detection**: YOLOv8-powered accurate person counting
- **⚡ High Performance**: Optimized for edge computing with ~140-200ms inference time
- **🌐 RESTful API**: FastAPI-based with automatic OpenAPI documentation
- **🔄 Bus API Integration**: Seamless integration with external bus management systems
- **📊 Health Monitoring**: Built-in health checks and system statistics
- **🛡️ Error Handling**: Comprehensive error handling and logging
- **📱 CORS Support**: Cross-origin requests enabled for web dashboards
- **🔧 PyTorch 2.6+ Compatible**: Handles latest PyTorch security requirements

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Camera Feed   │───▶│  Detection API   │───▶│   Bus API       │
│  (Raspberry Pi) │    │    (YOLOv8)      │    │ (Occupancy DB)  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌──────────────────┐
                       │  Web Dashboard   │
                       │   (Real-time)    │
                       └──────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+**
- **CUDA-capable GPU** (optional, for faster inference)
- **Webcam or IP Camera**
- **8GB RAM minimum** (16GB recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yasharth-0910/bus-api-sih.git
   cd bus-api-sih/detection-api
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements_windows.txt
   ```

4. **Run the API**
   ```bash
   python detection_api.py
   ```

5. **Verify installation**
   - API will be available at: `http://localhost:8000`
   - Interactive docs at: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

## 📋 API Endpoints

### `POST /detect`
**Detect people in uploaded image**

**Parameters:**
- `image` (file): Image file (JPEG/PNG, max 10MB)
- `camera_id` (query): Camera identifier string

**Response:**
```json
{
  "camera_id": "bus-1",
  "occupancy": 15,
  "capacity": 40,
  "occupancy_percentage": 37.5,
  "status": "OK",
  "timestamp": "2025-10-02T10:30:00Z",
  "inference_time_ms": 145.2,
  "bus_api_sent": true
}
```

### `GET /health`
**System health check**

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "uptime_seconds": 3600,
  "memory_usage_mb": 1024.5,
  "gpu_available": true
}
```

### `GET /stats`
**API usage statistics**

**Response:**
```json
{
  "total_requests": 1250,
  "successful_detections": 1200,
  "failed_detections": 45,
  "api_errors": 5,
  "average_inference_time_ms": 152.3
}
```

### `GET /`
**API information**

**Response:**
```json
{
  "message": "YOLOv8 Occupancy Detection API",
  "version": "2.0.0",
  "status": "running"
}
```

## ⚙️ Configuration

### Environment Variables

```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
MAX_WORKERS=4

# Model Configuration
YOLO_MODEL=yolov8n.pt
CONFIDENCE_THRESHOLD=0.25
MAX_CAPACITY=40

# Bus API Integration
BUS_API_URL=https://bus-api-sih.onrender.com/api/occupancy
BUS_API_TIMEOUT=10

# Image Processing
MAX_IMAGE_SIZE=10485760  # 10MB
SUPPORTED_FORMATS=jpg,jpeg,png,webp
```

### Model Configuration

The API supports different YOLOv8 model variants:

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| `yolov8n.pt` | 6MB | **Fast** | Good | **Default (Edge devices)** |
| `yolov8s.pt` | 22MB | Medium | Better | Balanced performance |
| `yolov8m.pt` | 52MB | Slower | Best | High accuracy needs |

To change the model, update line 62 in `detection_api.py`:
```python
model = YOLO('yolov8s.pt')  # Change to desired model
```

## 🐳 Docker Deployment

### Build Docker Image
```bash
docker build -t sahyatri-detection-api .
```

### Run Container
```bash
docker run -p 8000:8000 \
  -e BUS_API_URL=https://your-bus-api.com/api/occupancy \
  sahyatri-detection-api
```

### Docker Compose
```yaml
version: '3.8'
services:
  detection-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - BUS_API_URL=https://bus-api-sih.onrender.com/api/occupancy
      - MAX_CAPACITY=40
    restart: unless-stopped
```

## 🔧 Development

### Project Structure
```
detection-api/
├── detection_api.py         # Main API application
├── requirements_windows.txt # Windows dependencies
├── requirements.txt         # Linux dependencies
├── yolov8n.pt              # YOLOv8 model (auto-downloaded)
├── yolov8x.pt              # Alternative model
├── detection_api.log       # Application logs
├── Procfile                # Deployment config
├── runtime.txt             # Python version
└── README.md               # This file
```

### Adding New Features

1. **Custom Detection Classes**
   ```python
   # In count_people function, modify class filtering
   for result in results:
       for box in result.boxes:
           if int(box.cls[0]) == 0:  # 0 = person in COCO dataset
               person_count += 1
   ```

2. **Additional Endpoints**
   ```python
   @app.get("/cameras")
   async def list_cameras():
       # Return list of active cameras
       pass
   ```

3. **Model Switching**
   ```python
   @app.post("/model/switch")
   async def switch_model(model_name: str):
       # Switch between different YOLO models
       pass
   ```

## 🧪 Testing

### Manual Testing
```bash
# Test with curl
curl -X POST "http://localhost:8000/detect?camera_id=test-cam" \
     -H "Content-Type: multipart/form-data" \
     -F "image=@test_image.jpg"

# Health check
curl http://localhost:8000/health
```

### Python Testing
```python
import requests

# Test detection endpoint
with open('test_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/detect',
        files={'image': f},
        params={'camera_id': 'test-cam'}
    )
    print(response.json())
```

## 📊 Performance Optimization

### Hardware Recommendations

| Component | Minimum | Recommended | Optimal |
|-----------|---------|-------------|---------|
| **CPU** | Intel i5 / AMD Ryzen 5 | Intel i7 / AMD Ryzen 7 | Intel i9 / AMD Ryzen 9 |
| **RAM** | 8GB | 16GB | 32GB |
| **GPU** | Integrated | GTX 1660 | RTX 3060+ |
| **Storage** | 10GB free | 50GB SSD | 100GB NVMe |

### Performance Tips

1. **Use GPU acceleration**
   ```python
   # Enable CUDA if available
   device = 'cuda' if torch.cuda.is_available() else 'cpu'
   model.to(device)
   ```

2. **Optimize image preprocessing**
   ```python
   # Resize large images before processing
   max_size = 640
   if max(image.size) > max_size:
       image.thumbnail((max_size, max_size))
   ```

3. **Batch processing** (for multiple cameras)
   ```python
   # Process multiple images simultaneously
   results = model(image_list, batch_size=4)
   ```

## 🔍 Troubleshooting

### Common Issues

#### 1. **PyTorch Loading Error**
```
Error: Weights only load failed
```
**Solution**: The API already handles this with PyTorch 2.6+ compatibility patches.

#### 2. **CUDA Out of Memory**
```
RuntimeError: CUDA out of memory
```
**Solutions:**
- Use smaller model (`yolov8n.pt` instead of `yolov8x.pt`)
- Reduce batch size
- Clear GPU cache: `torch.cuda.empty_cache()`

#### 3. **Camera Connection Failed**
```
Failed to capture frame from webcam
```
**Solutions:**
- Check camera permissions
- Verify camera index (try 0, 1, 2...)
- Test with different image formats

#### 4. **Bus API Timeout**
```
HTTPSConnectionPool timeout
```
**Solutions:**
- Check network connectivity
- Increase timeout in configuration
- Verify Bus API URL

### Debugging Commands

```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Test model loading
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt')"

# Check dependencies
pip list | grep -E "(torch|ultralytics|fastapi)"

# View logs
tail -f detection_api.log
```

## 🤝 Integration Examples

### Raspberry Pi Integration
```python
import requests
import cv2

# Capture from Pi camera
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

# Send to detection API
_, buffer = cv2.imencode('.jpg', frame)
files = {'image': ('camera.jpg', buffer.tobytes(), 'image/jpeg')}
response = requests.post(
    'http://detection-server:8000/detect',
    files=files,
    params={'camera_id': 'bus-1'}
)
```

### Web Dashboard Integration
```javascript
// Send image from web interface
async function detectPeople(imageFile, cameraId) {
    const formData = new FormData();
    formData.append('image', imageFile);
    
    const response = await fetch(`/detect?camera_id=${cameraId}`, {
        method: 'POST',
        body: formData
    });
    
    return await response.json();
}
```

## 📈 Monitoring & Logging

### Log Levels
- **INFO**: Normal operations, detection results
- **WARNING**: Non-critical issues, retries
- **ERROR**: API failures, model errors
- **DEBUG**: Detailed processing information

### Metrics Collection
The API tracks:
- Request count and success rate
- Average inference time
- Memory usage patterns
- Bus API response times

## 🔐 Security Considerations

1. **Input Validation**: All uploaded images are validated for size and format
2. **Rate Limiting**: Implement rate limiting for production deployments
3. **Authentication**: Add API key authentication for production use
4. **Network Security**: Use HTTPS in production environments

## 📚 References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [OpenCV Documentation](https://opencv.org/documentation/)
- [Team SahYatri Project](https://github.com/yasharth-0910/bus-api-sih)

## 👥 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🏆 Team SahYatri

Developed with ❤️ by **Team SahYatri** for Smart Transportation Solutions.

**Contact**: yasharth-0910@github.com

---

### 🚀 **Ready to deploy? Start detecting people in buses with just one command!**

```bash
python detection_api.py
```

**API will be live at**: `http://localhost:8000` 🎉