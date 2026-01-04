# 🛒 Smart Shopping List System

A complete Client-Server Architecture implementation demonstrating **Agentic AI** with **Semantic Search** for intelligent product resolution.

## 🎯 Architecture Overview

### **Backend (Agent/Service Layer)**

- **Framework**: FastAPI (asynchronous REST API)
- **AI Engine**: sentence-transformers (local embeddings)
- **Pattern**: Repository Pattern for data access
- **Logic**: Agentic Workflow with Vector Similarity + Decision Heuristics

### **Frontend (GUI)**

- **Framework**: PySide6 (Qt6)
- **Pattern**: MVP (Model-View-Presenter)
- **Threading**: QThread for non-blocking API calls
- **Responsiveness**: Event Loop remains free during I/O operations

---

## 🚀 Installation & Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The first run will download the ML model (~80MB) automatically.

### 2. Run the Application

```bash
python smart_shopping_list.py
```

The application will:

1. Start FastAPI backend on `http://localhost:8000`
2. Launch PySide6 GUI
3. Load the sentence-transformer model
4. Pre-compute embeddings for all products

---

## 🧠 How It Works: The Popularity Heuristic

### **The Ambiguity Problem**

When a user enters a generic term like **"milk"**, multiple products may match:

- Tnuva 3% Milk (similarity: 0.85)
- Tnuva 1% Milk (similarity: 0.83)
- Soy Milk (similarity: 0.82)

If similarity scores are too close (within **0.15 threshold**), we cannot rely on vector similarity alone.

### **The Solution: Popularity-Based Decision Agent**

The system implements a **three-stage decision workflow**:

#### **Stage 1: Vector Similarity Search**

```python
query_embedding = model.encode("milk")
similarities = cosine_similarity(query_embedding, product_embeddings)
```

- Encodes user input into a 384-dimensional vector
- Compares against all pre-computed product embeddings
- Ranks products by cosine similarity

#### **Stage 2: Ambiguity Detection**

```python
if similarity_gap <= AMBIGUITY_GAP_THRESHOLD:  # 0.15
    # Multiple strong candidates detected
```

- If top candidates have similarity scores within 0.15 of each other
- System recognizes the need for additional decision criteria

#### **Stage 3: Popularity Heuristic (Tie-Breaker)**

```python
candidates.sort(
    key=lambda x: (x['similarity'], x['product'].popularity),
    reverse=True
)
```

- **Primary Sort**: Vector similarity (AI-based)
- **Secondary Sort**: Popularity score (human behavior data)

**Decision Logic**:

- If top product has **≥2 popularity points** advantage → **Auto-resolve**
  - Example: "Tnuva 3% Milk" (Pop: 10) beats "Soy Milk" (Pop: 5)
  - System confidently selects the most popular choice
- If popularity difference is **<2 points** → **Request Clarification**
  - Example: "Tnuva 3% Milk" (Pop: 10) vs "Tnuva 1% Milk" (Pop: 8)
  - System presents both options to user

### **Why This Works**

1. **Semantic Understanding**: Captures meaning, not just keywords
2. **Real-World Data**: Popularity reflects actual consumer behavior
3. **Graceful Degradation**: Falls back to user input when uncertain
4. **Bias Towards Action**: Prefers automated decisions when confidence is high

---

## 📐 Design Patterns Implemented

### **1. Repository Pattern** (Data Access Layer)

```python
class ProductRepository:
    def get_all_products(self) -> List[Product]
    def get_product_by_id(self, product_id: int) -> Optional[Product]
```

- **Purpose**: Abstracts data source (in-memory here, could be DB)
- **Benefit**: Easy to swap implementations without changing business logic

### **2. MVP Pattern** (Frontend)

```
Model ←→ Presenter ←→ View
```

- **Model**: Data state (`ShoppingListModel`)
- **View**: Pure UI (`ShoppingListView`)
- **Presenter**: Logic orchestration (`ShoppingListPresenter`)
- **Benefit**: Testable, maintainable, clear separation of concerns

### **3. Signal/Slot Pattern** (Qt Communication)

```python
# Emit signal from worker thread
self.result_ready.emit(data)

# Connect to slot in main thread
worker.result_ready.connect(self.handle_result)
```

- **Thread-Safe**: Qt manages cross-thread communication
- **Decoupled**: Components don't need direct references
- **Type-Safe**: Signal types are checked at connection time

---

## 🔄 Event Loop & Threading

### **Qt Event Loop**

```python
app.exec()  # Blocks here, processing events
```

- Processes user input, repaints, timers
- Runs in main thread
- Must **never be blocked** by long operations

### **Worker Thread Pattern**

```python
class APIWorker(QThread):
    result_ready = Signal(dict)

    def run(self):
        # Runs in background thread
        result = requests.post(...)
        self.result_ready.emit(result)  # Thread-safe!
```

- HTTP request runs in separate thread
- GUI remains responsive
- Results delivered via signals

---

## 🔑 Key Concepts Explained

### **MRO (Method Resolution Order)**

```python
class APIWorker(QThread):
    def __init__(self):
        super().__init__()  # Calls QThread.__init__()
```

Python uses **C3 Linearization** to determine which parent `__init__` is called in multiple inheritance.

### **Pydantic Models**

```python
class Product(BaseModel):
    name: str
    popularity: int = Field(ge=0)
```

- Runtime validation
- Automatic JSON serialization
- API contract enforcement

### **Async/Await (FastAPI)**

```python
async def resolve_item(query: str) -> Response:
    result = await agent.resolve_item(query)
```

- Non-blocking I/O
- Handles multiple requests concurrently
- ASGI server (uvicorn) manages event loop

---

## 📊 API Documentation

Once running, visit:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### **Endpoint: POST /resolve_item**

```json
Request:
{
  "query": "milk"
}

Response (Resolved):
{
  "status": "resolved",
  "products": [
    {
      "id": 1,
      "name": "Tnuva 3% Milk",
      "category": "Dairy",
      "popularity": 10
    }
  ],
  "message": "Product resolved successfully",
  "confidence": 0.87
}

Response (Ambiguous):
{
  "status": "ambiguous",
  "products": [...],  // Multiple options
  "message": "Multiple similar products found. Please clarify.",
  "confidence": 0.85
}
```

---

## 🎓 Learning Outcomes

This codebase demonstrates:

- ✅ **SOC (Separation of Concerns)**: Backend/Frontend/Data/UI all separated
- ✅ **Agentic AI**: Decision-making with heuristics beyond pure ML
- ✅ **Asynchronous Programming**: FastAPI + QThread
- ✅ **Design Patterns**: Repository, MVP, Signal/Slot
- ✅ **Type Safety**: Pydantic + Python type hints
- ✅ **Production Practices**: Comments, structure, error handling

---

## 🛠️ Extending the System

### Add New Products

Edit `ProductRepository.__init__()` to add more items:

```python
Product(id=13, name="Sourdough Bread", category="Bakery", popularity=9)
```

### Tune Decision Thresholds

Adjust in `SemanticSearchAgent`:

```python
HIGH_SIMILARITY_THRESHOLD = 0.7      # Confidence threshold
AMBIGUITY_GAP_THRESHOLD = 0.15       # Similarity gap tolerance
```

### Swap to Real Database

Implement new repository:

```python
class SQLProductRepository(ProductRepository):
    def get_all_products(self):
        return session.query(Product).all()
```

---

## 📝 License

Educational project - Free to use and modify.

## 👨‍💻 Author

Expert Software Architect specializing in Windows Engineering & Agentic AI

**Date**: January 2026
