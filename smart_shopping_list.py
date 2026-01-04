"""
Smart Shopping List System
===========================
A Client-Server Architecture implementation with:
- Backend: FastAPI with Semantic Search (sentence-transformers)
- Frontend: PySide6 GUI with MVP pattern
- Agentic Workflow: Vector similarity + Popularity-based decision making

Author: Expert Software Architect
Date: January 2026
"""

import sys
import threading
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import asyncio

# FastAPI and Pydantic for Backend
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

# Machine Learning - Sentence Transformers for Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.linalg import norm

# PySide6 for GUI (Qt Framework)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QLineEdit, QPushButton, QListWidget, 
    QLabel, QMessageBox, QListWidgetItem
)
from PySide6.QtCore import QThread, Signal, Slot, QObject
import requests


# ============================================================================
# SECTION 1: DATA MODELS (Pydantic for API Contract)
# ============================================================================

class Product(BaseModel):
    """
    Product model representing a supermarket item.
    Uses Pydantic for validation and serialization.
    """
    id: int
    name: str
    category: str
    popularity: int = Field(ge=0, description="Popularity score (higher = more popular)")
    
    class Config:
        """Pydantic config for JSON schema generation"""
        json_schema_extra = {
            "example": {
                "id": 1,
                "name": "Tnuva 3% Milk",
                "category": "Dairy",
                "popularity": 10
            }
        }


class ResolveItemRequest(BaseModel):
    """Request model for item resolution endpoint"""
    query: str = Field(..., min_length=1, description="Generic item name (e.g., 'milk')")


class ResolveItemResponse(BaseModel):
    """Response model for item resolution"""
    status: str  # "resolved", "ambiguous", "not_found"
    products: List[Product]
    message: Optional[str] = None
    confidence: Optional[float] = None


# ============================================================================
# SECTION 2: REPOSITORY PATTERN (Data Access Layer)
# ============================================================================

class ProductRepository:
    """
    Repository Pattern Implementation
    - Encapsulates data access logic
    - Provides abstraction over data source (in-memory here)
    - Follows Single Responsibility Principle (SRP)
    """
    
    def __init__(self):
        """Initialize with dummy supermarket data"""
        self._products: List[Product] = [
            Product(id=1, name="Tnuva 3% Milk", category="Dairy", popularity=10),
            Product(id=2, name="Tnuva 1% Milk", category="Dairy", popularity=8),
            Product(id=3, name="Soy Milk", category="Dairy Alternatives", popularity=5),
            Product(id=4, name="Almond Milk", category="Dairy Alternatives", popularity=6),
            Product(id=5, name="Berman White Bread", category="Bakery", popularity=8),
            Product(id=6, name="Whole Wheat Pita", category="Bakery", popularity=7),
            Product(id=7, name="Challah Bread", category="Bakery", popularity=9),
            Product(id=8, name="Organic Free-Range Eggs", category="Dairy", popularity=7),
            Product(id=9, name="Regular Eggs", category="Dairy", popularity=10),
            Product(id=10, name="Greek Yogurt", category="Dairy", popularity=6),
            Product(id=11, name="Cottage Cheese", category="Dairy", popularity=8),
            Product(id=12, name="Cheddar Cheese", category="Dairy", popularity=7),
        ]
    
    def get_all_products(self) -> List[Product]:
        """Retrieve all products from the repository"""
        return self._products
    
    def get_product_by_id(self, product_id: int) -> Optional[Product]:
        """Get a specific product by ID"""
        for product in self._products:
            if product.id == product_id:
                return product
        return None


# ============================================================================
# SECTION 3: AGENTIC SERVICE LAYER (Business Logic)
# ============================================================================

class SemanticSearchAgent:
    """
    Agentic Workflow Implementation
    - Uses sentence-transformers for vector embeddings
    - Implements semantic similarity search
    - Decision-making logic based on similarity + popularity
    """
    
    # Similarity thresholds for decision making
    HIGH_SIMILARITY_THRESHOLD = 0.7  # Above this = strong match
    AMBIGUITY_GAP_THRESHOLD = 0.15   # If top matches within this gap = ambiguous
    
    def __init__(self, repository: ProductRepository):
        """
        Initialize the agent with ML model and data repository
        
        Note: The model loading uses lazy initialization pattern
        """
        self.repository = repository
        # Load a lightweight sentence transformer model
        # This runs locally, no API calls needed
        print("Loading sentence-transformer model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Pre-compute embeddings for all products (optimization)
        self._initialize_embeddings()
    
    def _initialize_embeddings(self):
        """
        Pre-compute embeddings for all products
        - Improves runtime performance (compute once, use many times)
        """
        products = self.repository.get_all_products()
        self.product_texts = [p.name for p in products]
        self.product_objects = products
        
        print(f"Computing embeddings for {len(products)} products...")
        self.product_embeddings = self.model.encode(
            self.product_texts, 
            convert_to_numpy=True,
            show_progress_bar=False
        )
        print("Embeddings ready!")
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors
        Formula: cos(θ) = (A · B) / (||A|| × ||B||)
        Returns value between -1 and 1 (higher = more similar)
        """
        return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))
    
    async def resolve_item(self, query: str) -> ResolveItemResponse:
        """
        Main Agentic Workflow:
        1. Encode query to vector
        2. Calculate similarity with all products
        3. Decision Logic:
           - If top match has high confidence → resolved
           - If multiple matches with similar scores → check popularity
           - If still ambiguous → flag for clarification
        """
        # Step 1: Encode the user query
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        
        # Step 2: Calculate similarities
        similarities = []
        for idx, product_embedding in enumerate(self.product_embeddings):
            similarity = self._cosine_similarity(query_embedding, product_embedding)
            similarities.append({
                'product': self.product_objects[idx],
                'similarity': float(similarity)
            })
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Step 3: Decision Logic
        if not similarities or similarities[0]['similarity'] < 0.3:
            # No good matches found
            return ResolveItemResponse(
                status="not_found",
                products=[],
                message=f"No matching products found for '{query}'"
            )
        
        top_match = similarities[0]
        
        # Check if we have a clear winner
        if top_match['similarity'] >= self.HIGH_SIMILARITY_THRESHOLD:
            # Strong match, but check for competition
            competitors = [
                s for s in similarities[1:4]  # Check top 4
                if s['similarity'] >= self.HIGH_SIMILARITY_THRESHOLD - 0.1
            ]
            
            if competitors:
                # Multiple strong candidates - use POPULARITY as tie-breaker
                all_candidates = [top_match] + competitors
                
                # Calculate similarity gap between top candidates
                max_sim = all_candidates[0]['similarity']
                min_sim = all_candidates[-1]['similarity']
                similarity_gap = max_sim - min_sim
                
                if similarity_gap <= self.AMBIGUITY_GAP_THRESHOLD:
                    # Too close to call - sort by popularity (Decision Heuristic)
                    all_candidates.sort(
                        key=lambda x: (x['similarity'], x['product'].popularity),
                        reverse=True
                    )
                    
                    # Check if popularity makes a clear difference
                    top_popularity = all_candidates[0]['product'].popularity
                    second_popularity = all_candidates[1]['product'].popularity if len(all_candidates) > 1 else 0
                    
                    if top_popularity - second_popularity >= 2:
                        # Popularity provides clear winner
                        return ResolveItemResponse(
                            status="resolved",
                            products=[all_candidates[0]['product']],
                            message=f"Resolved to most popular match",
                            confidence=all_candidates[0]['similarity']
                        )
                    else:
                        # Still ambiguous - need clarification
                        return ResolveItemResponse(
                            status="ambiguous",
                            products=[c['product'] for c in all_candidates[:3]],
                            message="Multiple similar products found. Please clarify.",
                            confidence=max_sim
                        )
        
        # Single clear match
        return ResolveItemResponse(
            status="resolved",
            products=[top_match['product']],
            message="Product resolved successfully",
            confidence=top_match['similarity']
        )


# ============================================================================
# SECTION 4: BACKEND - FastAPI REST API
# ============================================================================

# Initialize FastAPI application
app = FastAPI(
    title="Smart Shopping List API",
    description="Semantic search API for product resolution",
    version="1.0.0"
)

# Initialize services (Dependency Injection pattern)
product_repo = ProductRepository()
search_agent = SemanticSearchAgent(product_repo)


@app.post("/resolve_item", response_model=ResolveItemResponse)
async def resolve_item_endpoint(request: ResolveItemRequest) -> ResolveItemResponse:
    """
    POST /resolve_item
    
    Resolves a generic item name to specific supermarket products
    using semantic search and popularity-based decision making.
    
    Example:
        POST /resolve_item
        {"query": "milk"}
        
        Response:
        {
            "status": "resolved",
            "products": [{"id": 1, "name": "Tnuva 3% Milk", ...}],
            "message": "Product resolved successfully",
            "confidence": 0.85
        }
    """
    try:
        result = await search_agent.resolve_item(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Smart Shopping List API"}


def run_backend_server():
    """
    Run FastAPI server in a separate thread
    - Uses uvicorn ASGI server
    - Runs on localhost:8000
    """
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")


# ============================================================================
# SECTION 5: FRONTEND - PySide6 GUI with MVP Pattern
# ============================================================================

# --- MODEL (Data Layer) ---

class ShoppingListModel:
    """
    MODEL in MVP pattern
    - Holds application state
    - Manages shopping list data
    - No knowledge of View or Presenter
    """
    
    def __init__(self):
        self.shopping_list: List[Product] = []
        self.api_base_url = "http://127.0.0.1:8000"
    
    def add_product(self, product: Product):
        """Add product to shopping list"""
        # Avoid duplicates
        if not any(p.id == product.id for p in self.shopping_list):
            self.shopping_list.append(product)
    
    def remove_product(self, product_id: int):
        """Remove product from shopping list"""
        self.shopping_list = [p for p in self.shopping_list if p.id != product_id]
    
    def get_shopping_list(self) -> List[Product]:
        """Retrieve current shopping list"""
        return self.shopping_list


# --- WORKER THREAD (Non-blocking API Calls) ---

class APIWorker(QThread):
    """
    QThread for making API calls without blocking the GUI Event Loop
    
    Qt Event Loop Explanation:
    - Qt applications have a main event loop that processes UI events
    - Blocking operations (like HTTP requests) would freeze the GUI
    - QThread allows running tasks in parallel, keeping UI responsive
    
    Signal/Slot Mechanism:
    - Signals: Emitted when events occur (thread-safe communication)
    - Slots: Functions that respond to signals
    - Qt's Signal/Slot is thread-safe, perfect for worker threads
    """
    
    # Define signals for communication with main thread
    # These are type-safe, thread-safe event emitters
    result_ready = Signal(dict)  # Emitted when API call succeeds
    error_occurred = Signal(str)  # Emitted when API call fails
    
    def __init__(self, api_url: str, query: str):
        """
        Initialize worker thread
        
        MRO (Method Resolution Order) Note:
        - QThread inherits from QObject
        - Python uses C3 Linearization for MRO
        - super().__init__() follows the MRO to call parent __init__
        """
        super().__init__()  # Call QThread's __init__ (MRO traversal)
        self.api_url = api_url
        self.query = query
    
    def run(self):
        """
        Thread execution method (runs in separate thread)
        - Called automatically when thread.start() is invoked
        - Runs in background, doesn't block main GUI thread
        """
        try:
            # Make HTTP POST request to backend
            response = requests.post(
                f"{self.api_url}/resolve_item",
                json={"query": self.query},
                timeout=10
            )
            response.raise_for_status()
            
            # Emit signal with result (thread-safe communication)
            self.result_ready.emit(response.json())
            
        except requests.exceptions.RequestException as e:
            # Emit error signal
            self.error_occurred.emit(f"API Error: {str(e)}")
        except Exception as e:
            self.error_occurred.emit(f"Unexpected error: {str(e)}")


# --- PRESENTER (Business Logic Controller) ---

class ShoppingListPresenter(QObject):
    """
    PRESENTER in MVP pattern
    - Mediates between Model and View
    - Contains UI logic (but not UI code)
    - Orchestrates API calls and updates
    
    Inherits from QObject to use Signal/Slot mechanism
    """
    
    # Signals to communicate with View
    update_list_signal = Signal(list)  # Update shopping list display
    show_message_signal = Signal(str, str)  # Show message box (title, message)
    show_ambiguity_dialog_signal = Signal(list)  # Show product selection dialog
    
    def __init__(self, model: ShoppingListModel):
        super().__init__()
        self.model = model
        self.current_worker: Optional[APIWorker] = None
    
    def resolve_item(self, query: str):
        """
        Initiate item resolution process
        - Creates worker thread for API call
        - Connects signals/slots for communication
        """
        if not query.strip():
            self.show_message_signal.emit("Input Error", "Please enter a product name")
            return
        
        # Create worker thread for non-blocking API call
        self.current_worker = APIWorker(self.model.api_base_url, query)
        
        # Connect worker signals to presenter slots (Signal/Slot pattern)
        self.current_worker.result_ready.connect(self.handle_api_result)
        self.current_worker.error_occurred.connect(self.handle_api_error)
        
        # Start the worker thread
        self.current_worker.start()
    
    @Slot(dict)
    def handle_api_result(self, result: dict):
        """
        Handle successful API response (Slot for result_ready signal)
        
        @Slot decorator:
        - Marks method as a Qt Slot (can receive signals)
        - Type annotation (dict) for type safety
        - Runs in main GUI thread (Qt automatically handles threading)
        """
        status = result.get("status")
        products_data = result.get("products", [])
        message = result.get("message", "")
        
        if status == "resolved":
            # Single product resolved
            if products_data:
                product = Product(**products_data[0])
                self.model.add_product(product)
                self.update_list_signal.emit(self.model.get_shopping_list())
                self.show_message_signal.emit(
                    "Success", 
                    f"Added: {product.name}\n(Confidence: {result.get('confidence', 0):.2f})"
                )
        
        elif status == "ambiguous":
            # Multiple matches - show selection dialog
            products = [Product(**p) for p in products_data]
            self.show_ambiguity_dialog_signal.emit(products)
        
        elif status == "not_found":
            self.show_message_signal.emit("Not Found", message)
    
    @Slot(str)
    def handle_api_error(self, error_message: str):
        """Handle API errors (Slot for error_occurred signal)"""
        self.show_message_signal.emit("Error", error_message)
    
    def add_product_from_selection(self, product: Product):
        """Add a product selected from ambiguity dialog"""
        self.model.add_product(product)
        self.update_list_signal.emit(self.model.get_shopping_list())


# --- VIEW (UI Layer) ---

class ShoppingListView(QMainWindow):
    """
    VIEW in MVP pattern
    - Pure UI code
    - No business logic
    - Delegates all actions to Presenter
    - Receives updates via Signal/Slot from Presenter
    """
    
    def __init__(self, presenter: ShoppingListPresenter):
        """
        Initialize the main window
        
        MRO Note: QMainWindow → QWidget → QObject
        super().__init__() calls QMainWindow's constructor
        """
        super().__init__()
        self.presenter = presenter
        
        # Connect presenter signals to view slots
        self.presenter.update_list_signal.connect(self.update_shopping_list_display)
        self.presenter.show_message_signal.connect(self.show_message)
        self.presenter.show_ambiguity_dialog_signal.connect(self.show_ambiguity_dialog)
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Smart Shopping List")
        self.setGeometry(100, 100, 600, 500)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Title
        title_label = QLabel("<h2>🛒 Smart Shopping List</h2>")
        main_layout.addWidget(title_label)
        
        # Input section
        input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Enter product name (e.g., 'milk', 'bread')...")
        self.input_field.returnPressed.connect(self.on_add_button_clicked)  # Enter key
        
        self.add_button = QPushButton("Add Item")
        self.add_button.clicked.connect(self.on_add_button_clicked)
        
        input_layout.addWidget(QLabel("Product:"))
        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.add_button)
        main_layout.addLayout(input_layout)
        
        # Shopping list display
        main_layout.addWidget(QLabel("<b>Your Shopping List:</b>"))
        self.list_widget = QListWidget()
        main_layout.addWidget(self.list_widget)
        
        # Status info
        info_label = QLabel(
            "<i>Powered by Semantic Search & Agentic Decision Making</i>"
        )
        main_layout.addWidget(info_label)
    
    def on_add_button_clicked(self):
        """Handle add button click - delegate to Presenter"""
        query = self.input_field.text()
        self.presenter.resolve_item(query)
        self.input_field.clear()
    
    @Slot(list)
    def update_shopping_list_display(self, products: List[Product]):
        """Update the list widget with current shopping list (Slot)"""
        self.list_widget.clear()
        for product in products:
            item_text = f"✓ {product.name} ({product.category}) [Pop: {product.popularity}]"
            self.list_widget.addItem(item_text)
    
    @Slot(str, str)
    def show_message(self, title: str, message: str):
        """Show message box to user (Slot)"""
        QMessageBox.information(self, title, message)
    
    @Slot(list)
    def show_ambiguity_dialog(self, products: List[Product]):
        """
        Show dialog when multiple products match (Slot)
        - User must clarify which product they want
        """
        message = "Multiple products found. Which one do you want?\n\n"
        for i, product in enumerate(products, 1):
            message += f"{i}. {product.name} (Popularity: {product.popularity})\n"
        
        # Create custom dialog with buttons
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Clarification Needed")
        msg_box.setText(message)
        
        # Add button for each product
        buttons = []
        for i, product in enumerate(products):
            btn = msg_box.addButton(f"{product.name}", QMessageBox.AcceptRole)
            buttons.append((btn, product))
        
        msg_box.addButton("Cancel", QMessageBox.RejectRole)
        msg_box.exec()
        
        # Check which button was clicked
        clicked_button = msg_box.clickedButton()
        for btn, product in buttons:
            if clicked_button == btn:
                self.presenter.add_product_from_selection(product)
                break


# ============================================================================
# SECTION 6: APPLICATION BOOTSTRAP (Main Entry Point)
# ============================================================================

def wait_for_backend(max_attempts=30):
    """
    Wait for backend to be ready
    - Polls health endpoint
    - Ensures backend is running before GUI starts
    """
    import requests
    for i in range(max_attempts):
        try:
            response = requests.get("http://127.0.0.1:8000/health", timeout=1)
            if response.status_code == 200:
                print("✓ Backend is ready!")
                return True
        except:
            pass
        time.sleep(0.5)
    return False


def main():
    """
    Main application entry point
    
    Architecture flow:
    1. Start FastAPI backend in daemon thread
    2. Wait for backend to be ready
    3. Initialize MVP components (Model → Presenter → View)
    4. Start Qt Event Loop (blocks until app closes)
    
    Event Loop Explanation:
    - Qt's event loop (app.exec()) processes all GUI events
    - Handles user input, repaints, signals/slots
    - Runs in main thread
    - Backend runs in separate thread (daemon)
    """
    print("=" * 60)
    print("Smart Shopping List - Starting...")
    print("=" * 60)
    
    # Step 1: Start backend server in daemon thread
    # Daemon thread: Automatically terminates when main thread exits
    backend_thread = threading.Thread(target=run_backend_server, daemon=True)
    backend_thread.start()
    print("→ Backend server starting...")
    
    # Step 2: Wait for backend to be ready
    if not wait_for_backend():
        print("✗ Backend failed to start!")
        return
    
    # Step 3: Initialize GUI components (MVP pattern)
    print("→ Initializing GUI...")
    app = QApplication(sys.argv)
    
    # Model
    model = ShoppingListModel()
    
    # Presenter (mediator)
    presenter = ShoppingListPresenter(model)
    
    # View (GUI)
    view = ShoppingListView(presenter)
    view.show()
    
    print("✓ Application ready!")
    print("=" * 60)
    
    # Step 4: Start Qt Event Loop (blocks here until app closes)
    # The event loop:
    # - Processes UI events (clicks, key presses, etc.)
    # - Handles signal/slot emissions
    # - Repaints widgets
    # - Manages timers and threads
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
