# app.py
# Run:
#   uvicorn app:app --reload
#
# Env (optional):
#   export QUS_DATA_FILE="data/services.json"   # auto-load services on startup if file exists
#   export QUS_SAVE_DIR="saved_system"          # default save/load directory

from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import your project code
# If your package name is different, update these imports accordingly.
from src.query_understanding import QueryUnderstandingSystem
from src.ranking_pipeline import UserProfile, ServiceItem
from src.sample_services import SAMPLE_SERVICES


# -----------------------------
# Pydantic Models (API schemas)
# -----------------------------

class Location(BaseModel):
    lat: float
    lon: float

    def to_tuple(self) -> Tuple[float, float]:
        return (self.lat, self.lon)


class ServiceItemIn(BaseModel):
    id: str
    name: str
    description: str
    category: str
    cuisine_type: Optional[str] = None
    price_range: Optional[int] = Field(default=None, description="1-4 scale")
    rating: Optional[float] = Field(default=None, description="0-5 scale")
    location: Optional[Location] = None
    features: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_service_item(self) -> ServiceItem:
        return ServiceItem(
            id=self.id,
            name=self.name,
            description=self.description,
            category=self.category,
            cuisine_type=self.cuisine_type,
            price_range=self.price_range,
            rating=self.rating,
            location=self.location.to_tuple() if self.location else None,
            features=self.features,
            metadata=self.metadata,
        )


class UserProfileIn(BaseModel):
    user_id: str
    preferences: Dict[str, float] = Field(default_factory=dict)  # category -> weight
    location: Optional[Location] = None
    dietary_restrictions: List[str] = Field(default_factory=list)
    price_range: Optional[Tuple[float, float]] = None  # (min, max) on the same 1-4 scale
    cuisine_preferences: List[str] = Field(default_factory=list)
    past_queries: List[str] = Field(default_factory=list)

    def to_user_profile(self) -> UserProfile:
        return UserProfile(
            user_id=self.user_id,
            preferences=self.preferences,
            location=self.location.to_tuple() if self.location else None,
            dietary_restrictions=self.dietary_restrictions,
            price_range=self.price_range,
            cuisine_preferences=self.cuisine_preferences,
            past_queries=self.past_queries,
        )


class LoadServicesRequest(BaseModel):
    services: List[ServiceItemIn]


class QueryRequest(BaseModel):
    query: str
    top_k: int = 10
    user_profile: Optional[UserProfileIn] = None


class AnalyzeQueriesRequest(BaseModel):
    queries: List[str]


class SaveLoadRequest(BaseModel):
    base_path: str


# -----------------------------
# App + System singleton
# -----------------------------

app = FastAPI(
    title="NLP Query Understanding API",
    version="1.0.0",
    description="FastAPI wrapper around QueryUnderstandingSystem (intent + FAISS + personalized ranking).",
)

system = QueryUnderstandingSystem()


# -----------------------------
# Helpers
# -----------------------------

def _load_services_from_file(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("services file must contain a JSON list of services")

    services_in = [ServiceItemIn(**item) for item in data]
    services = [s.to_service_item() for s in services_in]
    system.load_services(services)
    return len(services)


# ----------------------------- 
# Lifecycle
# -----------------------------

@app.on_event("startup")
def startup() -> None:
    # Optional auto-load of services if user sets an env var
    data_file = os.getenv("QUS_DATA_FILE", "")
    if data_file:
        try:
            _load_services_from_file(data_file)
        except Exception:
            # Don’t crash startup; you can inspect logs
            pass


# -----------------------------
# Endpoints
# -----------------------------

@app.on_event("startup")
def load_sample_services():
    if SAMPLE_SERVICES:
        system.load_services(SAMPLE_SERVICES)
        print(f"Loaded {len(SAMPLE_SERVICES)} sample services into FAISS")


@app.get("/health")
def health() -> Dict[str, Any]:
    stats = system.get_system_stats()
    return {
        "ok": True,
        "services_loaded": stats.get("services_loaded"),
        "total_services": stats.get("total_services"),
        "vector_store_initialized": stats.get("vector_store_initialized"),
    }




@app.get("/stats")
def stats() -> Dict[str, Any]:
    return system.get_system_stats()


@app.post("/services/load")
def load_services(req: LoadServicesRequest) -> Dict[str, Any]:
    if not req.services:
        raise HTTPException(status_code=400, detail="No services provided")
    services = [s.to_service_item() for s in req.services]
    system.load_services(services)
    return {"loaded": len(services), "stats": system.get_system_stats()}


@app.post("/query")
def query(req: QueryRequest) -> Dict[str, Any]:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query is empty")

    user_profile = req.user_profile.to_user_profile() if req.user_profile else None
    result = system.process_query(req.query, user_profile=user_profile, top_k=req.top_k)
    return result


@app.post("/analyze")
def analyze(req: AnalyzeQueriesRequest) -> Dict[str, Any]:
    if not req.queries:
        raise HTTPException(status_code=400, detail="No queries provided")
    return system.analyze_query_patterns(req.queries)


@app.post("/system/save")
def save_system(req: SaveLoadRequest) -> Dict[str, Any]:
    base_path = req.base_path.strip()
    if not base_path:
        raise HTTPException(status_code=400, detail="base_path is required")
    system.save_system(base_path)
    return {"saved_to": base_path}


@app.post("/system/load")
def load_system(req: SaveLoadRequest) -> Dict[str, Any]:
    base_path = req.base_path.strip()
    if not base_path:
        raise HTTPException(status_code=400, detail="base_path is required")
    system.load_system(base_path)
    return {"loaded_from": base_path, "stats": system.get_system_stats()}
