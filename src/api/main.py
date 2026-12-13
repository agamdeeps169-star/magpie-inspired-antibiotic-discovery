import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.modules.rag.router import router as rag_router
from src.modules.target.target_router import router as target_router
from src.modules.compound.router import router as compound_router
from src.modules.common.report_router import router as report_router

app = FastAPI(
    title="AMR AI Research Platform API",
    description="Backend API for bacterial target analysis and compound screening",
    version="1.0.0"
)

# Enable CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all module routers
app.include_router(rag_router)
app.include_router(target_router)
app.include_router(compound_router)
app.include_router(report_router)

@app.get("/")
async def root():
    return {
        "message": "AMR AI Research Platform API is running",
        "status": "online",
        "version": "1.0.0",
        "modules": ["rag", "protein", "target", "compound", "reports"]
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

