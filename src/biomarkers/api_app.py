#!/usr/bin/env python3
"""
FastAPI Web API for Comprehensive Immune Analysis
Industrial-grade REST API with request validation and error handling
"""

from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import os
import json
import traceback
from pathlib import Path

# Import our analysis class
from comprehensive_immune_analysis import ComprehensiveImmuneAnalysis

app = FastAPI(
    title="Comprehensive Immune Analysis API",
    description="Industrial-grade spatial transcriptomics analysis API for exercise-induced immune responses",
    version="1.0.0"
)

class RunRequest(BaseModel):
    base_path: str = Field(..., description="Path to input data directory containing sample folders")
    samples: List[str] = Field(default=["a1", "b1", "c1", "d1"], description="List of sample names to analyze")
    output_dir: str = Field(default="./results_api", description="Output directory for results")
    seed: int = Field(default=42, description="Random seed for reproducibility")
    mlflow_enable: bool = Field(default=True, description="Enable MLflow experiment tracking")
    mlflow_experiment: str = Field(default="ImmuneAnalysis", description="MLflow experiment name")
    mlflow_tracking_uri: Optional[str] = Field(default=None, description="MLflow tracking URI (optional)")
    gene_sets: List[str] = Field(default=["immune", "all"], description="Gene sets to analyze")
    batch_methods: List[str] = Field(default=["sample_wise"], description="Batch correction methods (individual-wise only)")

class RunResponse(BaseModel):
    message: str
    status: str
    output_dir: str
    best_results: Dict[str, Any]
    summary: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service="Comprehensive Immune Analysis API",
        version="1.0.0"
    )

@app.get("/info")
def get_info():
    """Get API information and available endpoints"""
    return {
        "name": "Comprehensive Immune Analysis API",
        "version": "1.0.0",
        "description": "Industrial-grade spatial transcriptomics analysis",
        "endpoints": {
            "/health": "Health check",
            "/info": "API information",
            "/run": "Run comprehensive analysis",
            "/results/{output_dir}": "Get analysis results"
        },
        "supported_analyses": [
            "Machine Learning Classification (RF with cross-validation)",
            "Batch Correction Comparison",
            "Feature Importance Ranking", 
            "Publication-Quality Visualizations"
        ]
    }

@app.post("/run", response_model=RunResponse)
def run_analysis(req: RunRequest):
    """
    Run comprehensive immune analysis pipeline
    
    This endpoint performs:
    - Sample loading and validation
    - ML classification comparison (immune vs all genes)
    - Batch correction method comparison  
    - Feature importance analysis
    - Visualization generation
    - MLflow experiment tracking (optional)
    """
    try:
        # Validate input path
        if not os.path.exists(req.base_path):
            raise HTTPException(
                status_code=400,
                detail=f"Base path does not exist: {req.base_path}"
            )
        
        # Create output directory
        os.makedirs(req.output_dir, exist_ok=True)
        
        # Initialize analyzer
        analyzer = ComprehensiveImmuneAnalysis(
            base_path=req.base_path,
            samples=tuple(req.samples),
            output_dir=req.output_dir,
            seed=req.seed,
            mlflow_enable=req.mlflow_enable,
            mlflow_experiment=req.mlflow_experiment,
            mlflow_tracking_uri=req.mlflow_tracking_uri
        )
        
        # Run analysis
        results = analyzer.run_complete_analysis()
        
        # Extract best results for each gene set
        best_results = {}
        summary = {
            "total_samples": len(req.samples),
            "gene_sets_analyzed": [],
            "batch_methods_tested": [],
            "output_files_generated": []
        }
        
        if 'ml_comparison' in results:
            for gene_set, method_results in results['ml_comparison'].items():
                if method_results:
                    # Find best performing method
                    best_method, best_res = max(
                        method_results.items(), 
                        key=lambda kv: kv[1].get('cv_auc', 0)
                    )
                    
                    best_results[gene_set] = {
                        "best_method": best_method,
                        "cv_auc": float(best_res.get('cv_auc', 0)),
                        "oof_auc": float(best_res.get('oof_auc', 0)),
                        "n_genes": int(best_res.get('n_genes', 0)),
                        "interpretation": get_performance_interpretation(best_res.get('cv_auc', 0))
                    }
                    
                    summary["gene_sets_analyzed"].append(gene_set)
            
            # Get batch methods tested
            if results['ml_comparison']:
                first_gene_set = list(results['ml_comparison'].keys())[0]
                summary["batch_methods_tested"] = list(results['ml_comparison'][first_gene_set].keys())
        
        # List generated files
        output_files = []
        expected_files = [
            "comprehensive_ml_comparison.png",
            "feature_importance_immune.png", 
            "feature_importance_all.png",
            "batch_correction_comparison.png"
        ]
        
        for fname in expected_files:
            fpath = os.path.join(req.output_dir, fname)
            if os.path.exists(fpath):
                output_files.append(fname)
        
        summary["output_files_generated"] = output_files
        
        return RunResponse(
            message="Analysis completed successfully",
            status="success",
            output_dir=req.output_dir,
            best_results=best_results,
            summary=summary
        )
        
    except Exception as e:
        # Log the full error for debugging
        error_details = {
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc()
        }
        
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )

@app.get("/results/{output_dir_name}")
def get_results(output_dir_name: str):
    """Get analysis results from a previous run"""
    
    results_path = Path(output_dir_name)
    
    if not results_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results directory not found: {output_dir_name}"
        )
    
    # List all files in results directory
    files = []
    for fpath in results_path.iterdir():
        if fpath.is_file():
            files.append({
                "name": fpath.name,
                "size": fpath.stat().st_size,
                "type": fpath.suffix,
                "path": str(fpath)
            })
    
    # Try to read summary data from CSV files
    feature_importance_files = []
    for csv_file in results_path.glob("feature_importance_*.csv"):
        try:
            import pandas as pd
            df = pd.read_csv(csv_file)
            feature_importance_files.append({
                "file": csv_file.name,
                "gene_set": df.iloc[0].get('gene_set', 'unknown'),
                "batch_method": df.iloc[0].get('batch_method', 'unknown'),
                "cv_auc": df.iloc[0].get('cv_auc', 0),
                "top_genes": df.head(5)[['gene', 'importance']].to_dict('records') if 'importance' in df.columns else []
            })
        except Exception:
            continue
    
    return {
        "output_dir": output_dir_name,
        "files": files,
        "feature_importance_summaries": feature_importance_files,
        "total_files": len(files)
    }

def get_performance_interpretation(auc: float) -> str:
    """Get interpretation of AUC performance"""
    if auc >= 0.9:
        return "Excellent - Strong biological differences detected"
    elif auc >= 0.7:
        return "Good - Moderate biological differences"
    elif auc >= 0.6:
        return "Fair - Weak biological signal"
    else:
        return "Poor - No clear biological differences"

if __name__ == "__main__":
    uvicorn.run(
        "api_app:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )