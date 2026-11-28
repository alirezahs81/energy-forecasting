#!/usr/bin/env python
"""
Serve energy forecasting models via FastAPI.
"""
import os
import sys
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_forecasting.config import get_config, ConfigManager
from energy_forecasting.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Start energy forecasting API server")
    parser.add_argument(
        "--config", "-c",
        default="configs/base.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=8000,
        help="Port to bind"
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        help="Number of worker processes"
    )
    parser.add_argument(
        "--model-dir", "-m",
        default="models/registry",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (development)"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    parser.add_argument(
        "--no-docs",
        action="store_true",
        help="Disable API docs"
    )
    
    args = parser.parse_args()
    
    # Set environment variables for config
    os.environ["CONFIG_PATH"] = args.config
    os.environ["MODEL_REGISTRY"] = args.model_dir
    os.environ["SERVING_HOST"] = args.host
    os.environ["SERVING_PORT"] = str(args.port)
    os.environ["SERVING_WORKERS"] = str(args.workers)
    
    if args.no_docs:
        os.environ["ENABLE_DOCS"] = "false"
    
    setup_logging(level=args.log_level)
    
    logger.info(f"Starting API server on {args.host}:{args.port}")
    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Workers: {args.workers}")
    
    # Import and run uvicorn
    import uvicorn
    
    uvicorn.run(
        "energy_forecasting.serving.api:app",
        host=args.host,
        port=args.port,
        workers=args.workers if not args.reload else 1,
        reload=args.reload,
        log_level=args.log_level.lower(),
        access_log=True
    )


if __name__ == "__main__":
    main()