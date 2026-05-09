from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Request

from backend.models import GroundTruthPair

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/ground-truth", response_model=List[GroundTruthPair])
async def get_ground_truth(request: Request) -> List[GroundTruthPair]:
    """Return the stored Q&A ground truth pairs for the current session."""
    return request.app.state.session_manager.get_ground_truth()
