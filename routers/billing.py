import hmac
import hashlib
import uuid
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import Optional, Dict, Any

from config import settings
from database import get_db, APIKey

router = APIRouter(
    prefix="/billing",
    tags=["Billing"],
)

class ProvisionRequest(BaseModel):
    transaction_id: str

@router.post("/provision")
async def provision_api_key(req: ProvisionRequest, db: Session = Depends(get_db)):
    """
    Called by the frontend success page to verify a Paddle transaction and generate an API key.
    """
    paddle_api_key = getattr(settings, "paddle_api_key", "mock_key")
    paddle_env = getattr(settings, "paddle_env", "sandbox")
    
    # In mock/development environment if real key isn't set, we can just mock success
    if paddle_api_key == "mock_key" or not paddle_api_key:
        subscription_id = f"sub_mock_{req.transaction_id}"
    else:
        # Verify transaction with Paddle API
        api_base = "https://sandbox-api.paddle.com" if paddle_env == "sandbox" else "https://api.paddle.com"
        
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{api_base}/transactions/{req.transaction_id}",
                headers={"Authorization": f"Bearer {paddle_api_key}"}
            )
            
            if resp.status_code != 200:
                raise HTTPException(status_code=400, detail="Invalid Paddle transaction ID")
            
            data = resp.json().get("data", {})
            subscription_id = data.get("subscription_id")
            status_val = data.get("status")
            
            if status_val not in ("completed", "paid"):
                raise HTTPException(status_code=400, detail="Transaction is not completed.")
            
            if not subscription_id:
                # Fallback to transaction_id if it's a one-time purchase instead of a subscription
                subscription_id = req.transaction_id

    # Check if a key was already provisioned for this subscription to prevent double-generation
    existing_key = db.query(APIKey).filter(APIKey.receipt_id == subscription_id).first()
    if existing_key:
        return {"api_key": existing_key.key}
        
    # Generate new API key
    new_key_str = f"vk_{uuid.uuid4().hex}"
    db_key = APIKey(key=new_key_str, receipt_id=subscription_id, is_active=True)
    db.add(db_key)
    db.commit()
    
    return {"api_key": new_key_str}


@router.post("/webhook")
async def paddle_webhook(request: Request, db: Session = Depends(get_db)):
    """
    Listens for Paddle webhooks (e.g. subscription.canceled) to automatically revoke API keys.
    """
    secret = getattr(settings, "paddle_webhook_secret", None)
    
    body = await request.body()
    signature_header = request.headers.get("Paddle-Signature")
    
    if secret and signature_header:
        # Verify Paddle Signature
        # Format: ts=1690000000;h1=hash
        try:
            parts = dict(p.split("=") for p in signature_header.split(";"))
            ts = parts.get("ts")
            h1 = parts.get("h1")
            
            signed_payload = f"{ts}:{body.decode('utf-8')}"
            expected_hash = hmac.new(
                secret.encode("utf-8"),
                signed_payload.encode("utf-8"),
                hashlib.sha256
            ).hexdigest()
            
            if not hmac.compare_digest(h1, expected_hash):
                raise HTTPException(status_code=400, detail="Invalid webhook signature")
        except Exception:
            raise HTTPException(status_code=400, detail="Signature verification failed")
            
    try:
        data = await request.json()
    except:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
        
    event_type = data.get("event_type")
    event_data = data.get("data", {})
    
    if event_type in ["subscription.canceled", "subscription.past_due", "subscription.paused"]:
        subscription_id = event_data.get("id")
        if subscription_id:
            db_keys = db.query(APIKey).filter(APIKey.receipt_id == subscription_id).all()
            for k in db_keys:
                k.is_active = False
            db.commit()
            
    elif event_type in ["subscription.activated", "subscription.resumed"]:
        subscription_id = event_data.get("id")
        if subscription_id:
            db_keys = db.query(APIKey).filter(APIKey.receipt_id == subscription_id).all()
            for k in db_keys:
                k.is_active = True
            db.commit()
            
    return {"status": "success"}
