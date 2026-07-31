import uuid
import json
from fastapi import APIRouter, Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import settings
from database import get_db, APIKey, SystemConfig

router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
)

admin_token_scheme = APIKeyHeader(name="Admin-Token", auto_error=False)

def verify_admin_token(token: str = Security(admin_token_scheme)):
    if not token or token != settings.admin_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Admin-Token",
        )
    return token

class CreateAPIKeyRequest(BaseModel):
    receipt_id: str

class APIKeyResponse(BaseModel):
    id: int
    key: str
    receipt_id: str
    is_active: bool
    usage_count: int

from typing import List, Union

class SystemConfigUpdate(BaseModel):
    key: str
    value: Union[dict, list, str]

@router.get("/api-keys", dependencies=[Depends(verify_admin_token)])
def list_api_keys(db: Session = Depends(get_db)):
    keys = db.query(APIKey).all()
    return keys

@router.post("/api-keys", dependencies=[Depends(verify_admin_token)])
def create_api_key(req: CreateAPIKeyRequest, db: Session = Depends(get_db)):
    new_key = f"vk_{uuid.uuid4().hex}"
    db_key = APIKey(key=new_key, receipt_id=req.receipt_id)
    db.add(db_key)
    db.commit()
    db.refresh(db_key)
    return db_key

@router.delete("/api-keys/{key}", dependencies=[Depends(verify_admin_token)])
def revoke_api_key(key: str, db: Session = Depends(get_db)):
    db_key = db.query(APIKey).filter(APIKey.key == key).first()
    if not db_key:
        raise HTTPException(status_code=404, detail="API key not found")
    db_key.is_active = False
    db.commit()
    return {"status": "revoked"}

@router.get("/config", dependencies=[Depends(verify_admin_token)])
def get_system_config(db: Session = Depends(get_db)):
    configs = db.query(SystemConfig).all()
    return {c.key: json.loads(c.value) for c in configs}

@router.put("/config", dependencies=[Depends(verify_admin_token)])
def update_system_config(req: SystemConfigUpdate, db: Session = Depends(get_db)):
    config = db.query(SystemConfig).filter(SystemConfig.key == req.key).first()
    if not config:
        config = SystemConfig(key=req.key)
        db.add(config)
    
    config.value = json.dumps(req.value)
    db.commit()
    return {"status": "updated"}
