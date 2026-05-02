from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class Location(BaseModel):
    biotag: str
    timestamp: datetime
    lat: float
    lng: float
    city: str

class Transaction(BaseModel):
    transaction_id: str
    sender_id: str
    recipient_id: str
    transaction_type: str
    amount: float
    location: str
    payment_method: str
    balance_after: float
    timestamp: datetime
    description: str

class UserProfile(BaseModel):
    name: str
    birth_year: int
    salary: float
    job: str
    iban: str
    residence_lat: float
    residence_lng: float
    profile_description: str
    phones: List[str]
    emails: List[str]

class Communication(BaseModel):
    id: str  # Generated ID
    timestamp: datetime
    type: str  # "email" or "sms"
    sender: str
    content: str
