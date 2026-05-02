import json
import pandas as pd
import re
from email.utils import parsedate_to_datetime
from typing import List, Dict, Any, Tuple
from pathlib import Path
from geopy.distance import geodesic
from collections import defaultdict
from src.models import UserProfile, Location, Transaction, Communication
from datetime import datetime

def load_users(filepath: str) -> Dict[str, UserProfile]:
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    users = {}
    for item in data:
        # Generate a stable ID based on full name to link across datasets
        full_name = f"{item['first_name']} {item['last_name']}"
        residence = item['residence']
        
        user = UserProfile(
            name=full_name,
            birth_year=item.get('birth_year', 0),
            salary=float(item.get('salary', 0.0)),
            job=item.get('job', ''),
            iban=item.get('iban', ''),
            residence_lat=float(residence.get('lat', 0.0)),
            residence_lng=float(residence.get('lng', 0.0)),
            profile_description=item.get('description', ''),
            phones=[],
            emails=[]
        )
        # Use full name as key or lowercased name
        users[full_name.lower()] = user
    return users

def map_biotags_to_users(locations: List[Location], users: Dict[str, UserProfile]) -> Dict[str, str]:
    # Maps biotag to lowercased full name
    biotag_centers = {}
    locs_by_bg = defaultdict(list)
    for loc in locations:
        locs_by_bg[loc.biotag].append((loc.lat, loc.lng))
        
    for bg, coords in locs_by_bg.items():
        avg_lat = sum(c[0] for c in coords) / len(coords)
        avg_lng = sum(c[1] for c in coords) / len(coords)
        biotag_centers[bg] = (avg_lat, avg_lng)
        
    mapping = {}
    for bg, center in biotag_centers.items():
        best_user = None
        min_dist = float('inf')
        for name, u in users.items():
            dist = geodesic(center, (u.residence_lat, u.residence_lng)).kilometers
            if dist < min_dist:
                min_dist = dist
                best_user = name
        if best_user:
            mapping[bg] = best_user
            
    return mapping

def _extract_embedded_timestamp(content: str) -> datetime:
    date_line = None
    for line in content.split('\n'):
        if line.startswith("Date:"):
            date_line = line.replace("Date:", "", 1).strip()
            break
    if not date_line:
        return datetime.now()

    try:
        return datetime.fromisoformat(date_line.replace(' ', 'T'))
    except ValueError:
        pass

    try:
        parsed = parsedate_to_datetime(date_line)
        if parsed.tzinfo:
            parsed = parsed.replace(tzinfo=None)
        return parsed
    except Exception:
        return datetime.now()

def link_communications(users: Dict[str, UserProfile], sms_path: str, mail_path: str) -> List[Communication]:
    communications = []
    
    # SMS
    if Path(sms_path).exists():
        with open(sms_path, 'r') as f:
            sms_data = json.load(f)
            
        for i, item in enumerate(sms_data):
            content = item['sms']
            for name_key, user in users.items():
                first_name = user.name.split(' ')[0]
                if first_name in content or name_key in content.lower():
                    # Attempt to extract 'To' field
                    # e.g., "To: +11578090017"
                    to_line = [line for line in content.split('\n') if line.startswith('To:')]
                    if to_line:
                        phone = to_line[0].replace('To:', '').strip()
                        if phone not in user.phones:
                            user.phones.append(phone)
                    
                    comm = Communication(
                        id=f"sms_{i}",
                        timestamp=_extract_embedded_timestamp(content),
                        type="sms",
                        sender="unknown",
                        content=content
                    )
                    communications.append((user.name.lower(), comm))
                    break # Assign to first matched user
                    
    # Mails
    if Path(mail_path).exists():
        with open(mail_path, 'r') as f:
            mail_data = json.load(f)
            
        for i, item in enumerate(mail_data):
            content = item['mail']
            for name_key, user in users.items():
                first_name = user.name.split(' ')[0]
                if first_name in content or name_key in content.lower():
                    comm = Communication(
                        id=f"mail_{i}",
                        timestamp=_extract_embedded_timestamp(content),
                        type="email",
                        sender="unknown",
                        content=content
                    )
                    communications.append((user.name.lower(), comm))
                    break
                    
    return communications

def load_locations(filepath: str) -> List[Location]:
    # Returns all locations
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    locations = []
    for item in data:
        loc = Location(
            biotag=item['biotag'],
            timestamp=datetime.fromisoformat(item['timestamp']),
            lat=float(item['lat']),
            lng=float(item['lng']),
            city=item.get('city', '')
        )
        locations.append(loc)
    return locations

def load_transactions(filepath: str) -> List[Transaction]:
    df = pd.read_csv(filepath)
    transactions = []
    for _, row in df.iterrows():
        tx = Transaction(
            transaction_id=str(row['transaction_id']),
            sender_id=str(row['sender_id']), # Could be name or IBAN
            recipient_id=str(row['recipient_id']),
            transaction_type=str(row['transaction_type']),
            amount=float(row['amount']),
            location=str(row['location']),
            payment_method=str(row['payment_method']),
            balance_after=float(row['balance_after']),
            timestamp=datetime.fromisoformat(str(row['timestamp']).replace(' ', 'T')),
            description=str(row.get('description', ''))
        )
        transactions.append(tx)
    return transactions
